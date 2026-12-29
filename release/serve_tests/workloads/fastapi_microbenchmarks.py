"""The throughput tests of microbenchmarks.py, for a FastAPI `def` route.

Only the deployment differs: the trials, limits, concurrency and clients are the
same. A handle calls the route's method directly, so only the HTTP tests go
through FastAPI.
"""

import asyncio
import json
import logging
import threading
from functools import partial

import requests
from fastapi import FastAPI
from microbenchmarks import (
    NUM_TRIALS,
    TRIAL_RUNTIME_S,
    convert_throughput_to_perf_metrics,
    get_throughput_test_name,
)
from serve_test_utils import save_test_results

from ray import serve
from ray.serve._private.benchmarks.common import (
    Benchmarker,
    do_single_http_batch,
    run_throughput_benchmark,
)
from ray.serve._private.test_utils import get_application_url
from ray.serve.handle import DeploymentHandle

logging.basicConfig(level=logging.INFO)

fastapi_app = FastAPI()


@serve.deployment
@serve.ingress(fastapi_app)
class FastAPINoop:
    def __init__(self):
        logging.getLogger("ray.serve").setLevel(logging.WARNING)

    @fastapi_app.get("/")
    def root(self):
        return b""

    @fastapi_app.get("/thread")
    def thread(self):
        return threading.get_native_id()


@serve.deployment
class FastAPIBenchmarker(Benchmarker.func_or_class):
    def __init__(self, handle: DeploymentHandle):
        super().__init__(handle.options(method_name="root"))


async def main():
    perf_metrics = []

    for max_ongoing_requests, concurrency in [(5, 100), (100, 100), (800, 800)]:
        noop = FastAPINoop.options(max_ongoing_requests=max_ongoing_requests).bind()

        # HTTP
        serve.run(noop)
        url = get_application_url(use_localhost=True)
        mean, std, _ = await run_throughput_benchmark(
            fn=partial(do_single_http_batch, batch_size=concurrency, url=url),
            multiplier=concurrency,
            num_trials=NUM_TRIALS,
            trial_runtime=TRIAL_RUNTIME_S,
        )
        name = get_throughput_test_name("http_fastapi", max_ongoing_requests)
        perf_metrics.extend(convert_throughput_to_perf_metrics(name, mean, std))

        # Not timed: how many threads run 40 calls in a row.
        thread_url = f"{url.rstrip('/')}/thread"
        threads = {int(requests.get(thread_url).text) for _ in range(40)}
        perf_metrics.append(
            {
                "perf_metric_name": f"{name}_threads_for_40_calls",
                "perf_metric_value": len(threads),
                "perf_metric_type": "LATENCY",
            }
        )
        await serve.shutdown_async()

        # Handle
        h: DeploymentHandle = serve.run(
            FastAPIBenchmarker.options(max_ongoing_requests=max_ongoing_requests).bind(
                noop
            )
        )
        mean, std, _ = await h.run_throughput_benchmark.remote(
            batch_size=concurrency,
            num_trials=NUM_TRIALS,
            trial_runtime=TRIAL_RUNTIME_S,
        )
        name = get_throughput_test_name("handle_fastapi", max_ongoing_requests)
        perf_metrics.extend(convert_throughput_to_perf_metrics(name, mean, std))
        await serve.shutdown_async()

    logging.info(f"Perf metrics:\n {json.dumps(perf_metrics, indent=4)}")
    save_test_results({"perf_metrics": perf_metrics})


if __name__ == "__main__":
    asyncio.run(main())
