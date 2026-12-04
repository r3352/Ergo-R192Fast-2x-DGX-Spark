#!/usr/bin/env python3
"""Time the published 512-input, 256-output fixture against one local llama.cpp slot."""
import argparse
import json
from pathlib import Path
import statistics
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.reps < 1:
        parser.error("Port must be valid and repetitions must be positive.")
    ids = json.loads(Path(__file__).with_name("decode-512.json").read_text())
    if len(ids) != 512:
        raise ValueError("The published prompt must contain exactly 512 token IDs.")
    request = Request(f"http://127.0.0.1:{args.port}/completion", headers={"Content-Type": "application/json"},
                      data=json.dumps({"prompt": ids, "n_predict": 256, "ignore_eos": True,
                                       "seed": 42, "temperature": 0, "samplers": ["temperature"],
                                       "cache_prompt": False, "stream": False}).encode())
    speeds = []
    for rep in range(1, args.reps + 1):
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
        timing = result["timings"]
        if (timing["prompt_n"], timing["predicted_n"], timing.get("cache_n")) != (512, 256, 0):
            raise RuntimeError(f"Unexpected input, output, or cache counts: {timing}")
        if result.get("stop_type") != "limit":
            raise RuntimeError(f"Unexpected stop: {result.get('stop_type')}")
        rate = timing["predicted_per_second"]
        speeds.append(rate)
        print(json.dumps({"sample": rep, "native_decode_tok_s": rate, "prefill_tok_s": timing["prompt_per_second"]}),
              flush=True)
    print(json.dumps({"samples": len(speeds), "median_native_decode_tok_s": statistics.median(speeds)}))


if __name__ == "__main__":
    main()
