#!/usr/bin/env python3
"""Check the native Ergo server. Optionally time one forced, serial decode."""
import argparse
import json
import re
import sys
from urllib.request import Request, urlopen

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--decode", type=int, default=0, help="also force this many generated tokens")
    a = ap.parse_args()
    if not 1 <= a.port <= 65535 or not 0 <= a.decode <= 1024:
        ap.error("Use a valid port and a decode count from 0 through 1024")
    base = f"http://127.0.0.1:{a.port}"
    def request(path, body=None):
        req = Request(base + path, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type":"application/json"})
        with urlopen(req, timeout=300) as response:
            return json.load(response)
    if request("/health").get("status") != "ok":
        raise RuntimeError("Server is still loading or unhealthy")
    # Interior spaces avoid BOS-prefix normalization. This fixture exercises multiple user-defined runs.
    sample = "alpha    beta        gamma"
    tokens = request("/tokenize", {"content":sample, "add_special":False})["tokens"]
    restored = request("/detokenize", {"tokens":tokens})["content"]
    if restored != sample:
        raise ValueError("Space-piece round trip failed: " + repr(restored))
    chat = request("/v1/chat/completions", {"model":"ergo","messages":[{"role":"user",
                   "content":"What is 27 times 19? Give the integer."}],"temperature":0,"seed":42,
                   "max_tokens":512,"stream":False})
    choice = chat["choices"][0]
    if choice.get("finish_reason") != "stop" or not re.fullmatch(r"\s*513[.!]?\s*", choice["message"]["content"]):
        raise ValueError("Arithmetic or normal-stop check failed: " + repr(choice["message"]["content"]))
    result = {"health":"ok","space_round_trip":True,"answer":513,"finish_reason":"stop"}
    if a.decode:
        prompt = "Continue the list with small whole numbers: 1, 2, 3, 4, 5,"
        reply = request("/completion", {"prompt":prompt,"n_predict":a.decode,"temperature":0,"seed":42,
                        "ignore_eos":True,"cache_prompt":False,"stream":False})
        timing = reply["timings"]
        if timing["predicted_n"] != a.decode or timing["predicted_per_second"] <= 0:
            raise ValueError("The forced decode did not complete")
        result["forced_decode"] = {k:timing[k] for k in
                                   ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "predicted_per_second")}
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(str(error))
