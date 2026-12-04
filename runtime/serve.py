#!/usr/bin/env python3
"""Start one private GPU rank on each Spark and a loopback API on the head."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import sys
import time

PRIVATE = tuple(ipaddress.ip_network(s) for s in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))

def private_ipv4(value):
    ip = ipaddress.IPv4Address(value)
    if not any(ip in net for net in PRIVATE):
        raise argparse.ArgumentTypeError("Use an IPv4 address on the dedicated private link")
    return str(ip)

def listeners(port):
    rows = subprocess.check_output(["ss", "-H", "-ltn", "sport", "=", ":" + str(port)], text=True)
    return [row.split()[3] for row in rows.splitlines() if row.strip()]

def validate_host(rdma, ip):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", rdma):
        raise ValueError("Invalid RDMA device name")
    device = Path("/sys/class/infiniband") / rdma
    interfaces = set()
    for entry in device.glob("ports/*/gid_attrs/ndevs/*"):
        try:
            interfaces.add(entry.read_text().strip())
        except OSError:
            continue
    addresses = json.loads(subprocess.check_output(["ip", "-j", "-4", "addr", "show"], text=True))
    if not any(row["ifname"] in interfaces and any(a["local"] == ip for a in row["addr_info"]) for row in addresses):
        raise ValueError(f"Cannot match local IP {ip} to RDMA device {rdma}")
    limit = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    if limit != resource.RLIM_INFINITY and limit < 64 * 1024**2:
        raise ValueError("RX96 requires a higher memlock limit. See the runbook.")

def validate_weights(first):
    if not first.is_file():
        raise ValueError("Missing model " + str(first))
    matches = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", first.name)
    if matches:
        prefix, number, total = matches.groups()
        if number != "00001":
            raise ValueError("Pass the first GGUF shard")
        files = [first.with_name(f"{prefix}-{i:05d}-of-{total}.gguf") for i in range(1, int(total)+1)]
    else:
        files = [first]
    for file in files:
        with file.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Invalid GGUF header " + str(file))

def environment(bin_dir, rdma, coordinator):
    env = dict(os.environ)
    # Do not inherit device, collective, or sampler overrides from an earlier run.
    for name in list(env):
        if name.startswith(("LLAMA_ARG_", "ERGO_TRIAL_", "GGML_RPC_", "GGML_RDMA_")):
            del env[name]
    previous = env.get("LD_LIBRARY_PATH")
    env.update(LD_LIBRARY_PATH=str(bin_dir) + (os.pathsep + previous if previous else ""),
               GGML_RPC_NO_BACKEND_COMMUNICATOR="1", GGML_RDMA_DEV=rdma, ERGO_TRIAL_RPC_RX96="1")
    if coordinator:
        env.update(ERGO_TRIAL_STREAM_EXPERTS="1", ERGO_TRIAL_RPC_PACK_CONTROLS="1",
                   ERGO_TRIAL_DETOKENIZE_USER_SPACES="1", ERGO_TRIAL_AMAZON_EOG="1")
    return env

def stop(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("worker", "head"))
    ap.add_argument("--bin", type=Path, required=True, help="directory containing the patched binaries")
    ap.add_argument("--rdma", required=True, help="local device from rdma link show")
    ap.add_argument("--head-ip", required=True, type=private_ipv4)
    ap.add_argument("--worker-ip", required=True, type=private_ipv4)
    ap.add_argument("--model", type=Path, help="first GGUF shard on head")
    ap.add_argument("--rpc-port", type=int, default=50052)
    ap.add_argument("--api-port", type=int, default=18082)
    ap.add_argument("--print-command", action="store_true", help="show launch commands without starting processes")
    a = ap.parse_args()
    if a.head_ip == a.worker_ip or not 1 <= a.rpc_port <= 64535 or not 1 <= a.api_port <= 65535:
        ap.error("Supply two different private IPv4 addresses and valid ports")
    if a.role == "head" and a.model is None:
        ap.error("The head requires --model")
    bin_dir = a.bin.expanduser().resolve()
    local_ip = a.head_ip if a.role == "head" else a.worker_ip
    rank = [str(bin_dir / "ggml-rpc-server"), "--host", local_ip, "--port", str(a.rpc_port), "--device", "CUDA0"]
    rank_env = environment(bin_dir, a.rdma, False)
    coord_env = environment(bin_dir, a.rdma, True)
    coordinator = []
    if a.role == "head":
        first = a.model.expanduser().resolve()
        coordinator = [str(bin_dir / "llama-server"), "-m", str(first), "--alias", "ergo",
            "--rpc", f"{a.head_ip}:{a.rpc_port},{a.worker_ip}:{a.rpc_port}", "--device", "RPC0,RPC1",
            "--host", "127.0.0.1", "--port", str(a.api_port), "--split-mode", "tensor", "--tensor-split", "1,1",
            "--fit", "off", "-ngl", "65", "-lm", "dio", "--no-repack", "-c", "262144", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "128", "-fa", "on",
            # Measured 2026-12-04. At --temp 0.6 the model corrupted its own output inside a
            # word: it wrote /Users/matthewz, Desktop/meridan for /Users/matthewzamat/Desktop/
            # meridan, and in the Meridian run it produced mattmatthewzamat, matthewzamamat and
            # /Users/matthewz ilustra/. The tokenizer is not at fault, /tokenize and /detokenize
            # round-trip that path exactly through its matt|hew|z|amat pieces. The same prompt
            # at 0.3 and at 0.2 is clean, so the cause is sampling across a rare multi-token
            # word. 0.3 is the measured ceiling that holds. --top-p 0.99 with --top-k 0 and
            # --min-p 0.0 left no tail cutoff at all, so min-p now drops anything under 5% of
            # the top token.
            "--jinja", "--metrics", "--temp", "0.3", "--top-p", "0.95", "--top-k", "0",
            "--min-p", "0.05", "--repeat-penalty", "1.05"]
    if a.print_command:
        for cmd, env in ((rank, rank_env), (coordinator, coord_env)):
            if cmd:
                selected = [k+"="+v for k,v in env.items() if k == "LD_LIBRARY_PATH" or k.startswith(("GGML_RPC_","GGML_RDMA_","ERGO_TRIAL_"))]
                print(shlex.join(["env", *sorted(selected), *cmd]))
        return 0
    validate_host(a.rdma, local_ip)
    if listeners(a.rpc_port) or (a.role == "head" and (listeners(a.rpc_port + 1000) or listeners(a.api_port))):
        raise ValueError("An endpoint port is occupied")
    if a.role == "worker":
        os.execve(rank[0], rank, rank_env)
    validate_weights(first)
    # Both child processes inherit the head's optional memory-control scope.
    rpc = server = None
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        rpc = subprocess.Popen(rank, env=rank_env)
        deadline = time.monotonic() + 30
        while listeners(a.rpc_port) != [f"{local_ip}:{a.rpc_port}"]:
            if rpc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Local RPC rank failed to bind on its private address")
            time.sleep(.2)
        server = subprocess.Popen(coordinator, env=coord_env)
        while server.poll() is None:
            if rpc.poll() is not None:
                raise RuntimeError("Local RPC rank exited")
            time.sleep(.5)
        return server.returncode
    finally:
        stop(server)
        stop(rpc)

if __name__ == "__main__":
    sys.exit(main())
