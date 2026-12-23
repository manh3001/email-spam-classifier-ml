"""Run a built image under the demo host's memory limit and check that it works."""

import json
import subprocess
import sys
import time
import urllib.request

SPAM = "WINNER!! Claim your free £1000 prize now, call 09061701461"
HAM = "Are we still meeting for lunch tomorrow?"


def docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def request(url: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def wait_until_healthy(base: str, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return request(f"{base}/health")
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def main(image: str) -> None:
    container = docker("run", "-d", "--memory=512m", "-p", "127.0.0.1::8000", image)
    try:
        base = "http://" + docker("port", container, "8000/tcp").splitlines()[0]
        health = wait_until_healthy(base)
        if not health["model_loaded"]:
            raise SystemExit("model is not loaded")

        results = request(f"{base}/predict", {"messages": [SPAM, HAM], "explain": True})
        if [r["label"] for r in results] != ["SPAM", "HAM"] or not results[0]["explanation"]:
            raise SystemExit(f"unexpected predictions: {results}")

        if docker("exec", container, "id", "-u") == "0":
            raise SystemExit("container runs as root")
        print("Smoke test passed:", docker("stats", "--no-stream", "--format",
                                            "{{.MemUsage}}", container))
    except BaseException:
        subprocess.run(["docker", "logs", container])
        raise
    finally:
        docker("rm", "-f", container)


if __name__ == "__main__":
    main(sys.argv[1])
