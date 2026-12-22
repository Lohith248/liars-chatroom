"""Run resumable adaptive inference without lab-specific paths.

usage: python -m scripts.reproduce input.csv output.csv [--rounds 8]
Configure the local open-weight server with LIARS_MODEL, LIARS_URLS and LIARS_N_PARAM.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--shard", default="", help="optional predict shard i/n")
    ap.add_argument("--config", help="explicit eligible model configuration")
    a = ap.parse_args()
    if a.rounds < 1:
        ap.error("--rounds must be positive")
    entry = Path(__file__).resolve().parents[1] / "predict.py"
    command = [sys.executable, str(entry), "--input", a.input, "--output", a.output]
    if a.config:
        command += ["--config", a.config]
    if a.shard:
        command += ["--shard", a.shard]
    for _ in range(a.rounds):
        result = subprocess.run(command,
                                stdout=subprocess.PIPE, text=True, check=True)
        print(result.stdout, end="", flush=True)
        if '"pending": 0' in result.stdout:
            return
    raise SystemExit("Round budget exhausted. Resume with the same command; traces are retained.")


if __name__ == "__main__":
    main()
