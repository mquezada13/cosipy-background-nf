"""Speed of the NF density evaluation (evaluations/s) on this machine, for a given number of torch threads.

Run from the project root (~1-2 min per call; writes no files):

    python scripts/benchmark_nf_speed.py --threads 4
    python scripts/benchmark_nf_speed.py --threads 1 --points 100000

Evaluates the version 3.00 NF density of one component at random CDS points,
in calls of --points points as the adaptive integral does (its
points_per_chunk is 400,000), through the same NFBinnedTemplate._evaluate_density
used by both templates. One warm-up call, then --repeats timed calls.

To test parallel processes, start several copies at once (each prints its own
rate; the machine's total is the sum).
"""

import argparse
import os
import socket
import sys
import time
from pathlib import Path

import torch                                     # first: imported after histpy / cosipy, building the NF model crashes
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))            # so that "src.nf_template" is found
from src.nf_template import NFBinnedTemplate     # noqa: E402

MODEL_PATH_PATTERN = "model/nfbackground_part-{part:02d}_v3-00.fits"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, required=True, help="Torch threads.")
    parser.add_argument("--part", type=int, default=1, choices=[1, 2, 3, 4, 5], help="NF component (default 1).")
    parser.add_argument("--points", type=int, default=400_000, help="Points per call (adaptive: 400,000).")
    parser.add_argument("--repeats", type=int, default=3, help="Timed calls after one warm-up call.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model_path = PROJECT_ROOT / MODEL_PATH_PATTERN.format(part=args.part)
    template = NFBinnedTemplate(model_path)                 # default settings (batch 4096, CPU), as in production

    # Random CDS points in the Crab range: Em 100-10,000 keV (log-uniform), Phi, chi, psi uniform [rad]
    rng = np.random.default_rng(0)
    n = args.points
    em = np.exp(rng.uniform(np.log(100.0), np.log(10_000.0), n))
    phi = rng.uniform(0.0, np.pi, n)
    chi = rng.uniform(0.0, 2 * np.pi, n)
    psi = rng.uniform(0.0, np.pi, n)

    template._evaluate_density(em, phi, chi, psi)            # warm-up (not timed)
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        template._evaluate_density(em, phi, chi, psi)
        times.append(time.perf_counter() - start)

    rate = n / np.median(times)
    print(f"{socket.gethostname()} pid {os.getpid()} | threads {args.threads} | {n:,} points x {args.repeats} | "
          f"median {np.median(times):.1f} s | {rate:,.0f} evaluations/s | load {os.getloadavg()[0]:.1f}", flush=True)


if __name__ == "__main__":
    main()
