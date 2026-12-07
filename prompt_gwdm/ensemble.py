"""Parallel driver over independent subhalo realisations.

Every figure in the paper is an ensemble over seeds, where each seed is an
independent macrolens + subhalo draw.  Realisations are embarrassingly
parallel, so they are farmed out with a process pool.
"""

import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm


def modulation_strength(rel, metric="rms"):
    """Scalar amplitude of one realisation's modulation curve |F/F_ref| - 1.

    'rms'  : sqrt(<rel^2>)        stable spread measure
    'p95'  : 95th pctile of |rel| tail-weighted, detection-relevant
    'peak' : max |rel|            single largest excursion
    """
    rel = np.asarray(rel, dtype=float)
    if metric == "rms":
        return float(np.sqrt(np.mean(rel**2)))
    if metric == "p95":
        return float(np.percentile(np.abs(rel), 95))
    if metric == "peak":
        return float(np.abs(rel).max())
    raise ValueError(f"unknown metric: {metric}")


def run_seeds(worker, seeds, n_workers=4, desc="Seeds", **worker_kwargs):
    """Map ``worker(seed, **worker_kwargs)`` over ``seeds``, yielding results.

    A realisation that raises is reported and skipped rather than killing the
    run, since a single bad seed should not cost a multi-hour ensemble.
    """
    n_workers = max(1, min(n_workers, len(seeds)))

    if n_workers == 1:
        for s in tqdm(seeds, desc=desc, ncols=72):
            try:
                yield worker(s, **worker_kwargs)
            except Exception:
                traceback.print_exc()
        return

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(worker, s, **worker_kwargs): s for s in seeds}
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=desc, ncols=72):
            try:
                yield fut.result()
            except Exception:
                traceback.print_exc()


def add_seed_range_args(parser, default_n_real=500):
    """Flags for scripts that sweep a contiguous block of seeds."""
    parser.add_argument("--n-real", type=int, default=default_n_real,
                        help="number of independent realisations")
    parser.add_argument("--seed-base", type=int, default=0)
    return parser


def add_common_args(parser):
    """Solver and output flags shared by every figure script."""
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--n-freq", type=int, default=500)
    parser.add_argument("--f-min", type=float, default=1e-4)
    parser.add_argument("--f-max", type=float, default=1e-1)
    parser.add_argument("--n-grid", type=int, default=2048)
    parser.add_argument("--hw-fresnel", type=float, default=1200.0)
    parser.add_argument("--alpha-window", type=float, default=25.0)
    parser.add_argument("--sigma-max-frac-hw", type=float, default=0.45)
    parser.add_argument("--no-truncated-nfw", action="store_true")
    parser.add_argument("--outdir", default="figures")
    return parser


def wo_kwargs_from_args(args):
    """Brute-force solver kwargs implied by the common CLI flags."""
    return dict(
        n_grid=args.n_grid,
        hw_fresnel=args.hw_fresnel,
        alpha_window=args.alpha_window,
        sigma_max_frac_hw=args.sigma_max_frac_hw,
        normalization="ratio",
    )
