"""Full-sky binned background template of one NF component in the DC4 Crab binning, by adaptive integration.

The sky is split into --n-shards pieces of similar cost; each process computes one piece (--shard).
Run from the project root, one process per shard (8 shards, 1 thread each):

    OMP_NUM_THREADS=1 python scripts/compute_full_sky_adaptive_crab.py --part 1 --shard 0 --n-shards 8
    ...
    OMP_NUM_THREADS=1 python scripts/compute_full_sky_adaptive_crab.py --part 1 --shard 7 --n-shards 8

Quick test (the 2 cheapest pixels of shard 0; separate output file):

    OMP_NUM_THREADS=1 python scripts/compute_full_sky_adaptive_crab.py --part 1 --shard 0 --n-shards 8 --max-pixels 2

Settings (notebook 15)
----------------------
NFAdaptiveTemplate (src/nf_template/template_adaptive.py), DC4 Crab binning (10 Em bins 100 keV - 10 MeV,
30 Phi bins of 6 deg, NSIDE 8 RING), cuts and template settings from config/nf_template_settings.yaml
(block dc4_crab_continuum.adaptive), stopping rule z_tol 0.3 with 16 to 10,000 cells per bin. Tested in
notebook 15 for part 01 on pixels 0, 13, 42, 148, 188, 372, 564, 710, 764 (one or more per ring class).
Not tested for parts 02-05.

Output (default: data/NF_background/template/), X = part, i = shard, N = n_shards
------
part-0X_adaptive_crab_shard{i}of{N}_P.hdf5, written after every pixel:
    pixels           (n,)              pixels of this shard, in computing order
    pixel_done       (768,)            True once the pixel is stored (only this shard's pixels become True)
    P                (10, 30, 768)     P_i, NF density integrated per bin (dimensionless; NaN = not computed here)
    error            (10, 30, 768)     error estimate of P_i (same units)
    tolerance        (10, 30, 768)     tolerance of P_i (same units); error <= tolerance when the bin is done
    bin_done         (10, 30, 768)     True: the bin reached the tolerance; False: stopped at 10,000 cells
    n_cells          (10, 30, 768)     cells used per bin
    bin_evaluations  (10, 30, 768)     density evaluations per bin
plus all settings, R * T (counts_per_probability), model_counts and model_livetime as attributes.
Expected counts in [TMIN, TMAX], spacecraft frame: N = counts_per_probability * P.
The shards are combined (and rotated to the Galactic frame) in a separate step.

If the file exists, the run resumes with the pixels not done yet, provided all settings and the pixel list
match; otherwise it stops without changing the file.

Cost (notebook 15, part 01, evaluations per pixel): ring 1 ~57M, rings 2-3 ~26M, rings 4-5 ~6-13M,
equator ~6M, others ~1.5M; ~3.5G for the full sky. kiwi: ~450-950 evaluations/s per 1-thread process.
"""

import argparse
import sys
import time
from pathlib import Path

import torch                                     # first: imported after histpy / cosipy, building the NF model crashes
import astropy.units as u
import h5py
import numpy as np
import yaml
from histpy import Axes, Axis, HealpixAxis

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))            # so that "src.nf_template" is found
from src.nf_template import NFAdaptiveTemplate, ring_from_pole              # noqa: E402
from src.nf_template.template_adaptive import rate_times_livetime           # noqa: E402

# ---------------------------------------------------------------------------
# Settings (the inputs of the template)
# ---------------------------------------------------------------------------

# NF model of one component (version 3.00; the part is chosen with --part) and orientation file
MODEL_PATH_PATTERN = "model/nfbackground_part-{part:02d}_v3-00.fits"
ORI_PATH = PROJECT_ROOT / "data/DC4_orientation.ori"

# Time window of the analysis [unix s] (dataio_continuum.yaml, read in notebook 15)
TMIN, TMAX = 1835487300.036206, 1843467254.887687

# Binning, cuts and template settings: block dc4_crab_continuum of the settings file
SETTINGS_PATH = PROJECT_ROOT / "config/nf_template_settings.yaml"
SETTINGS_BLOCK = "dc4_crab_continuum"

# Stopping rule (notebook 15, Sections 3-4)
STOPPING = dict(z_tol=0.3,                 # bin done when its error estimate < 0.3 * sqrt(N)
                min_cells_per_bin=16,      # at least 16 cells per bin (single large cells misjudge the error)
                max_cells_per_bin=10_000,  # above this a bin stops, flagged in bin_done
                max_iter=40)

# Expected density evaluations per pixel (notebook 15, part 01), by HEALPix ring counted from the nearer pole;
# only used to give the shards similar costs and to estimate the time left
COST_BY_RING = {1: 57e6, 2: 26e6, 3: 26e6, 4: 10e6, 5: 10e6}    # other rings: COST_ORDINARY
COST_ORDINARY = 1.6e6
COST_EQUATOR = 6e6                         # the equator ring (ring 2 * NSIDE counted from the nearer pole)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/NF_background/template"


def load_settings():
    """Binning, cuts and template settings from the settings file."""
    with open(SETTINGS_PATH) as f:
        block = yaml.safe_load(f)[SETTINGS_BLOCK]
    binning = block["binning"]
    em_edges_kev = np.asarray(binning["em_edges_kev"], dtype=float)
    phi_edges_deg = np.arange(0, 181, binning["phi_bin_deg"], dtype=float)
    cuts = {key: np.asarray(values, dtype=float) for key, values in block["adaptive"]["quadrature"].items()}
    return em_edges_kev, phi_edges_deg, binning["nside"], binning["scheme"], cuts, block["adaptive"]["template"]


def pixel_costs(nside, nest):
    """Expected density evaluations of every pixel, from its ring."""
    pixels = np.arange(12 * nside**2)
    ring = ring_from_pole(nside, pixels, nest)
    cost = np.array([COST_BY_RING.get(int(r), COST_ORDINARY) for r in ring])
    cost[ring == 2 * nside] = COST_EQUATOR            # rings counted from the nearer pole: equator = 2 * NSIDE
    return cost


def shard_pixels(cost, shard, n_shards):
    """Pixels of one shard: most expensive pixel first to the cheapest shard so far; computed cheapest first."""
    totals = np.zeros(n_shards)
    owner = np.empty(len(cost), dtype=int)
    for p in np.argsort(-cost, kind="stable"):
        owner[p] = int(np.argmin(totals))
        totals[owner[p]] += cost[p]
    mine = np.flatnonzero(owner == shard)
    return mine[np.argsort(cost[mine], kind="stable")], totals


def settings_as_attrs(model_path, em_edges_kev, phi_edges_deg, nside, scheme, cuts, template_settings,
                      shard, n_shards):
    """All settings as HDF5 attributes (to save, and to compare when resuming)."""
    attrs = {"model_file": model_path.name, "ori_file": ORI_PATH.name, "tmin": TMIN, "tmax": TMAX,
             "em_edges_kev": em_edges_kev, "phi_edges_deg": phi_edges_deg, "nside": nside, "scheme": scheme,
             "shard": shard, "n_shards": n_shards}
    attrs.update(cuts)
    attrs.update(template_settings)
    attrs.update(STOPPING)
    return attrs


def same_attrs(saved, wanted):
    """True if every wanted setting is in the file with the same value."""
    for key, value in wanted.items():
        if key not in saved:
            return False
        if isinstance(value, str):
            if str(saved[key]) != value:
                return False
        elif not np.array_equal(np.asarray(saved[key], dtype=float), np.asarray(value, dtype=float)):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, required=True, choices=[1, 2, 3, 4, 5],
                        help="NF component: model/nfbackground_part-0X_v3-00.fits.")
    parser.add_argument("--shard", type=int, required=True, help="Which piece of the sky (0 to n-shards - 1).")
    parser.add_argument("--n-shards", type=int, required=True, help="Number of pieces (processes).")
    parser.add_argument("--threads", type=int, default=1, help="Torch threads (1: best total on kiwi).")
    parser.add_argument("--max-pixels", type=int, default=None, help="Only the first n pixels (test).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    if not 0 <= args.shard < args.n_shards:
        raise ValueError("--shard must be in [0, n-shards - 1].")

    model_path = PROJECT_ROOT / MODEL_PATH_PATTERN.format(part=args.part)
    for path in (model_path, ORI_PATH, SETTINGS_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)

    # Binning as histpy Axes with the labels the template expects
    em_edges_kev, phi_edges_deg, nside, scheme, cuts, template_settings = load_settings()
    axes = Axes([Axis(em_edges_kev * u.keV, label="Em"), Axis(phi_edges_deg * u.deg, label="Phi"),
                 HealpixAxis(nside=nside, scheme=scheme, label="PsiChi")])
    npix, nest = 12 * nside**2, scheme == "nested"
    n_em, n_phi = len(em_edges_kev) - 1, len(phi_edges_deg) - 1

    template = NFAdaptiveTemplate(model_path, **template_settings)
    rt = rate_times_livetime(template, ORI_PATH, TMIN, TMAX)            # R * T [counts per unit P]
    print(f"model {model_path.name}, model_counts {template.model_counts:,.0f}, R * T {rt:,.0f} counts")

    # This shard's pixels
    cost = pixel_costs(nside, nest)
    order, totals = shard_pixels(cost, args.shard, args.n_shards)
    if args.max_pixels is not None:
        order = order[:args.max_pixels]
    print(f"shard {args.shard} of {args.n_shards}: {len(order)} pixels, ~{cost[order].sum() / 1e6:,.0f}M evaluations "
          f"(shards: {totals.min() / 1e6:,.0f}M-{totals.max() / 1e6:,.0f}M)")

    name = (f"part-{args.part:02d}_adaptive_crab_shard{args.shard}of{args.n_shards}"
            + (f"_test{args.max_pixels}" if args.max_pixels is not None else ""))
    p_path = args.output_dir / f"{name}_P.hdf5"
    p_path.parent.mkdir(parents=True, exist_ok=True)
    wanted = settings_as_attrs(model_path, em_edges_kev, phi_edges_deg, nside, scheme, cuts, template_settings,
                               args.shard, args.n_shards)

    # Create the file, or check it before resuming
    if p_path.exists():
        with h5py.File(p_path, "r") as f:
            if not same_attrs(dict(f.attrs), wanted) or not np.array_equal(f["pixels"][:], order):
                raise RuntimeError(f"{p_path} exists with different settings or pixels; not changed.")
            pixel_done = f["pixel_done"][:]
        print(f"Resuming {p_path}: {pixel_done[order].sum()} of {len(order)} pixels already done")
    else:
        with h5py.File(p_path, "x") as f:
            f.attrs.update(wanted)
            f.attrs["counts_per_probability"] = rt
            f.attrs["model_version"] = template.model_version
            f.attrs["model_counts"] = template.model_counts
            f.attrs["model_livetime"] = template.model_livetime
            f.attrs["description"] = ("P_i: NF density integrated per CDS bin (dimensionless), spacecraft frame, "
                                      "indexed by pixel; expected counts in [tmin, tmax] = counts_per_probability * P")
            f.create_dataset("pixels", data=order)
            f.create_dataset("pixel_done", data=np.zeros(npix, dtype=bool))
            for key in ("P", "error", "tolerance"):
                f.create_dataset(key, data=np.full((n_em, n_phi, npix), np.nan))
            f.create_dataset("bin_done", data=np.zeros((n_em, n_phi, npix), dtype=bool))
            for key in ("n_cells", "bin_evaluations"):
                f.create_dataset(key, data=np.zeros((n_em, n_phi, npix), dtype=np.int64))
        pixel_done = np.zeros(npix, dtype=bool)
        print(f"Writing {p_path}")

    # One pixel at a time (bounded memory), saved after each
    todo = order[~pixel_done[order]]
    cost_todo = cost[todo].sum()
    start_time = time.perf_counter()
    cost_done = 0.0
    for i, p in enumerate(todo):
        t0 = time.perf_counter()
        template.compute(axes, rt, [p], pixels_per_run=1, verbose=False, **cuts, **STOPPING)

        # Save this pixel; "pixel_done" last, so a crash mid-write leaves the pixel to redo
        with h5py.File(p_path, "r+") as f:
            f["P"][:, :, p] = template.probability[:, :, p]
            f["error"][:, :, p] = template.error[:, :, p]
            f["tolerance"][:, :, p] = template.tolerance[:, :, p]
            f["bin_done"][:, :, p] = template.done[:, :, p]
            f["n_cells"][:, :, p] = template.n_cells[:, :, p]
            f["bin_evaluations"][:, :, p] = template.bin_evaluations[:, :, p]
            f["pixel_done"][p] = True

        cost_done += cost[p]
        elapsed = time.perf_counter() - start_time
        left = elapsed / cost_done * (cost_todo - cost_done)
        print(f"pixel {p:4d} ({i + 1}/{len(todo)}): {time.perf_counter() - t0:7.0f} s, "
              f"{int(template.bin_evaluations[:, :, p].sum()):>11,} evaluations, "
              f"{int((~template.done[:, :, p]).sum()):3d} bins not done | {elapsed / 3600:6.1f} h, "
              f"~{left / 3600:.1f} h left", flush=True)

    print("Finished." if args.max_pixels is None else "Test run finished.")


if __name__ == "__main__":
    main()
