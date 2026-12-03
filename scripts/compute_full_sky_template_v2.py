"""Full-sky binned background template of Pascal's version 2 NF model, time-averaged over DC4.

Run from the project root (about 7-8 h on the Mac; resumes if interrupted):

    .venv/bin/python scripts/compute_full_sky_template_v2.py
    .venv/bin/python scripts/compute_full_sky_template_v2.py --max-pixels 2   # quick test run

Version 2 (``model/nfbackground_v2-00.pt``) is the total DC4 background with a
time-dependent density p(x | t) and rate R(t). ``TimeAveragedNFDensity``
replaces it by the count-weighted time average over the intervals of the
orientation file (one random time per integration point, from a pool
distributed like the expected counts); ``TimeAveragedTemplate`` integrates
that average per bin exactly as ``NFBinnedTemplate`` does for a version 3
part. See src/nf_template/time_averaged.py.

This is the version 2 counterpart of scripts/compute_full_sky_template.py
(version 3 parts), which is not changed.

Inputs and settings
-------------------
Binning, quadrature and template settings: block ``dc4_511keV_v2`` of
config/nf_template_settings.yaml (validated in
notebooks/02_511_template/18_nf_v2_511_convergence.ipynb). It differs from the
version 3 block ``dc4_511keV`` by the equator option (``equator_psi_cuts_deg``,
``equator_points``) and by the Phi breaks (no extra breaks around 90 deg).
All settings are written into the output files. Command-line options only
choose how the run is done, not what is computed.

Random times: before each step the generator of the per-point times is
seeded with (SEED, first pixel of the step). A resumed run with the same
--pixels-per-step therefore gives the same numbers as an uninterrupted one.

Output (default: data/NF_background/template/)
------
1. nf_v2_time-averaged_511keV_P.hdf5 -- written while running, one save per step:
       pixels               (3072,)        pixel indices (RING, NSIDE 16), in computing order
       P                    (1, 60, 3072)  P_i, time-averaged NF density integrated per bin (dimensionless; NaN = not done)
       subpixel_level_used  (3072,)        level each pixel really got
       done                 (3072,)        True once the pixel is stored
   plus all settings and model_counts, model_livetime (time-averaged normalization) as attributes.
2. When every pixel is done, the expected counts in [TMIN, TMAX] as histpy
   Histograms (axes Em, Phi, PsiChi), as ``NFBinnedTemplate.get_binned_background``:
       nf_v2_time-averaged_511keV_DC4binning_local.hdf5      spacecraft frame
       nf_v2_time-averaged_511keV_DC4binning_galactic.hdf5   Galactic frame
   N_i = R * T * P_i, R = model_counts / model_livetime (DC4 mean rate), T = live time in [TMIN, TMAX].
   TMIN, TMAX cover the whole orientation file, the same intervals as the time average.

If file 1 exists, the run resumes with the pixels not done yet, provided all
settings in the file match; otherwise it stops without changing the file.
Existing count histograms are never overwritten.

Cost: as one version 3 part (about 6.8 h on the Mac), plus the equator ring
(64 pixels, 8 x the sky nodes of an ordinary pixel): about 15 % more.
"""

import argparse
import sys
import time
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import torch
import yaml
from astropy.time import Time
from histpy import Axes, Axis, HealpixAxis, Histogram
from scoords import SpacecraftFrame
from cosipy.spacecraftfile import SpacecraftHistory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))            # so that "src.nf_template" is found
from src.nf_template import galactic_conversion_matrix, ring_from_pole   # noqa: E402
from src.nf_template.time_averaged import TimeAveragedNFDensity, TimeAveragedTemplate   # noqa: E402

# ---------------------------------------------------------------------------
# Settings (the inputs of the template)
# ---------------------------------------------------------------------------

# Version 2 model (time-dependent total background) and orientation file
MODEL_PATH = PROJECT_ROOT / "model/nfbackground_v2-00.pt"
ORI_PATH = PROJECT_ROOT / "data/DC4_orientation.ori"

# Settings block of the yaml
SETTINGS_PATH = PROJECT_ROOT / "config/nf_template_settings.yaml"
SETTINGS_BLOCK = "dc4_511keV_v2"

# Time window of the analysis [unix s] (as compute_full_sky_template.py): the whole orientation file
TMIN, TMAX = 1835487300.036206, 1843467254.887687

# Seed of the per-point random times (reset before each step with the step's first pixel)
SEED = 0

# Attitude grouping for the Galactic rotation (default of get_binned_background)
SCATT_NSIDE = 32

# Torch settings of the density (>= 2048 points per call is fastest on the M5)
BATCH_SIZE = 4096
DEVICE = "cpu"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/NF_background/template"
OUTPUT_NAME = "nf_v2_time-averaged"


def load_settings():
    """Binning, quadrature, template and time-average settings from the yaml block."""
    with open(SETTINGS_PATH) as f:
        block = yaml.safe_load(f)[SETTINGS_BLOCK]
    binning = block["binning"]
    em_edges_kev = np.asarray(binning["em_edges_kev"], dtype=float)
    phi_edges_deg = np.arange(0, 181, binning["phi_bin_deg"], dtype=float)
    quadrature = dict(block["quadrature"])
    subpixel_level = quadrature.pop("subpixel_level")
    return (em_edges_kev, phi_edges_deg, binning["nside"], binning["scheme"],
            subpixel_level, quadrature, dict(block["template"]), dict(block["time_average"]))


def settings_as_attrs(em_edges_kev, phi_edges_deg, nside, scheme, subpixel_level, quadrature,
                      template_settings, time_average):
    """All settings as HDF5 attributes (to save, and to compare when resuming)."""
    attrs = {
        "model_file": MODEL_PATH.name,
        "ori_file": ORI_PATH.name,
        "settings_block": SETTINGS_BLOCK,
        "tmin": TMIN,
        "tmax": TMAX,
        "em_edges_kev": em_edges_kev,
        "phi_edges_deg": phi_edges_deg,
        "nside": nside,
        "scheme": scheme,
        "subpixel_level": subpixel_level,
        "n_em_per_bin": quadrature["n_em_per_bin"],
        "n_phi_per_bin": quadrature["n_phi_per_bin"],
        "em_breaks_kev": np.asarray(quadrature["em_breaks_kev"], dtype=float),
        "phi_breaks_deg": np.asarray(quadrature["phi_breaks_deg"], dtype=float),
        "scatt_nside": SCATT_NSIDE,
        "n_pool": time_average["n_pool"],
        "pool_seed": time_average["pool_seed"],
        "seed": SEED,
    }
    attrs.update(template_settings)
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
    parser.add_argument("--threads", type=int, default=4, help="Torch threads (4 measured fastest).")
    parser.add_argument("--pixels-per-step", type=int, default=48, help="Ordinary pixels computed between two saves.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Only the first n pixels (test; no count histograms).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    for path in (MODEL_PATH, ORI_PATH, SETTINGS_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)

    (em_edges_kev, phi_edges_deg, nside, scheme, subpixel_level, quadrature,
     template_settings, time_average) = load_settings()
    # The time average must use the orientation file named in the yaml
    if (PROJECT_ROOT / time_average["ori"]).resolve() != ORI_PATH.resolve():
        raise RuntimeError(f"yaml time_average.ori is {time_average['ori']}, script uses {ORI_PATH}.")

    # Binning as histpy Axes with the labels NFBinnedTemplate expects
    axes = Axes([Axis(em_edges_kev * u.keV, label="Em"),
                 Axis(phi_edges_deg * u.deg, label="Phi"),
                 HealpixAxis(nside=nside, scheme=scheme, label="PsiChi")])

    # Time-averaged version 2 density and its template
    averaged = TimeAveragedNFDensity.from_files(MODEL_PATH, ORI_PATH, n_pool=time_average["n_pool"],
                                                pool_seed=time_average["pool_seed"], seed=SEED,
                                                batch_size=BATCH_SIZE, device=DEVICE)
    template = TimeAveragedTemplate(averaged, **template_settings)
    print(f"model {MODEL_PATH.name}, version {template.model_version}, model_counts {template.model_counts:,.0f}, "
          f"model_livetime {template.model_livetime:,.0f} s")

    # Computing order: ordinary, near-pole and equator pixels first, the 8 slow polar pixels last
    npix = 12 * nside**2
    nest = scheme == "nested"
    all_pixels = np.arange(npix)
    is_polar = ring_from_pole(nside, all_pixels, nest) <= template.polar_rings
    order = np.concatenate([all_pixels[~is_polar], all_pixels[is_polar]])
    if args.max_pixels is not None:
        order = order[:args.max_pixels]

    name = OUTPUT_NAME + (f"_test{args.max_pixels}" if args.max_pixels is not None else "")
    p_path = args.output_dir / f"{name}_511keV_P.hdf5"
    p_path.parent.mkdir(parents=True, exist_ok=True)
    wanted = settings_as_attrs(em_edges_kev, phi_edges_deg, nside, scheme, subpixel_level, quadrature,
                               template_settings, time_average)
    n_em, n_phi = len(em_edges_kev) - 1, len(phi_edges_deg) - 1

    # Create the file, or check it before resuming
    if p_path.exists():
        with h5py.File(p_path, "r") as f:
            if not same_attrs(dict(f.attrs), wanted) or not np.array_equal(f["pixels"][:], order):
                raise RuntimeError(f"{p_path} exists with different settings or pixels; not changed.")
            done = f["done"][:]
        print(f"Resuming {p_path}: {done[order].sum()} of {len(order)} pixels already done")
    else:
        with h5py.File(p_path, "x") as f:
            f.attrs.update(wanted)
            f.attrs["model_version"] = template.model_version
            f.attrs["model_counts"] = template.model_counts
            f.attrs["model_livetime"] = template.model_livetime
            f.attrs["description"] = ("P_i: time-averaged NF density (version 2, DC4) integrated per CDS bin "
                                      "(dimensionless), spacecraft frame, indexed by pixel; "
                                      "expected counts in the model livetime = model_counts * P")
            f.create_dataset("pixels", data=order)
            f.create_dataset("P", data=np.full((n_em, n_phi, npix), np.nan))
            f.create_dataset("subpixel_level_used", data=np.full(npix, -1, dtype=np.int64))
            f.create_dataset("done", data=np.zeros(npix, dtype=bool))
        done = np.zeros(npix, dtype=bool)
        print(f"Writing {p_path}")

    # Steps: ordinary pixels in groups of --pixels-per-step, polar pixels one per step
    todo = order[~done[order]]
    todo_polar = is_polar[todo]
    steps = [todo[~todo_polar][i:i + args.pixels_per_step]
             for i in range(0, (~todo_polar).sum(), args.pixels_per_step)]
    steps += [np.array([p]) for p in todo[todo_polar]]

    cost = [template.n_evaluations(axes, step, subpixel_level, **quadrature) for step in steps]
    print(f"{len(todo)} pixels to do in {len(steps)} steps, {sum(cost):,} evaluations")

    start_time = time.perf_counter()
    for i, step_pixels in enumerate(steps):
        # Per-step seed of the random times: same numbers after a resume
        averaged._rng = np.random.default_rng((SEED, int(step_pixels[0])))

        # The integral of these pixels
        P = template.compute(axes, step_pixels, subpixel_level=subpixel_level, verbose=False, **quadrature)

        # Save this step; "done" last, so a crash mid-write leaves those pixels to redo
        with h5py.File(p_path, "r+") as f:
            for j, p in enumerate(step_pixels):          # one pixel at a time (h5py needs sorted indices otherwise)
                f["P"][:, :, p] = P[:, :, j]
                f["subpixel_level_used"][p] = template.subpixel_level_used[p]
            done_all = f["done"][:]
            done_all[step_pixels] = True
            f["done"][:] = done_all

        elapsed = time.perf_counter() - start_time
        evaluations_done = sum(cost[:i + 1])
        left = elapsed / evaluations_done * (sum(cost) - evaluations_done)
        print(f"step {i + 1}/{len(steps)}: {done_all[order].sum()}/{len(order)} pixels, {elapsed / 60:.1f} min, "
              f"{evaluations_done / elapsed:,.0f} evaluations/s, ~{left / 60:.0f} min left", flush=True)

    if args.max_pixels is not None:
        print("Test run finished (no count histograms).")
        return

    # --- All pixels done: expected counts in [TMIN, TMAX], as in get_binned_background ---
    with h5py.File(p_path, "r") as f:
        if not f["done"][:].all():
            raise RuntimeError("Not all pixels are done.")
        P_all = f["P"][:]

    history = SpacecraftHistory.open(ORI_PATH).select_interval(Time(TMIN, format="unix"), Time(TMAX, format="unix"))
    rate = template.model_counts / template.model_livetime                  # DC4 mean rate [events / s]
    livetime = float(history.livetime.to_value(u.s).sum())                  # live time in the window [s]

    def counts_axes(coordsys):
        return Axes([Axis(em_edges_kev * u.keV, label="Em"),
                     Axis(phi_edges_deg * u.deg, label="Phi"),
                     HealpixAxis(nside=nside, scheme=scheme, coordsys=coordsys, label="PsiChi")])

    # Local frame: N = R * T * P
    local = Histogram(counts_axes(SpacecraftFrame()), contents=rate * livetime * P_all)
    local_path = args.output_dir / f"{name}_511keV_DC4binning_local.hdf5"
    local.write(local_path, overwrite=False)
    print(f"Wrote {local_path}: total {float(local.contents.sum()):,.1f} counts, live time {livetime:,.1f} s")

    # Galactic frame: rotate with W (live time each Galactic pixel spends in each local pixel)
    W = galactic_conversion_matrix(history, nside, nest, SCATT_NSIDE)
    galactic = Histogram(counts_axes("galactic"), contents=rate * (P_all @ W.T))
    galactic_path = args.output_dir / f"{name}_511keV_DC4binning_galactic.hdf5"
    galactic.write(galactic_path, overwrite=False)
    print(f"Wrote {galactic_path}: total {float(galactic.contents.sum()):,.1f} counts")
    print("Finished.")


if __name__ == "__main__":
    main()
