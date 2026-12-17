"""Full-sky binned background template of one NF component (--part) by VEGAS (NFVegasTemplate), Crab continuum binning.

Run from the project root (saves after every pixel; resumes if interrupted):

    .venv/bin/python scripts/compute_template_vegas_v3.py --part 1
    .venv/bin/python scripts/compute_template_vegas_v3.py --part 1 --max-pixels 2   # quick test run

Inputs and settings
-------------------
Binning: block dc4_crab_continuum of config/nf_template_settings.yaml (10 Em x 30 Phi x
NSIDE 8 RING). VEGAS settings: its "vegas" sub-block (z_tol, points per iteration,
iterations, chi = 0 seam strip; validated on part 01 test pixels in notebook 38).
Time window and orientation file: the constants below (DC4, as notebook 38).
--part chooses the model file (model/nfbackground_part-0X_v3-00.fits). Seed SEED: each
pixel gets its own random generator (seed, pixel), so a pixel gives the same result
whatever order or block it is computed in. All settings are written into the output file.

Pixel order: every 16th pixel first (pixels 0, 16, 32, ...), then 1, 17, 33, ... So the
first 48 pixels done are spread over the whole sky (poles, chi = 0 seam, equator), and
a run stopped early is already a sky sample.

Output (default: data/NF_background/template/crab/), X = part number
------
1. part-0X_v3-00_dc4_crab_continuum_vegas_P.hdf5 -- written after every pixel:
       pixels            (768,)          pixel indices (RING, NSIDE 8), in computing order
       P                 (10, 30, 768)   P_i, NF density integrated per bin (dimensionless; NaN = not done)
       P_error           (10, 30, 768)   VEGAS error (1 sigma) of P_i
       q_value           (10, 30, 768)   Q of each bin (consistency of its result iterations)
       n_evaluations     (768,)          density evaluations per pixel (warm-up included)
       n_iterations      (768,)          result iterations per pixel (= nitn_max: stopped at the limit)
       seconds           (768,)          run time per pixel [s]
       done              (768,)          True once the pixel is stored
   plus all settings, model_counts, model_livetime and counts_per_probability (R * T) as attributes.
   Expected counts N = counts_per_probability * P, their error counts_per_probability * P_error.
2. When every pixel is done, the expected counts in [TMIN, TMAX] as histpy Histograms
   (axes Em, Phi, PsiChi), N_i = R * T * P_i, as NFVegasTemplate.get_binned_background:
       part-0X_v3-00_dc4_crab_continuum_vegas_local.hdf5      spacecraft frame
       part-0X_v3-00_dc4_crab_continuum_vegas_galactic.hdf5   Galactic frame

If file 1 exists, the run resumes with the pixels not done yet, provided all settings in
the file match; otherwise it stops without changing the file. Count histograms are never
overwritten.

Parallel runs: --n-blocks N --block b computes every N-th pixel of the order into its own
file <name>_block<b>of<N>_P.hdf5; when all blocks are finished, --combine (same --part,
--n-blocks) writes file 1 and the count histograms.

Cost (notebook 38, part 01, Mac, 4 threads): 485-1,037 s per pixel (pixels 0, 148, 336);
other pixels and parts not measured.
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
from src.nf_template import NFVegasTemplate, galactic_conversion_matrix   # noqa: E402

# ---------------------------------------------------------------------------
# Settings (the inputs of the template)
# ---------------------------------------------------------------------------

# NF model of one component (version 3.00; the part is chosen with --part) and orientation file
MODEL_PATH_PATTERN = "model/nfbackground_part-{part:02d}_v3-00.fits"
ORI_PATH = PROJECT_ROOT / "data/DC4_orientation.ori"

# Time window of the analysis [unix s] (DC4; dataio_continuum.yaml, as printed in notebook 38 Setup)
TMIN, TMAX = 1835487300.036206, 1843467254.887687

# Settings file: binning and VEGAS settings
SETTINGS_PATH = PROJECT_ROOT / "config/nf_template_settings.yaml"
SETTINGS_BLOCK = "dc4_crab_continuum"

# Seed of the random numbers (each pixel: generator (SEED, pixel)); 1 as notebook 38 Sections 2-3, so pixels 0 and 148
# must reproduce its seed-1 results (totals 115,475.3 and 142,111.6 counts)
SEED = 1

# Every ORDER_STRIDE-th pixel first, so an early stop leaves a sample of the whole sky
ORDER_STRIDE = 16

# Attitude grouping for the Galactic rotation (default of get_binned_background)
SCATT_NSIDE = 32

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/NF_background/template/crab"


def settings_from_yaml():
    """Binning (Em edges, Phi edges, NSIDE, scheme) and VEGAS settings (integrator, seam strip) of the block."""
    with open(SETTINGS_PATH) as f:
        block = yaml.safe_load(f)[SETTINGS_BLOCK]
    binning = block["binning"]
    phi_edges = np.arange(0, 180 + binning["phi_bin_deg"] / 2, binning["phi_bin_deg"])
    integrator = dict(block["vegas"]["integrator"])                  # z_tol, neval_warmup, nitn_warmup, neval_step, nitn_max
    seam_delta_deg = float(block["vegas"]["template"]["seam_delta_deg"])
    return (np.asarray(binning["em_edges_kev"], dtype=float), phi_edges.astype(float), int(binning["nside"]),
            binning["scheme"], integrator, seam_delta_deg)


def settings_as_attrs(model_path, em_edges, phi_edges, nside, scheme, integrator, seam_delta_deg):
    """All settings as HDF5 attributes (to save, and to compare when resuming)."""
    attrs = {
        "model_file": model_path.name,
        "ori_file": ORI_PATH.name,
        "tmin": TMIN,
        "tmax": TMAX,
        "settings_block": SETTINGS_BLOCK,
        "em_edges_kev": em_edges,
        "phi_edges_deg": phi_edges,
        "nside": nside,
        "scheme": scheme,
        "seam_delta_deg": seam_delta_deg,
        "seed": SEED,
        "order_stride": ORDER_STRIDE,
        "scatt_nside": SCATT_NSIDE,
        "integration": "VEGAS (NFVegasTemplate), one run per pixel",
    }
    attrs.update(integrator)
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


def computing_order(npix):
    """Pixels 0, 16, 32, ..., then 1, 17, 33, ...: every prefix is spread over the sky."""
    return np.concatenate([np.arange(start, npix, ORDER_STRIDE) for start in range(ORDER_STRIDE)])


def block_pixels(order, block, n_blocks, max_pixels):
    """Pixels of one block: every n_blocks-th pixel of the computing order, starting at block (first max_pixels only)."""
    pixels = order[block::n_blocks]
    if max_pixels is not None:
        pixels = pixels[:max_pixels]
    return pixels


def create_p_file(p_path, wanted, template, order, n_em, n_phi, npix):
    """Empty output file with every dataset (NaN / -1 / False = not done); refuses to overwrite."""
    with h5py.File(p_path, "x") as f:
        f.attrs.update(wanted)
        f.attrs["model_version"] = template.model_version
        f.attrs["model_counts"] = template.model_counts
        f.attrs["model_livetime"] = template.model_livetime
        f.attrs["description"] = ("P_i: NF density integrated per CDS bin by VEGAS (dimensionless), spacecraft frame, "
                                  "indexed by pixel; expected counts in [tmin, tmax] = counts_per_probability * P")
        f.create_dataset("pixels", data=order)
        for key in ("P", "P_error", "q_value"):
            f.create_dataset(key, data=np.full((n_em, n_phi, npix), np.nan))
        for key in ("n_evaluations", "n_iterations"):
            f.create_dataset(key, data=np.full(npix, -1, dtype=np.int64))
        f.create_dataset("seconds", data=np.full(npix, np.nan))
        f.create_dataset("done", data=np.zeros(npix, dtype=bool))


def write_count_histograms(P_all, name, output_dir, template, history, em_edges, phi_edges, nside, scheme):
    """Expected counts in [TMIN, TMAX] from P of every pixel: spacecraft and Galactic frame (never overwritten)."""
    livetime = float(history.livetime.to_value(u.s).sum())                  # live time in the window [s]

    def counts_axes(coordsys):
        return Axes([Axis(em_edges * u.keV, label="Em"),
                     Axis(phi_edges * u.deg, label="Phi"),
                     HealpixAxis(nside=nside, scheme=scheme, coordsys=coordsys, label="PsiChi")])

    # Local frame: N = R * T * P
    local = Histogram(counts_axes(SpacecraftFrame()), contents=template.rate * livetime * P_all)
    local_path = output_dir / f"{name}_local.hdf5"
    local.write(local_path, overwrite=False)
    print(f"Wrote {local_path}: total {float(local.contents.sum()):,.1f} counts, live time {livetime:,.1f} s")

    # Galactic frame: rotate with W (live time each Galactic pixel spends in each local pixel)
    W = galactic_conversion_matrix(history, nside, scheme == "nested", SCATT_NSIDE)
    galactic = Histogram(counts_axes("galactic"), contents=template.rate * (P_all @ W.T))
    galactic_path = output_dir / f"{name}_galactic.hdf5"
    galactic.write(galactic_path, overwrite=False)
    print(f"Wrote {galactic_path}: total {float(galactic.contents.sum()):,.1f} counts")


def combine_blocks(name, output_dir, n_blocks, order, wanted, template, n_em, n_phi, npix):
    """Check the finished block files and write the one-process P file from them; returns P of every pixel."""
    keys_3d, keys_1d = ("P", "P_error", "q_value"), ("n_evaluations", "n_iterations", "seconds")
    data = {key: np.full((n_em, n_phi, npix), np.nan) for key in keys_3d}
    data.update({key: np.full(npix, -1, dtype=np.int64) for key in keys_1d[:2]})
    data["seconds"] = np.full(npix, np.nan)
    done_all = np.zeros(npix, dtype=bool)

    for block in range(n_blocks):
        block_path = output_dir / f"{name}_block{block}of{n_blocks}_P.hdf5"
        pixels = block_pixels(order, block, n_blocks, None)
        if not block_path.is_file():
            raise FileNotFoundError(block_path)
        with h5py.File(block_path, "r") as f:
            # same settings, same block, same pixels, every pixel done
            if not same_attrs(dict(f.attrs), {**wanted, "block": block, "n_blocks": n_blocks}):
                raise RuntimeError(f"{block_path} has other settings; nothing written.")
            if not np.array_equal(f["pixels"][:], pixels):
                raise RuntimeError(f"{block_path} has other pixels; nothing written.")
            if not f["done"][:][pixels].all():
                raise RuntimeError(f"{block_path}: not all of its pixels are done; nothing written.")
            for key in keys_3d:
                data[key][:, :, pixels] = f[key][:][:, :, pixels]
            for key in keys_1d:
                data[key][pixels] = f[key][:][pixels]
        done_all[pixels] = True
        print(f"block {block}: {len(pixels)} pixels, {block_path.name}")

    if not done_all.all():
        raise RuntimeError("The blocks do not cover every pixel; nothing written.")

    # The P file of a one-process run (refuses to overwrite)
    p_path = output_dir / f"{name}_P.hdf5"
    create_p_file(p_path, wanted, template, order, n_em, n_phi, npix)
    with h5py.File(p_path, "r+") as f:
        f.attrs["combined_from_blocks"] = n_blocks
        for key, value in data.items():
            f[key][...] = value
        f["done"][:] = done_all
    print(f"Wrote {p_path} from {n_blocks} blocks")
    return data["P"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, required=True, choices=[1, 2, 3, 4, 5],
                        help="NF component: model/nfbackground_part-0X_v3-00.fits.")
    parser.add_argument("--threads", type=int, default=4, help="Torch threads (4 measured fastest).")
    parser.add_argument("--max-pixels", type=int, default=None, help="Only the first n pixels (test; no count histograms).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-blocks", type=int, default=1,
                        help="Split the pixels into this many blocks, one process per block (default 1: all pixels).")
    parser.add_argument("--block", type=int, default=0, help="Block computed by this process (0 ... n-blocks - 1).")
    parser.add_argument("--combine", action="store_true",
                        help="Do not compute: combine the finished files of the --n-blocks blocks into the P file "
                             "and write the count histograms.")
    args = parser.parse_args()
    if args.n_blocks < 1 or not 0 <= args.block < args.n_blocks:
        raise ValueError(f"Need n-blocks >= 1 and block in [0, n-blocks - 1]; got {args.block}, {args.n_blocks}.")
    if args.combine and (args.n_blocks == 1 or args.max_pixels is not None):
        raise ValueError("--combine needs --n-blocks > 1 and no --max-pixels.")

    # Settings
    em_edges, phi_edges, nside, scheme, integrator, seam_delta_deg = settings_from_yaml()
    print(f"settings from {SETTINGS_PATH.name}, block {SETTINGS_BLOCK}")
    print(f"  binning: Em {len(em_edges) - 1} bins {em_edges[0]:g}-{em_edges[-1]:g} keV, Phi {len(phi_edges) - 1} bins, "
          f"NSIDE {nside} {scheme}")
    print(f"  VEGAS: {integrator}, seam strip {seam_delta_deg} deg, seed {SEED}")

    model_path = PROJECT_ROOT / MODEL_PATH_PATTERN.format(part=args.part)
    for path in (model_path, ORI_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)

    # Binning as histpy Axes with the labels NFVegasTemplate expects
    axes = Axes([Axis(em_edges * u.keV, label="Em"),
                 Axis(phi_edges * u.deg, label="Phi"),
                 HealpixAxis(nside=nside, scheme=scheme, label="PsiChi")])

    template = NFVegasTemplate(model_path, seam_delta_deg=seam_delta_deg)
    print(f"model {model_path.name}, version {template.model_version}, model_counts {template.model_counts:,.0f}")

    # R * T: expected counts per unit P in [TMIN, TMAX] (also the stopping rule's counts_per_probability)
    history = SpacecraftHistory.open(ORI_PATH).select_interval(Time(TMIN, format="unix"), Time(TMAX, format="unix"))
    livetime = float(history.livetime.to_value(u.s).sum())
    counts_per_probability = template.rate * livetime
    print(f"R = {template.rate:.4f} counts/s | T = {livetime:,.0f} s | R * T = {counts_per_probability:,.0f} counts")

    npix = 12 * nside**2
    n_em, n_phi = len(em_edges) - 1, len(phi_edges) - 1
    order = computing_order(npix)
    name = f"part-{args.part:02d}_v3-00_{SETTINGS_BLOCK}_vegas"
    if args.max_pixels is not None:
        name += f"_test{args.max_pixels}"
    wanted = settings_as_attrs(model_path, em_edges, phi_edges, nside, scheme, integrator, seam_delta_deg)
    wanted["counts_per_probability"] = counts_per_probability

    # --combine: block files -> P file and count histograms, nothing computed
    if args.combine:
        P_all = combine_blocks(name, args.output_dir, args.n_blocks, order, wanted, template, n_em, n_phi, npix)
        write_count_histograms(P_all, name, args.output_dir, template, history, em_edges, phi_edges, nside, scheme)
        print("Finished.")
        return

    # Pixels of this process: all (one process) or those of its block (file name and attributes say which block)
    order = block_pixels(order, args.block, args.n_blocks, args.max_pixels)
    if args.n_blocks > 1:
        p_path = args.output_dir / f"{name}_block{args.block}of{args.n_blocks}_P.hdf5"
        wanted = {**wanted, "block": args.block, "n_blocks": args.n_blocks}
    else:
        p_path = args.output_dir / f"{name}_P.hdf5"
    p_path.parent.mkdir(parents=True, exist_ok=True)

    # Create the file, or check it before resuming
    if p_path.exists():
        with h5py.File(p_path, "r") as f:
            if not same_attrs(dict(f.attrs), wanted) or not np.array_equal(f["pixels"][:], order):
                raise RuntimeError(f"{p_path} exists with different settings or pixels; not changed.")
            done = f["done"][:]
        print(f"Resuming {p_path}: {done[order].sum()} of {len(order)} pixels already done")
    else:
        create_p_file(p_path, wanted, template, order, n_em, n_phi, npix)
        done = np.zeros(npix, dtype=bool)
        print(f"Writing {p_path}")

    todo = order[~done[order]]
    print(f"{len(todo)} pixels to do", flush=True)

    seconds_this_run = []
    for i, pixel in enumerate(todo):
        # The integral of this pixel (same settings every call: earlier pixels stay stored in the template)
        start = time.perf_counter()
        template.compute(axes, counts_per_probability, pixels=[int(pixel)], seed=SEED, verbose=False, **integrator)
        seconds = time.perf_counter() - start

        # Save this pixel; "done" last, so a crash mid-write leaves it to redo
        with h5py.File(p_path, "r+") as f:
            f["P"][:, :, pixel] = template.probability[:, :, pixel]
            f["P_error"][:, :, pixel] = template.probability_error[:, :, pixel]
            f["q_value"][:, :, pixel] = template.q_value[:, :, pixel]
            f["n_evaluations"][pixel] = template.n_evaluations_used[pixel]
            f["n_iterations"][pixel] = template.n_iterations_used[pixel]
            f["seconds"][pixel] = seconds
            done_all = f["done"][:]
            done_all[pixel] = True
            f["done"][:] = done_all

        # Progress: this pixel, the goal, and the time left at this run's mean time per pixel
        seconds_this_run.append(seconds)
        counts = counts_per_probability * template.probability[:, :, pixel]
        error = counts_per_probability * template.probability_error[:, :, pixel]
        n_above = int(np.sum(error > integrator["z_tol"] * np.sqrt(np.maximum(counts, 1.0))))
        at_limit = template.n_iterations_used[pixel] >= integrator["nitn_max"]
        left_h = np.mean(seconds_this_run) * (len(todo) - i - 1) / 3600
        print(f"pixel {pixel} ({done_all[order].sum()}/{len(order)}): {int(template.n_evaluations_used[pixel]):,} "
              f"evaluations, {int(template.n_iterations_used[pixel])} iterations, {seconds:.0f} s, N {counts.sum():,.1f}, "
              f"bins above goal {n_above}, at limit {at_limit} | mean {np.mean(seconds_this_run):.0f} s/pixel, "
              f"~{left_h:.1f} h left", flush=True)

    if args.max_pixels is not None:
        print("Test run finished (no count histograms).")
        return
    if args.n_blocks > 1:
        print(f"Block {args.block} of {args.n_blocks} finished. When every block is, run again with --combine.")
        return

    # --- All pixels done: expected counts in [TMIN, TMAX], as in get_binned_background ---
    with h5py.File(p_path, "r") as f:
        if not f["done"][:].all():
            raise RuntimeError("Not all pixels are done.")
        P_all = f["P"][:]

    write_count_histograms(P_all, name, args.output_dir, template, history, em_edges, phi_edges, nside, scheme)
    print("Finished.")


if __name__ == "__main__":
    main()
