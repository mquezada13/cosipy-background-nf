"""Full-sky binned background template of one NF component (--part): FINAL settings, all fixes on.

Run from the project root (takes ~6.5 h per part; resumes if interrupted):

    .venv/bin/python scripts/compute_template_v3.py --part 2
    .venv/bin/python scripts/compute_template_v3.py --part 2 --max-pixels 2   # quick test run

Other lines: binning, quadrature and template settings from a block of
config/nf_template_settings.yaml (the block's base settings plus the part's own
entry under "components"):

    .venv/bin/python scripts/compute_template_v3.py --settings-block dc4_1173keV --part 2

This is the full-sky version of the last test of notebook 09 (Section 11.2):
``NFBinnedTemplate`` with its default settings (chi = 0 strip and pole
corrections on), the FINAL Em / Phi quadrature, sub-pixel level k = 2, the DC4
511 keV binning, and the DC4 time window.

Inputs and settings
-------------------
Without --settings-block, all inputs are the constants in the "Settings" block
below (DC4 511 keV); with it, binning, quadrature and template settings come from
the yaml block, and the time window and orientation file stay as below. All are
written into the output files. --part chooses the model file
(model/nfbackground_part-0X_v3-00.fits); the other command-line options only
choose how the run is done, not what is computed.

The part 01 template in data/NF_background/template/ was computed with the
earlier Phi breaks [15.5, 16, 16.5, 17] (notebook 09). Parts 02-04 use the
breaks below, validated in notebook 13; with them part 01 changes by <= 0.13%
in the bin 90-93 deg (notebook 13, Section 6).

Output (default: data/NF_background/template/), X = part number
------
1. part-0X_FINAL_k2_P.hdf5 -- written while running, one save per step:
       pixels               (3072,)        pixel indices (RING, NSIDE 16), in computing order
       P                    (1, 60, 3072)  P_i, NF density integrated per bin (dimensionless; NaN = not done)
       subpixel_level_used  (3072,)        level each pixel really got (2; 3 near the poles; 5 + refinement at the poles)
       done                 (3072,)        True once the pixel is stored
   plus all settings and model_counts, model_livetime as attributes.
   Indexed by pixel number: P[:, :, p] is pixel p.
   With --settings-block B: part-0X_v3-00_B_k2_P.hdf5, and the histograms below
   are named part-0X_v3-00_B_k2_{local,galactic}.hdf5.
2. When every pixel is done, the expected counts in [TMIN, TMAX] as histpy
   Histograms (axes Em, Phi, PsiChi), in the same way as
   ``NFBinnedTemplate.get_binned_background``:
       part-0X_FINAL_k2_511keV_DC4binning_local.hdf5      spacecraft frame
       part-0X_FINAL_k2_511keV_DC4binning_galactic.hdf5   Galactic frame
   N_i = R * T * P_i, R = model_counts / model_livetime, T = live time from the .ori file.

If file 1 exists, the run resumes with the pixels not done yet, provided all
settings in the file match; otherwise it stops without changing the file.
Existing count histograms are never overwritten.

Parallel runs (one part on several processes)
---------------------------------------------
--n-blocks N splits the pixels into N blocks (every N-th pixel of the computing
order, so each block gets ordinary, near-pole and polar pixels); start one
process per block with --block 0 ... N-1. Each block writes its own file
<name>_block<b>of<N>_P.hdf5 (same layout as file 1, only its pixels filled;
resumes like file 1) and no count histograms. When all blocks are finished,
one more call with --combine (same --part, --settings-block, --n-blocks)
checks the block files, writes file 1 (<name>_P.hdf5) and the count histograms:

    .venv/bin/python scripts/compute_template_v3.py --settings-block dc4_1173keV --part 4 --n-blocks 4 --block 0
    ...                                                                                     --n-blocks 4 --block 3
    .venv/bin/python scripts/compute_template_v3.py --settings-block dc4_1173keV --part 4 --n-blocks 4 --combine

The result is the same as a run in one process (each pixel is computed independently).

Cost: ~2,208 evaluations per sky node (8 Em x 276 Phi nodes). Ordinary pixels
16 sky nodes, near-pole pixels 64, polar pixels ~1,850 (~13 min each, done last,
one per step). About 6.5 h per part at ~6,500 evaluations/s.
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
from src.nf_template import NFBinnedTemplate, galactic_conversion_matrix, ring_from_pole   # noqa: E402

# ---------------------------------------------------------------------------
# Settings (the inputs of the template)
# ---------------------------------------------------------------------------

# NF model of one component (version 3.00; the part is chosen with --part) and orientation file
MODEL_PATH_PATTERN = "model/nfbackground_part-{part:02d}_v3-00.fits"
ORI_PATH = PROJECT_ROOT / "data/DC4_orientation.ori"

# Time window of the analysis [unix s] (as in notebook 09)
TMIN, TMAX = 1835487300.036206, 1843467254.887687

# DC4 511 keV imaging binning (dataio_511.yaml; checked against the notebook 08 histograms in notebook 09)
EM_EDGES_KEV = [509.0, 513.0]              # 1 energy bin
PHI_EDGES_DEG = np.arange(0, 181, 3)       # 60 bins of 3 deg
NSIDE, SCHEME = 16, "ring"                 # PsiChi: 3072 pixels

# Sky: sub-pixel level k (4**k sky nodes per ordinary pixel; more near the poles, see TEMPLATE_SETTINGS)
SUBPIXEL_LEVEL = 2

# Em and Phi quadrature: FINAL of notebook 09 (Sections 5-6), Phi breaks extended in notebook 13 (Section 6.2):
# 4 GL points on each side of 511 keV, 4 per Phi bin; bin 15-18 deg split at the edge near 16 deg,
# bin 87-90 deg split at 89.5 deg and bin 90-93 deg split at the peak just above 90 deg (parts 03, 04)
FINAL = dict(n_em_per_bin=4, n_phi_per_bin=4, em_breaks_kev=[511.0],
             phi_breaks_deg=[15.5, 16.0, 16.5, 17.0, 89.5, 90.5, 91.0, 91.5, 92.0])

# Template settings: the defaults of NFBinnedTemplate (all fixes on), written out so they are visible and saved
TEMPLATE_SETTINGS = dict(
    batch_size=4096,               # points per forward pass (>= 2048 keeps results bit-identical)
    device="cpu",
    seam_delta_deg=0.2,            # chi = 0 strip
    polar_rings=1,                 # polar pixels: the HEALPix ring touching each pole ...
    polar_subpixel_level=5,        # ... at level 5 ...
    pole_colat_deg=1.0,            # ... and sub-pixels within 1 deg of the pole ...
    pole_subpixel_level=7,         # ... at level 7
    near_pole_rings=3,             # pixels in the first 3 rings from a pole ...
    near_pole_subpixel_level=3,    # ... at least level 3
)

# Attitude grouping for the Galactic rotation (default of get_binned_background)
SCATT_NSIDE = 32

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/NF_background/template"

# Settings file (used with --settings-block): keys of a component entry that are NFBinnedTemplate options,
# and keys that are Em / Phi quadrature settings
SETTINGS_PATH = PROJECT_ROOT / "config/nf_template_settings.yaml"
TEMPLATE_KEYS = ("seam_delta_deg", "polar_rings", "polar_subpixel_level", "pole_colat_deg", "pole_subpixel_level",
                 "near_pole_rings", "near_pole_subpixel_level", "equator_psi_cuts_deg", "equator_points",
                 "seam_pixel_subpixel_level", "seam_near_pole_rings", "seam_near_pole_subpixel_level")
QUAD_KEYS = ("n_em_per_bin", "n_phi_per_bin", "em_breaks_kev", "phi_breaks_deg")


def settings_from_yaml(block_name, part):
    """Binning, sky level, Em / Phi quadrature and template settings of one part, from a block of the settings file.

    The part's entry under "components" overrides the block's base settings key by key
    (e.g. its phi_breaks_deg replaces the block's list, its subpixel_level the block's k).
    """
    with open(SETTINGS_PATH) as f:
        block = yaml.safe_load(f)[block_name]
    component = block.get("components", {}).get(f"part-{part:02d}", {})
    binning = block["binning"]
    phi_edges = np.arange(0, 180 + binning["phi_bin_deg"] / 2, binning["phi_bin_deg"])

    # Template: base settings of the block, then the part's own sky settings
    template_settings = dict(batch_size=4096, device="cpu")
    template_settings.update(block["template"])
    for key, value in component.items():
        if key in TEMPLATE_KEYS:
            template_settings[key] = value

    # Quadrature: base settings of the block, then the part's own Em / Phi settings
    quadrature = {key: block["quadrature"][key] for key in QUAD_KEYS}
    for key, value in component.items():
        if key in QUAD_KEYS:
            quadrature[key] = value

    # Sky level k: the part's own subpixel_level if its entry has one, else the block's
    subpixel_level = component.get("subpixel_level", block["quadrature"]["subpixel_level"])

    return (list(binning["em_edges_kev"]), phi_edges, binning["nside"], binning["scheme"],
            subpixel_level, quadrature, template_settings)


def settings_as_attrs(model_path):
    """All settings as HDF5 attributes (to save, and to compare when resuming)."""
    attrs = {
        "model_file": model_path.name,
        "ori_file": ORI_PATH.name,
        "tmin": TMIN,
        "tmax": TMAX,
        "em_edges_kev": np.asarray(EM_EDGES_KEV, dtype=float),
        "phi_edges_deg": np.asarray(PHI_EDGES_DEG, dtype=float),
        "nside": NSIDE,
        "scheme": SCHEME,
        "subpixel_level": SUBPIXEL_LEVEL,
        "n_em_per_bin": FINAL["n_em_per_bin"],
        "n_phi_per_bin": FINAL["n_phi_per_bin"],
        "em_breaks_kev": np.asarray(FINAL["em_breaks_kev"], dtype=float),
        "phi_breaks_deg": np.asarray(FINAL["phi_breaks_deg"], dtype=float),
        "scatt_nside": SCATT_NSIDE,
    }
    for key, value in TEMPLATE_SETTINGS.items():
        if key in ("batch_size", "device"):
            continue
        attrs[key] = "none" if value is None else value                # HDF5 cannot store None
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


def block_pixels(order, block, n_blocks, max_pixels):
    """Pixels of one block: every n_blocks-th pixel of the computing order, starting at block (first max_pixels only)."""
    pixels = order[block::n_blocks]
    if max_pixels is not None:
        pixels = pixels[:max_pixels]
    return pixels


def write_count_histograms(P_all, name, counts_suffix, output_dir, template):
    """Expected counts in [TMIN, TMAX] from P of every pixel: spacecraft and Galactic frame (never overwritten)."""
    nest = SCHEME == "nested"
    history = SpacecraftHistory.open(ORI_PATH).select_interval(Time(TMIN, format="unix"), Time(TMAX, format="unix"))
    rate = template.model_counts / template.model_livetime                  # events / s
    livetime = float(history.livetime.to_value(u.s).sum())                  # live time in the window [s]

    def counts_axes(coordsys):
        return Axes([Axis(np.asarray(EM_EDGES_KEV, dtype=float) * u.keV, label="Em"),
                     Axis(np.asarray(PHI_EDGES_DEG, dtype=float) * u.deg, label="Phi"),
                     HealpixAxis(nside=NSIDE, scheme=SCHEME, coordsys=coordsys, label="PsiChi")])

    # Local frame: N = R * T * P
    local = Histogram(counts_axes(SpacecraftFrame()), contents=rate * livetime * P_all)
    local_path = output_dir / f"{name}{counts_suffix}_local.hdf5"
    local.write(local_path, overwrite=False)
    print(f"Wrote {local_path}: total {float(local.contents.sum()):,.1f} counts, live time {livetime:,.1f} s")

    # Galactic frame: rotate with W (live time each Galactic pixel spends in each local pixel)
    W = galactic_conversion_matrix(history, NSIDE, nest, SCATT_NSIDE)
    galactic = Histogram(counts_axes("galactic"), contents=rate * (P_all @ W.T))
    galactic_path = output_dir / f"{name}{counts_suffix}_galactic.hdf5"
    galactic.write(galactic_path, overwrite=False)
    print(f"Wrote {galactic_path}: total {float(galactic.contents.sum()):,.1f} counts")


def combine_blocks(name, output_dir, n_blocks, max_pixels, order, wanted, template, n_em, n_phi, npix):
    """Check the finished block files and write the one-process P file from them; returns P of every pixel."""
    P_all = np.full((n_em, n_phi, npix), np.nan)
    levels = np.full(npix, -1, dtype=np.int64)
    done_all = np.zeros(npix, dtype=bool)
    combined_pixels = []

    for block in range(n_blocks):
        block_path = output_dir / f"{name}_block{block}of{n_blocks}_P.hdf5"
        pixels = block_pixels(order, block, n_blocks, max_pixels)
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
            P_all[:, :, pixels] = f["P"][:][:, :, pixels]
            levels[pixels] = f["subpixel_level_used"][:][pixels]
        done_all[pixels] = True
        combined_pixels.append(pixels)
        print(f"block {block}: {len(pixels)} pixels, {block_path.name}")

    # Every pixel of the order in exactly one block
    combined_pixels = np.concatenate(combined_pixels)
    if len(combined_pixels) != len(np.unique(combined_pixels)) or not done_all[order if max_pixels is None
                                                                               else combined_pixels].all():
        raise RuntimeError("The blocks do not cover every pixel exactly once; nothing written.")

    # The P file of a one-process run (refuses to overwrite)
    p_path = output_dir / f"{name}_P.hdf5"
    with h5py.File(p_path, "x") as f:
        f.attrs.update(wanted)
        f.attrs["model_version"] = template.model_version
        f.attrs["model_counts"] = template.model_counts
        f.attrs["model_livetime"] = template.model_livetime
        f.attrs["combined_from_blocks"] = n_blocks
        f.attrs["description"] = ("P_i: NF density integrated per CDS bin (dimensionless), spacecraft frame, "
                                  "indexed by pixel; expected counts in the model livetime = model_counts * P")
        f.create_dataset("pixels", data=order if max_pixels is None else combined_pixels)
        f.create_dataset("P", data=P_all)
        f.create_dataset("subpixel_level_used", data=levels)
        f.create_dataset("done", data=done_all)
    print(f"Wrote {p_path} from {n_blocks} blocks")
    return P_all


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, required=True, choices=[1, 2, 3, 4, 5],
                        help="NF component: model/nfbackground_part-0X_v3-00.fits.")
    parser.add_argument("--threads", type=int, default=4, help="Torch threads (4 measured fastest).")
    parser.add_argument("--pixels-per-step", type=int, default=48, help="Ordinary pixels computed between two saves.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Only the first n pixels (test; no count histograms).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--settings-block", default=None,
                        help="Block of config/nf_template_settings.yaml (e.g. dc4_1173keV): binning, quadrature and "
                             "template settings from there; default: the 511 keV constants of this script.")
    parser.add_argument("--n-blocks", type=int, default=1,
                        help="Split the pixels into this many blocks, one process per block (default 1: all pixels).")
    parser.add_argument("--block", type=int, default=0, help="Block computed by this process (0 ... n-blocks - 1).")
    parser.add_argument("--combine", action="store_true",
                        help="Do not compute: combine the finished files of the --n-blocks blocks into the P file "
                             "and write the count histograms.")
    args = parser.parse_args()
    if args.n_blocks < 1 or not 0 <= args.block < args.n_blocks:
        raise ValueError(f"Need n-blocks >= 1 and block in [0, n-blocks - 1]; got {args.block}, {args.n_blocks}.")
    if args.combine and args.n_blocks == 1:
        raise ValueError("--combine needs --n-blocks > 1.")

    # Settings from the yaml block replace the 511 keV constants; the time window and .ori file stay
    global EM_EDGES_KEV, PHI_EDGES_DEG, NSIDE, SCHEME, SUBPIXEL_LEVEL, FINAL, TEMPLATE_SETTINGS
    if args.settings_block is not None:
        (EM_EDGES_KEV, PHI_EDGES_DEG, NSIDE, SCHEME, SUBPIXEL_LEVEL, FINAL,
         TEMPLATE_SETTINGS) = settings_from_yaml(args.settings_block, args.part)
        print(f"settings from {SETTINGS_PATH.name}, block {args.settings_block}, part {args.part:02d}")
        print(f"  binning: Em {EM_EDGES_KEV} keV, Phi {len(PHI_EDGES_DEG) - 1} bins, NSIDE {NSIDE} {SCHEME}")
        print(f"  sky level k = {SUBPIXEL_LEVEL}; quadrature: {FINAL}")
        print(f"  template: {TEMPLATE_SETTINGS}")

    model_path = PROJECT_ROOT / MODEL_PATH_PATTERN.format(part=args.part)
    for path in (model_path, ORI_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)

    # Binning as histpy Axes with the labels NFBinnedTemplate expects
    axes = Axes([Axis(np.asarray(EM_EDGES_KEV, dtype=float) * u.keV, label="Em"),
                 Axis(np.asarray(PHI_EDGES_DEG, dtype=float) * u.deg, label="Phi"),
                 HealpixAxis(nside=NSIDE, scheme=SCHEME, label="PsiChi")])

    template = NFBinnedTemplate(model_path, **TEMPLATE_SETTINGS)
    print(f"model {model_path.name}, version {template.model_version}, model_counts {template.model_counts:,.0f}")

    # Computing order: ordinary and near-pole pixels first, the 8 slow polar pixels last
    npix = 12 * NSIDE**2
    nest = SCHEME == "nested"
    all_pixels = np.arange(npix)
    is_polar = ring_from_pole(NSIDE, all_pixels, nest) <= template.polar_rings
    order = np.concatenate([all_pixels[~is_polar], all_pixels[is_polar]])

    # File names: the 511 keV names unchanged; with a yaml block, the block name instead
    if args.settings_block is None:
        name = f"part-{args.part:02d}_FINAL_k2"
        counts_suffix = "_511keV_DC4binning"
    else:
        name = f"part-{args.part:02d}_v3-00_{args.settings_block}_k{SUBPIXEL_LEVEL}"
        counts_suffix = ""
    if args.max_pixels is not None:
        name += f"_test{args.max_pixels}"
    wanted = settings_as_attrs(model_path)
    n_em, n_phi = len(EM_EDGES_KEV) - 1, len(PHI_EDGES_DEG) - 1

    # --combine: block files -> P file and count histograms, nothing computed
    if args.combine:
        P_all = combine_blocks(name, args.output_dir, args.n_blocks, args.max_pixels, order, wanted, template,
                               n_em, n_phi, npix)
        if args.max_pixels is not None:
            print("Test combine finished (no count histograms).")
            return
        write_count_histograms(P_all, name, counts_suffix, args.output_dir, template)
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
        with h5py.File(p_path, "x") as f:
            f.attrs.update(wanted)
            f.attrs["model_version"] = template.model_version
            f.attrs["model_counts"] = template.model_counts
            f.attrs["model_livetime"] = template.model_livetime
            f.attrs["description"] = ("P_i: NF density integrated per CDS bin (dimensionless), spacecraft frame, "
                                      "indexed by pixel; expected counts in the model livetime = model_counts * P")
            f.create_dataset("pixels", data=order)
            f.create_dataset("P", data=np.full((n_em, n_phi, npix), np.nan))
            f.create_dataset("subpixel_level_used", data=np.full(npix, -1, dtype=np.int64))
            f.create_dataset("done", data=np.zeros(npix, dtype=bool))
        done = np.zeros(npix, dtype=bool)
        print(f"Writing {p_path}")

    # Steps: ordinary pixels in groups of --pixels-per-step, polar pixels one per step (~12 min each)
    todo = order[~done[order]]
    todo_polar = is_polar[todo]
    steps = [todo[~todo_polar][i:i + args.pixels_per_step]
             for i in range(0, (~todo_polar).sum(), args.pixels_per_step)]
    steps += [np.array([p]) for p in todo[todo_polar]]

    cost = [template.n_evaluations(axes, step, SUBPIXEL_LEVEL, **FINAL) for step in steps]
    print(f"{len(todo)} pixels to do in {len(steps)} steps, {sum(cost):,} evaluations")

    start_time = time.perf_counter()
    for i, step_pixels in enumerate(steps):
        # The integral of these pixels
        P = template.compute(axes, step_pixels, subpixel_level=SUBPIXEL_LEVEL, verbose=False, **FINAL)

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
    if args.n_blocks > 1:
        print(f"Block {args.block} of {args.n_blocks} finished. When every block is, run again with --combine.")
        return

    # --- All pixels done: expected counts in [TMIN, TMAX], as in get_binned_background ---
    with h5py.File(p_path, "r") as f:
        if not f["done"][:].all():
            raise RuntimeError("Not all pixels are done.")
        P_all = f["P"][:]

    write_count_histograms(P_all, name, counts_suffix, args.output_dir, template)
    print("Finished.")


if __name__ == "__main__":
    main()
