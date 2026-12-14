"""Bin the DC4 event lists of one line: simulated components, NF v3 samples, validation events, total simulation.

The binning (Em edges, Phi, NSIDE, scheme, time window) comes from a dataio yaml
(e.g. config/dataio_DC4_1173keV.yaml). Same method as notebook 08 at 511 keV,
with the helpers in src/event_binning.py. Run from the project root, one dataset
per call:

    .venv/bin/python -u scripts/bin_events_dc4_line.py --dataio config/dataio_DC4_1173keV.yaml --line 1173keV --dataset simulated
    .venv/bin/python -u scripts/bin_events_dc4_line.py --dataio config/dataio_DC4_1173keV.yaml --line 1173keV --dataset samples
    .venv/bin/python -u scripts/bin_events_dc4_line.py --dataio config/dataio_DC4_1173keV.yaml --line 1173keV --dataset validation
    .venv/bin/python -u scripts/bin_events_dc4_line.py --dataio config/dataio_DC4_1173keV.yaml --line 1173keV --dataset total

    .venv/bin/python -u scripts/bin_events_dc4_line.py --dataio config/dataio_DC4_1173keV.yaml --line 1173keV --dataset observed

--parts selects parts (default 1 2 3 4 5; ignored for --dataset total and observed);
--weeks selects weeks of the mock dataset (default 1 ... 14; --dataset observed only).

Datasets, frames and outputs (<line> = --line, <comp> = component name, X = part)
--------------------------------------------------------------------------------
simulated   data/background_components/bckgn_components_gz/*.fits.gz, grouped per part as the NF models
            -> data/background_components/<line>/part-0X_<comp>_simulated_<line>_DC4binning_{local,galactic}.hdf5
            BinnedData, axes (Time, Em, Phi, PsiChi); Galactic from the per-event Galactic coordinates.
samples     data/NF_background/samples/part-0X_full.hdf5 (NF v3 samples, no event times)
            -> data/NF_background/samples/<line>/part-0X_<comp>_v3-00_samples_<line>_DC4binning_{local,galactic}.hdf5
            axes (Em, Phi, PsiChi); Galactic = local counts rotated with the attitude history over
            [tmin, tmax] (notebook 08, Section 4.2): total unchanged.
validation  data/NF_background/validation_test/Component-0X_DC4_BG_3months_validation_events.fits.gz
            -> data/background_components/<line>/part-0X_<comp>_validation_<line>_DC4binning_local.hdf5
            local frame only (as notebook 08, Section 5).
total       data/background_total/Total_DC4_BG_3months_unbinned_data_filtered_with_SAAcut_withSAAbck.fits
            -> data/background_components/<line>/total_simulated_<line>_DC4binning_{local,galactic}.hdf5
observed    DC4 mock dataset (sources + background), 14 weekly files, read in place from
            /Users/maura/Documents/COSI/data-challenge-4/workflow/data/inputs/dc4_mock_dataset_week_N_*.fits.gz
            -> data/outputs/<line>/dc4_mock_dataset_week_NN_<line>_DC4binning_{local,galactic}.hdf5
            one file per week (as the DC4 workflow); sum the weeks in the notebook.

Existing outputs are never overwritten: a part whose outputs all exist is skipped
before any file is read.

Counts printed per input: events in the file, in the pre-selection window
(Em range +- 1 keV), in the Em range and [tmin, tmax) (= what the histogram must
hold for FITS inputs), and the binned total.

Memory: the .fits.gz files are decompressed in memory (CosmicPhotons ~11 GB,
notebook 08); only the events in the pre-selection window are kept.
"""

import argparse
import sys
import time
from pathlib import Path

import astropy.units as u
from astropy.time import Time
from cosipy.data_io import BinnedData
from cosipy.spacecraftfile import SpacecraftHistory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))            # so that "src" is found
from src.event_binning import (FITS_COLUMNS, FITS_COLUMNS_LOCAL, bin_events, bin_nf_local,  # noqa: E402
                               cds_axes_galactic, cds_axes_local, concatenate_events, count_in_bin,
                               energy_preselection, local_to_galactic, read_fits_window, read_nf_window,
                               write_new)
from src.nf_template import galactic_conversion_matrix  # noqa: E402

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

ORI_PATH = PROJECT_ROOT / "data/DC4_orientation.ori"

# Simulated components (unbinned, compressed) grouped as the NF models (notebook 08, SIM_GROUPS; user confirmed)
GZ_DIR = PROJECT_ROOT / "data/background_components/bckgn_components_gz"
DET = "_WithDetCstunbinned_data_filtered_with_SAAcut.fits.gz"
M3 = "_3months_unbinned_data_filtered_with_SAAcut.fits.gz"
SIM_GROUPS = {
    1: ["CosmicPhotons" + M3],
    2: ["AlbedoPhotons" + DET],
    3: ["PrimaryPositrons" + DET, "SecondaryPositrons" + M3],
    4: ["AlbedoNeutrons" + DET, "PrimaryAlphas" + DET, "PrimaryElectrons" + DET,
        "PrimaryProtons" + DET, "SecondaryElectrons" + M3, "SecondaryProtons" + DET],
    5: ["SAA_3months_unbinned_data_filtered_with_SAAcut_statreduced_akaHEPD01result.fits.gz"],
}

# Component names in output file names (names agreed 2026-12-09; file-name form proposed, not agreed yet)
COMPONENT_SLUGS = {1: "egb-photons", 2: "albedo-photons", 3: "albedo-primary-positrons",
                   4: "primary-protons-alphas", 5: "saa-photons"}

NF_SAMPLE_DIR = PROJECT_ROOT / "data/NF_background/samples"
VALIDATION_DIR = PROJECT_ROOT / "data/NF_background/validation_test"
TOTAL_FITS = PROJECT_ROOT / "data/background_total/Total_DC4_BG_3months_unbinned_data_filtered_with_SAAcut_withSAAbck.fits"

# DC4 mock dataset (sources + total background), 14 weekly files, read in place from the DC4 workflow repository
OBSERVED_DIR = Path("/Users/maura/Documents/COSI/data-challenge-4/workflow/data/inputs")
OBSERVED_PATTERN = "dc4_mock_dataset_week_{week}_unbinned_data_filtered_with_SAAcut.fits.gz"

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

# Simulation, validation and total: one folder per line, e.g. data/background_components/1173keV/
OUT_DIR = PROJECT_ROOT / "data/background_components"
# Observed (mock dataset): one folder per line, e.g. data/outputs/1173keV/
OBSERVED_OUT_DIR = PROJECT_ROOT / "data/outputs"


def out_path(dataset, line, frame, part=None, week=None):
    # Output file of one dataset, part (or week) and frame
    if dataset == "total":
        return OUT_DIR / line / f"total_simulated_{line}_DC4binning_{frame}.hdf5"
    if dataset == "observed":
        return OBSERVED_OUT_DIR / line / f"dc4_mock_dataset_week_{week:02d}_{line}_DC4binning_{frame}.hdf5"
    stem = f"part-{part:02d}_{COMPONENT_SLUGS[part]}"
    if dataset == "simulated":
        return OUT_DIR / line / f"{stem}_simulated_{line}_DC4binning_{frame}.hdf5"
    if dataset == "validation":
        return OUT_DIR / line / f"{stem}_validation_{line}_DC4binning_{frame}.hdf5"
    return NF_SAMPLE_DIR / line / f"{stem}_v3-00_samples_{line}_DC4binning_{frame}.hdf5"


def all_exist(paths):
    # True if every output already exists (nothing to do)
    return all(p.exists() for p in paths)


# ---------------------------------------------------------------------------
# One function per dataset
# ---------------------------------------------------------------------------

def bin_fits_inputs(label, paths, columns, frames, binning_yaml, cfg, outputs):
    # Read one or more FITS files in the pre-selection window, bin them in each frame and write
    e_lo, e_hi = energy_preselection(cfg)
    per_file = []
    for path in paths:
        t0 = time.time()
        events, n_file = read_fits_window(path, e_lo, e_hi, columns)
        print(f"  {path.name}: {n_file:,} events, {len(events['Energies']):,} in {e_lo:g}-{e_hi:g} keV "
              f"({time.time() - t0:.0f} s)")
        per_file.append(events)
    events = concatenate_events(per_file)
    n_expected = count_in_bin(events, cfg)
    print(f"  {label}: {n_expected:,} events in the Em range and [tmin, tmax)")
    for frame in frames:
        hist = bin_events(events, binning_yaml, frame)
        print(f"  {frame:9s} binned total {float(hist.contents.sum()):,.0f}")
        write_new(hist, outputs[frame])


def run_simulated(parts, line, binning_yaml, cfg):
    frames = ("local", "galactic")
    for part in parts:
        outputs = {frame: out_path("simulated", line, frame, part) for frame in frames}
        print(f"part {part:02d} ({COMPONENT_SLUGS[part]}), simulated")
        if all_exist(outputs.values()):
            print("  all outputs exist, skipped")
            continue
        paths = [GZ_DIR / name for name in SIM_GROUPS[part]]
        bin_fits_inputs(f"part {part:02d}", paths, FITS_COLUMNS, frames, binning_yaml, cfg, outputs)


def run_validation(parts, line, binning_yaml, cfg):
    frames = ("local",)
    for part in parts:
        outputs = {frame: out_path("validation", line, frame, part) for frame in frames}
        print(f"part {part:02d} ({COMPONENT_SLUGS[part]}), validation events")
        if all_exist(outputs.values()):
            print("  all outputs exist, skipped")
            continue
        paths = [VALIDATION_DIR / f"Component-{part:02d}_DC4_BG_3months_validation_events.fits.gz"]
        bin_fits_inputs(f"part {part:02d}", paths, FITS_COLUMNS_LOCAL, frames, binning_yaml, cfg, outputs)


def run_total(line, binning_yaml, cfg):
    frames = ("local", "galactic")
    outputs = {frame: out_path("total", line, frame) for frame in frames}
    print("total simulated background")
    if all_exist(outputs.values()):
        print("  all outputs exist, skipped")
        return
    bin_fits_inputs("total", [TOTAL_FITS], FITS_COLUMNS, frames, binning_yaml, cfg, outputs)


def run_observed(weeks, line, binning_yaml, cfg):
    # One file per week and frame, as the DC4 workflow (dc4_week_N_511_binned.hdf5, Galactic only)
    frames = ("local", "galactic")
    for week in weeks:
        outputs = {frame: out_path("observed", line, frame, week=week) for frame in frames}
        print(f"week {week:02d}, DC4 mock dataset")
        if all_exist(outputs.values()):
            print("  all outputs exist, skipped")
            continue
        paths = [OBSERVED_DIR / OBSERVED_PATTERN.format(week=week)]
        bin_fits_inputs(f"week {week:02d}", paths, FITS_COLUMNS, frames, binning_yaml, cfg, outputs)


def run_samples(parts, line, cfg):
    e_lo, e_hi = energy_preselection(cfg)
    axes_local = cds_axes_local(cfg)
    axes_galactic = cds_axes_galactic(cfg)

    # Attitude and live time in [tmin, tmax], and the local -> Galactic matrix (computed once)
    history = SpacecraftHistory.open(ORI_PATH).select_interval(Time(cfg.tmin, format="unix"),
                                                               Time(cfg.tmax, format="unix"))
    livetime = float(history.livetime.to_value(u.s).sum())
    W = galactic_conversion_matrix(history, cfg.nside, nest=(str(cfg.scheme).upper() == "NESTED"))
    print(f"live time in [tmin, tmax]: {livetime:,.1f} s")

    for part in parts:
        outputs = {frame: out_path("samples", line, frame, part) for frame in ("local", "galactic")}
        print(f"part {part:02d} ({COMPONENT_SLUGS[part]}), NF v3 samples")
        if all_exist(outputs.values()):
            print("  all outputs exist, skipped")
            continue
        t0 = time.time()
        events, n_all = read_nf_window(NF_SAMPLE_DIR / f"part-{part:02d}_full.hdf5", e_lo, e_hi)
        print(f"  {n_all:,} samples, {len(events['Energies']):,} in {e_lo:g}-{e_hi:g} keV, "
              f"{count_in_bin(events, cfg):,} in the Em range ({time.time() - t0:.0f} s)")
        hist_local = bin_nf_local(events, axes_local)
        print(f"  local     binned total {float(hist_local.contents.sum()):,.0f}")
        write_new(hist_local, outputs["local"])
        hist_galactic = local_to_galactic(hist_local, W, livetime, axes_galactic)
        print(f"  galactic  binned total {float(hist_galactic.contents.sum()):,.1f}")
        write_new(hist_galactic, outputs["galactic"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataio", type=Path, required=True, help="dataio yaml with the binning (e.g. config/dataio_DC4_1173keV.yaml).")
    parser.add_argument("--line", required=True, help="Line label used in the output names (e.g. 1173keV).")
    parser.add_argument("--dataset", required=True, choices=["simulated", "samples", "validation", "total", "observed"])
    parser.add_argument("--parts", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    parser.add_argument("--weeks", type=int, nargs="+", default=list(range(1, 15)), choices=list(range(1, 15)),
                        help="Weeks of the DC4 mock dataset (--dataset observed only).")
    args = parser.parse_args()

    binning_yaml = args.dataio.resolve()
    cfg = BinnedData(input_yaml=str(binning_yaml))
    print(f"binning: {binning_yaml.name} | Em {cfg.energy_bins} keV | Phi {cfg.phi_pix_size} deg | "
          f"NSIDE {cfg.nside} {cfg.scheme} | [tmin, tmax] = [{cfg.tmin}, {cfg.tmax}]")

    t0 = time.time()
    if args.dataset == "simulated":
        run_simulated(args.parts, args.line, binning_yaml, cfg)
    elif args.dataset == "validation":
        run_validation(args.parts, args.line, binning_yaml, cfg)
    elif args.dataset == "samples":
        run_samples(args.parts, args.line, cfg)
    elif args.dataset == "observed":
        run_observed(args.weeks, args.line, binning_yaml, cfg)
    else:
        run_total(args.line, binning_yaml, cfg)
    print(f"Finished. ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
