"""Bin DC4 event lists (simulation, NF samples, validation events) on a dataio yaml binning.

Helpers moved from notebook 08 (Sections 1.3, 2.3, 4.1, 4.2) so that every line
(511, 1173, 1809 keV, ...) is binned the same way. Used by
``scripts/bin_events_dc4_line.py``.

Two kinds of input:
- FITS event lists (simulation, validation events): binned with cosipy's
  ``BinnedData.get_binned_data`` (axes Time, Em, Phi, PsiChi), as the DC4 workflow.
- NF samples (HDF5, no event times): filled on (Em, Phi, PsiChi) local axes
  built from the same yaml; the Galactic frame by rotating the binned local
  counts with the attitude history (``galactic_conversion_matrix``).
"""

from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from histpy import Axes, Axis, HealpixAxis, Histogram
from scoords import SpacecraftFrame
from cosipy.data_io import BinnedData

# Columns of the FITS event lists used for the binning (as notebook 08)
FITS_COLUMNS = ("TimeTags", "Energies", "Phi", "Chi local", "Psi local", "Chi galactic", "Psi galactic")
FITS_COLUMNS_LOCAL = ("TimeTags", "Energies", "Phi", "Chi local", "Psi local")
# Columns of the NF sample files (scripts/sample_v3_without_event_times.py)
NF_COLUMNS = ("Energies", "Phi", "Chi local", "Psi local")
# Events read per chunk
CHUNK = 1_000_000


def energy_preselection(cfg, margin_kev=1.0):
    # Pre-selection window: the yaml Em range widened by margin_kev on each side,
    # so the histogram edges (not this cut) decide which events are kept
    edges = np.asarray(cfg.energy_bins, dtype=float)
    return float(edges[0] - margin_kev), float(edges[-1] + margin_kev)


def read_fits_window(path, e_lo, e_hi, columns=FITS_COLUMNS):
    # Events of one FITS file with e_lo <= Energies < e_hi, read in chunks; also returns the file's event count
    with fits.open(path, memmap=True) as hdul:
        ev = hdul[1].data
        n_file = len(ev)
        sel = {k: [] for k in columns}
        for a in range(0, n_file, CHUNK):
            energy = ev["Energies"][a:a + CHUNK]
            keep = (energy >= e_lo) & (energy < e_hi)
            for k in columns:
                # Copy in native byte order
                sel[k].append(np.array(ev[k][a:a + CHUNK][keep], dtype=np.float64))
    return {k: np.concatenate(v) for k, v in sel.items()}, n_file


def read_nf_window(path, e_lo, e_hi, columns=NF_COLUMNS):
    # NF samples of one part (HDF5) with e_lo <= Energies < e_hi, read in chunks; also returns the sample count
    with h5py.File(path, "r") as f:
        n_all = f["Energies"].shape[0]
        sel = {k: [] for k in columns}
        for a in range(0, n_all, CHUNK):
            energy = f["Energies"][a:a + CHUNK]
            keep = (energy >= e_lo) & (energy < e_hi)
            for k in columns:
                sel[k].append(np.asarray(f[k][a:a + CHUNK][keep], dtype=np.float64))
    return {k: np.concatenate(v) for k, v in sel.items()}, n_all


def concatenate_events(event_dicts):
    # Events of several files (one part) joined column by column
    columns = event_dicts[0].keys()
    return {k: np.concatenate([e[k] for e in event_dicts]) for k in columns}


def count_in_bin(events, cfg):
    # Events inside the yaml Em range and time window [tmin, tmax): what the binning should keep
    edges = np.asarray(cfg.energy_bins, dtype=float)
    energy = events["Energies"]
    keep = (energy >= edges[0]) & (energy < edges[-1])
    if "TimeTags" in events:
        t = events["TimeTags"]
        keep &= (t >= cfg.tmin) & (t < cfg.tmax)
    return int(np.sum(keep))


def bin_events(events, binning_yaml, frame):
    # FITS events -> (Time, Em, Phi, PsiChi) histogram with cosipy's BinnedData (workflow defaults: sparse, no overflow)
    bd = BinnedData(input_yaml=str(binning_yaml))
    # Pre-selected events instead of re-reading the file named in the yaml
    bd.cosi_dataset = events
    bd.get_binned_data(psichi_binning=frame)
    return bd.binned_data


def cds_axes_local(cfg):
    # (Em, Phi, PsiChi) local-frame axes with the yaml binning, built as BinnedData.get_binned_data does
    phi_edges = np.linspace(0, 180, int(180. / cfg.phi_pix_size) + 1)
    psichi = HealpixAxis(nside=cfg.nside, scheme=cfg.scheme, coordsys=SpacecraftFrame(), label="PsiChi")
    return Axes([Axis(np.asarray(cfg.energy_bins, dtype=float), unit=u.keV, label="Em"),
                 Axis(phi_edges, unit=u.deg, label="Phi"),
                 psichi])


def cds_axes_galactic(cfg):
    # (Em, Phi, PsiChi) Galactic axes with the yaml binning
    phi_edges = np.linspace(0, 180, int(180. / cfg.phi_pix_size) + 1)
    psichi = HealpixAxis(nside=cfg.nside, scheme=cfg.scheme, coordsys="galactic", label="PsiChi")
    return Axes([Axis(np.asarray(cfg.energy_bins, dtype=float), unit=u.keV, label="Em"),
                 Axis(phi_edges, unit=u.deg, label="Phi"),
                 psichi])


def bin_nf_local(events, axes):
    # NF samples -> (Em, Phi, PsiChi) local-frame histogram, filled as BinnedData does
    h = Histogram(axes)
    h.fill(u.Quantity(events["Energies"], u.keV),
           u.Quantity(np.rad2deg(events["Phi"]), u.deg),
           SkyCoord(lon=events["Chi local"], lat=np.pi / 2 - events["Psi local"], unit=u.rad,
                    frame=SpacecraftFrame()))
    return h


def local_to_galactic(hist_local, W, livetime, axes_galactic):
    # Local-frame counts over [tmin, tmax] -> Galactic counts: (counts / live time) @ W^T (notebook 08, Section 4.2)
    counts_local = np.asarray(hist_local.to_dense().contents)
    return Histogram(axes_galactic, contents=(counts_local / livetime) @ W.T)


def write_new(hist, path):
    # Write a histogram only if the file does not exist yet (never overwrite)
    path = Path(path)
    if path.exists():
        print("  exists, not overwritten:", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    hist.write(path)
    print("  written:", path)
