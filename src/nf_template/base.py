"""``NFTemplateBase``: what every binned NF template needs, whatever the integration method.

A binned template is the NF density integrated over every Compton-data-space bin,

    P_i = integral over bin i of p(Em, phi, psi, chi) dEm dphi dOmega,

with p in keV^-1 rad^-1 sr^-1, so P_i is dimensionless. This module holds the
parts that do not depend on how the integral is done: loading the NF model
(density and rate), evaluating the density, the chi = 0 seam strip, the
binning, the expected counts N_i = R * T * P_i in the spacecraft or Galactic
frame, and the input checks. The integrals live in their own modules
(``template``: Gauss-Legendre; ``template_vegas``: VEGAS).
"""

import logging
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import ArrayLike
import torch
import healpy as hp
import astropy.units as u
from astropy.time import Time
from histpy import Histogram, Axes, Axis, HealpixAxis
from scoords import SpacecraftFrame
from cosipy.spacecraftfile import SpacecraftHistory                                      # cosipy's spacecraft_file.py
from cosipy.response.ml.NFModelIO import load_nf_model                                   # Pascal's NFModelIO.py
from cosipy.background_estimation.ml.NFBackground import BackgroundDensityApproximation  # cosipy's NFBackground.py (version 3: Pascal's branch)
from cosipy.background_estimation.ml.NFBackgroundModels import ConstantBackgroundRate    # Pascal's NFBackgroundModels.py (version 3)
from cosipy.background_estimation.free_norm_threeml_binned_bkg import FreeNormBinnedBackground   # cosipy's free_norm_threeml_binned_bkg.py

from .galactic import galactic_conversion_matrix

logger = logging.getLogger(__name__)


class NFTemplateBase:
    """Model, density, binning and outputs of a binned NF template; no integral.

    Subclasses add the integral: they fill ``probability`` (P_i) for the
    requested pixels and call ``_counts_histogram`` / ``_free_norm`` for the
    outputs.

    Parameters
    ----------
    model_path : str or Path
        NF model file (.fits), major version 3.
    batch_size : int, default 4096
        Points per flow call (speed and memory only; keep >= 2048).
    device : str, default "cpu"
        Torch device.
    seam_delta_deg : float, default 0.2
        chi = 0 seam: the flow's density is wrong in a thin strip there; points
        are moved to chi in [delta, 360 - delta] deg (validated in notebook 09).

    Attributes
    ----------
    probability : np.ndarray (n_em_bins, n_phi_bins, npix)
        P_i; NaN where not computed. None before a binning is set.
    model_version : str
        Version of the model file.
    model_counts, model_livetime : float
        Event count and livetime [s] from the model file.
    rate : float
        Model rate R = model_counts / model_livetime [1/s].
    """

    def __init__(self,
                 model_path: str | Path,
                 batch_size: int = 4096,
                 device: str = "cpu",
                 seam_delta_deg: float = 0.2) -> None:

        self.model_path = model_path
        self.batch_size = _check_int(batch_size, "batch_size")
        self.device = device

        # chi = 0 seam: half-width [rad] of the strip where the density is not evaluated
        self.seam_delta_rad = np.deg2rad(_check_seam_delta(seam_delta_deg))

        self._load_model(model_path)

        # No binning yet: set by the subclass on its first compute / get_binned_background call
        self._settings = None
        self.probability = None

    def _load_model(self, model_path: str | Path) -> None:
        """
        Read the model file: the density (shape) and the rate (normalization).

        Sets ``model_version``, ``model_counts``, ``model_livetime``, ``rate``
        and the density. The tests replace this method with an analytic density.
        """
        # A dict with "version", "density_input" (weights and settings of the flow)
        # and "rate_input" (counts and livetime)
        model_file = load_nf_model(model_path)                          # Pascal's NFModelIO.py
        self.model_version = model_file["version"]
        _check_model_version(self.model_version)
        major_version = int(str(self.model_version).split(".")[0])

        # Normalization: constant rate R = counts / livetime
        rate_input = model_file["rate_input"]
        self.model_counts = float(rate_input["counts"])
        self.model_livetime = float(rate_input["livetime"])
        self.rate = ConstantBackgroundRate(rate_input).rate             # Pascal's NFBackgroundModels.py (version 3)

        # Density: picks the flow class from the version and checks the input dimensions.
        # Arguments: (major_version, density_input, device, batch_size, compile_mode); None = no torch.compile
        self._density = BackgroundDensityApproximation(major_version, model_file["density_input"],   # version 3: Pascal's branch
                                                       self.device, self.batch_size, None)
        self._density_model = self._density._model     # the flow itself (used directly in notebooks 08b, 09)

    # -----------------------------------------------------------------------
    # The NF density
    # -----------------------------------------------------------------------

    def _evaluate_density(
            self,
            em: np.ndarray,
            phi: np.ndarray,
            chi: np.ndarray,
            psi: np.ndarray
            ) -> np.ndarray:
        """
        NF density at paired points.

        Parameters
        ----------
        em, phi, chi, psi : np.ndarray (n,)
            Em [keV], Phi, chi, psi [rad], spacecraft frame.

        Returns
        -------
        np.ndarray (n,)
            Density [keV^-1 rad^-1 sr^-1], float64.
        """
        source = torch.from_numpy(np.stack([em, phi, chi, psi], axis=1))   # (n, 4), the column order the model expects
        context = torch.zeros((len(em), 1), dtype=torch.float32)
            # time: ignored by version 3 models
        return self._density.evaluate_density(context, source).numpy().astype(np.float64)   # cosipy's NFBase.py

    def _clip_seam(self, chi: np.ndarray) -> np.ndarray:
        """chi moved out of the seam strip: clipped to [seam_delta_rad, 2 pi - seam_delta_rad]."""
        return np.clip(chi, self.seam_delta_rad, 2 * np.pi - self.seam_delta_rad)

    # -----------------------------------------------------------------------
    # Binning
    # -----------------------------------------------------------------------

    def _store_binning(self, em_edges_kev: np.ndarray, phi_edges_deg: np.ndarray, nside: int, scheme: str) -> None:
        """Store a (checked) binning: edges, NSIDE, scheme and the derived sizes."""
        self.em_edges_kev, self.phi_edges_deg = em_edges_kev, phi_edges_deg
        self.nside, self.scheme, self.nest = nside, scheme, scheme == "nested"
        self.npix = hp.nside2npix(nside)
        self.n_em_bins, self.n_phi_bins = len(em_edges_kev) - 1, len(phi_edges_deg) - 1

    def _axes(
            self,
            coordsys: SpacecraftFrame | str
            ) -> Axes:
        """
        Em, Phi, PsiChi axes of the template, PsiChi in the given frame.
        """
        return Axes([Axis(self.em_edges_kev, unit=u.keV, label="Em"),
                     Axis(self.phi_edges_deg, unit=u.deg, label="Phi"),
                     HealpixAxis(nside=self.nside, scheme=self.scheme,
                                 coordsys=coordsys, label="PsiChi")])

    # -----------------------------------------------------------------------
    # Outputs
    # -----------------------------------------------------------------------

    def _counts_histogram(self,
                          frame: str,
                          history: SpacecraftHistory,
                          probability: np.ndarray,
                          scatt_nside: int = 32) -> Histogram:
        """
        Expected counts from P_i: N_i = R * T * P_i (local), or rotated to the Galactic frame.

        Parameters
        ----------
        frame : str
            "local" (spacecraft frame) or "galactic".
        history : SpacecraftHistory
            Attitude and live time, already cut to the time window.
        probability : np.ndarray (n_em_bins, n_phi_bins, npix)
            P_i to convert (NaN where not computed; local frame only).
        scatt_nside : int, default 32
            Attitude grouping for the Galactic rotation.
        """
        # Local frame: counts = R * T * P
        if frame == "local":
            livetime = _total_livetime(history)
            return Histogram(self._axes(SpacecraftFrame()), contents=self.rate * livetime * probability)

        # Galactic frame: rotate with W (live time each Galactic pixel spends in each local pixel)
        W = galactic_conversion_matrix(history, self.nside, self.nest, scatt_nside, sparse=True)   # (Galactic, local) [s]
        P = probability.reshape(-1, self.npix)                          # (Em x Phi bins, local pixels)
        counts = self.rate * (W @ P.T).T                                # (Em x Phi bins, Galactic pixels)
        return Histogram(self._axes("galactic"), contents=counts.reshape(probability.shape))

    @staticmethod
    def _free_norm(counts: Histogram, history: SpacecraftHistory) -> FreeNormBinnedBackground:
        """
        Expected counts as cosipy's binned background model, for the fit.

        cosipy's ``FreeNormBinnedBackground`` normalizes the template to sum 1
        and predicts norm [Hz] * live time [s] * template. The norm starts at
        the model rate inside this binning (sum of N_i / T), so the starting
        prediction equals the counts.
        """
        contents = cast(np.ndarray, counts.contents)                     # dense, no units (cast: type checker only)
        if np.isnan(contents).any():
            raise RuntimeError("The template has NaN bins; cosipy's normalization would fail.")

        background = FreeNormBinnedBackground(counts, history)          # cosipy's free_norm_threeml_binned_bkg.py
        livetime = history.cumulative_livetime().to_value(u.s)          # the live time cosipy uses
        background.set_norm(u.Quantity(np.sum(contents) / livetime, u.Hz))
        return background

    def expected_counts(self) -> np.ndarray:
        """
        Expected counts over the model livetime: model_counts * P_i.

        Returns
        -------
        np.ndarray (n_em_bins, n_phi_bins, npix)
            Counts. NaN = not computed.
        """
        self._check_binning_set()
        assert self.probability is not None                             # guaranteed by _check_binning_set
        return self.model_counts * self.probability

    def to_histogram(self) -> Histogram:
        """
        Template P_i as a histpy Histogram, spacecraft frame (all pixels needed).

        Returns
        -------
        histpy.Histogram (n_em_bins, n_phi_bins, npix)
            P_i (dimensionless). Axes "Em" [keV], "Phi" [deg], "PsiChi".
        """
        self._check_binning_set()
        self._check_all_computed()
        return Histogram(self._axes(SpacecraftFrame()), contents=self.probability)

    # -----------------------------------------------------------------------
    # Checks that need the current binning
    # -----------------------------------------------------------------------

    def _check_pixels(self, pixels: ArrayLike | None) -> np.ndarray:
        """Pixel indices as a 1D array of unique, valid ints (None = all)."""
        if pixels is None:
            return np.arange(self.npix)
        pixels = np.atleast_1d(np.asarray(pixels, dtype=np.int64))
        if pixels.ndim != 1:
            raise ValueError("pixels must be a 1D list of pixel indices.")
        if np.any(pixels < 0) or np.any(pixels >= self.npix):
            raise ValueError(f"pixel indices must be in [0, {self.npix - 1}].")
        if len(np.unique(pixels)) != len(pixels):
            raise ValueError("pixel indices must be unique.")
        return pixels

    def _check_binning_set(self) -> None:
        """A binning must have been set by compute / get_binned_background."""
        if self._settings is None:
            raise RuntimeError("No binning yet: call compute or get_binned_background first.")

    def _check_all_computed(self) -> None:
        """Every pixel must be computed (no NaN left)."""
        assert self.probability is not None                             # called after _check_binning_set
        missing = np.isnan(np.asarray(self.probability)).any(axis=(0, 1))
        if missing.any():
            raise RuntimeError(f"{missing.sum()} of {self.npix} pixels are not computed yet.")


# ---------------------------------------------------------------------------
# Input checks and small helpers (no template state needed)
# ---------------------------------------------------------------------------

def _check_axes(axes: Axes) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Em edges [keV], Phi edges [deg], PsiChi NSIDE and scheme from histpy Axes."""
    labels = list(axes.labels)
    for label in ("Em", "Phi", "PsiChi"):
        if label not in labels:
            raise ValueError(f"axes must contain 'Em', 'Phi' and 'PsiChi', got {labels}.")

    # cast only informs the type checker: axes[label] is one axis, and its edges carry units
    em_edges_q = cast(u.Quantity, cast(Axis, axes["Em"]).edges)
    phi_edges_q = cast(u.Quantity, cast(Axis, axes["Phi"]).edges)
    em_edges = _check_edges(em_edges_q.to_value(u.keV), "Em edges")
    phi_edges = _check_edges(phi_edges_q.to_value(u.deg), "Phi edges")
    if phi_edges[0] < 0 or phi_edges[-1] > 180:
        raise ValueError("Phi edges must lie within [0, 180] deg.")

    psichi = cast(HealpixAxis, axes["PsiChi"])
    return em_edges, phi_edges, _check_nside(psichi.nside), _check_scheme(psichi.scheme)


def _check_edges(edges: ArrayLike, name: str) -> np.ndarray:
    """Bin edges: 1D, strictly increasing, at least one bin."""
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be a 1D, strictly increasing array with at least 2 edges.")
    return edges


def _check_nside(nside: int) -> int:
    """NSIDE must be a power of 2 (sub-pixels are NESTED children)."""
    if not hp.isnsideok(nside, nest=True):
        raise ValueError(f"PsiChi nside must be a power of 2, got {nside}.")
    return int(nside)


def _check_scheme(scheme: str) -> str:
    """Pixel ordering: "nested" or "ring" (case-insensitive)."""
    scheme = str(scheme).lower()
    if scheme not in ("nested", "ring"):
        raise ValueError(f"PsiChi scheme must be 'nested' or 'ring', got {scheme!r}.")
    return scheme


def _check_int(value: int, name: str, minimum: int = 1) -> int:
    """Integer >= minimum."""
    if int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value}.")
    return int(value)


def _check_seam_delta(value: float) -> float:
    """chi = 0 strip half-width [deg], in [0, 1); 0 = off."""
    value = float(value)
    if not 0 <= value < 1:
        raise ValueError(f"seam_delta_deg must be in [0, 1) deg, got {value}.")
    return value


def _check_angle(value: float, name: str) -> float:
    """Angle from a pole [deg], in [0, 90); 0 = off."""
    value = float(value)
    if not 0 <= value < 90:
        raise ValueError(f"{name} must be in [0, 90) deg, got {value}.")
    return value


def _check_model_version(version: str) -> None:
    """Only major version 3 (time-independent) models are supported."""
    if int(str(version).split(".")[0]) != 3:
        raise NotImplementedError(
            f"Only major version 3 (time-independent) models are supported, got version {version}.")


def _check_frame(frame: str, pixels: ArrayLike | None) -> None:
    """Frame "local" or "galactic"; a pixel subset only in "local"."""
    if frame not in ("local", "galactic"):
        raise ValueError(f"frame must be 'local' or 'galactic', got {frame!r}.")
    if frame == "galactic" and pixels is not None:
        raise ValueError("The Galactic frame mixes all spacecraft-frame pixels; use pixels=None.")


def _open_history(sc_history: SpacecraftHistory | str | Path,
                  tmin: Time | float | None, tmax: Time | float | None) -> SpacecraftHistory:
    """
    SpacecraftHistory from an orientation file or an existing history, cut to [tmin, tmax] if given.
    """
    history = sc_history if isinstance(sc_history, SpacecraftHistory) else SpacecraftHistory.open(sc_history)   # cosipy's spacecraft_file.py
    if tmin is None and tmax is None:
        return history
    if tmin is None or tmax is None:
        raise ValueError("Give both tmin and tmax, or neither.")
    tmin = tmin if isinstance(tmin, Time) else Time(tmin, format="unix")
    tmax = tmax if isinstance(tmax, Time) else Time(tmax, format="unix")
    return history.select_interval(tmin, tmax)


def _total_livetime(history: SpacecraftHistory) -> float:
    """
    Total live time of the history [s].
    """
    return float(np.sum(cast(np.ndarray, history.livetime.to_value(u.s))))
