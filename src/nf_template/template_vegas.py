"""``NFVegasTemplate``: binned NF template by VEGAS (adaptive Monte Carlo) integration.

The template is the NF density integrated over every Compton-data-space bin,

    P_i = integral over bin i of p(Em, phi, psi, chi) dEm dphi dOmega,

with p in keV^-1 rad^-1 sr^-1, so P_i is dimensionless. This module holds only
the VEGAS integral (package ``vegas``, G. P. Lepage); the model, the density,
the binning and the outputs are in ``base`` (``NFTemplateBase``). Nothing here
depends on the Gauss-Legendre module ``template``.

Each bin is integrated on its own box

    x = (Em [keV], phi [rad], z = cos psi, chi [rad]),
    Em and phi: the bin's range; z: the pixel's z range; chi in [0, 2 pi],

with the density set to 0 outside the HEALPix pixel. dz dchi = dOmega [sr],
so the integral over the box is P_i with no extra Jacobian. Only points inside
the pixel are passed to the flow.

Stopping rule per bin (notebook 21): warm-up iterations adapt the VEGAS grid
and give a first estimate N_first = R * T * P; then result iterations run
until the error is below z_tol * sqrt(max(N_first, 1)) counts, or nitn_max
iterations have run.
"""

import logging
import time
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
import healpy as hp
import vegas
from astropy.time import Time
from histpy import Histogram, Axes
from cosipy.spacecraftfile import SpacecraftHistory                                      # cosipy's spacecraft_file.py
from cosipy.background_estimation.free_norm_threeml_binned_bkg import FreeNormBinnedBackground   # cosipy's free_norm_threeml_binned_bkg.py

from .base import NFTemplateBase, _check_axes, _check_int, _check_frame, _open_history, _total_livetime

logger = logging.getLogger(__name__)


class NFVegasTemplate(NFTemplateBase):
    """Binned background template of an NF model, by VEGAS integration of its density, bin by bin.

    Parameters
    ----------
    model_path, batch_size, device, seam_delta_deg
        As in ``NFTemplateBase``.

    Attributes
    ----------
    probability : np.ndarray (n_em_bins, n_phi_bins, npix)
        P_i; NaN where not computed.
    probability_error : np.ndarray (n_em_bins, n_phi_bins, npix)
        VEGAS error (1 sigma) of P_i; NaN where not computed.
    n_evaluations_used : np.ndarray of int (n_em_bins, n_phi_bins, npix)
        Density evaluations per bin (points inside the pixel); -1 where not computed.
    n_iterations_used : np.ndarray of int (n_em_bins, n_phi_bins, npix)
        Result iterations per bin (after the warm-up); -1 where not computed.
        Equal to nitn_max means the bin stopped at the limit, not at the goal.
    q_value : np.ndarray (n_em_bins, n_phi_bins, npix)
        VEGAS Q of the result iterations (NaN with one iteration or not computed).
    computed : np.ndarray of bool (npix,)
        Pixels with every bin done for the current binning and settings.
    """

    def __init__(self,
                 model_path: str | Path,
                 batch_size: int = 4096,
                 device: str = "cpu",
                 seam_delta_deg: float = 0.2) -> None:

        super().__init__(model_path, batch_size, device, seam_delta_deg)
        self.computed = None

    # -----------------------------------------------------------------------
    # 1. Binning and integrator settings (results belong to one set of both)
    # -----------------------------------------------------------------------

    def _set_binning(self,
                     axes: Axes,
                     counts_per_probability: float,
                     z_tol: float,
                     neval_warmup: int,
                     nitn_warmup: int,
                     neval_step: int,
                     nitn_max: int,
                     seed: int | None) -> None:
        """
        Store binning and integrator settings; reset the results if either changed.

        The same binning and settings as the last call keep the results; a
        different one discards them (with a warning).
        """
        em_edges_kev, phi_edges_deg, nside, scheme = _check_axes(axes)
        integrator = (float(_check_positive(counts_per_probability, "counts_per_probability")),
                      float(_check_positive(z_tol, "z_tol")),
                      _check_int(neval_warmup, "neval_warmup"),
                      _check_int(nitn_warmup, "nitn_warmup"),
                      _check_int(neval_step, "neval_step"),
                      _check_int(nitn_max, "nitn_max"),
                      None if seed is None else _check_int(seed, "seed", minimum=0))

        settings = (tuple(em_edges_kev), tuple(phi_edges_deg), nside, scheme, self.seam_delta_rad, integrator)
        if settings == self._settings:
            return

        # Something changed: stored results no longer apply
        if self.computed is not None and self.computed.any():
            logger.warning(f"Binning or settings changed: results of {int(self.computed.sum())} "
                           f"computed pixel(s) discarded.")

        self._store_binning(em_edges_kev, phi_edges_deg, nside, scheme)
        (self.counts_per_probability, self.z_tol, self.neval_warmup, self.nitn_warmup,
         self.neval_step, self.nitn_max, self.seed) = integrator

        # Start over: nothing computed for this binning yet
        shape = (self.n_em_bins, self.n_phi_bins, self.npix)
        self.probability = np.full(shape, np.nan)
        self.probability_error = np.full(shape, np.nan)
        self.n_evaluations_used = np.full(shape, -1, dtype=np.int64)
        self.n_iterations_used = np.full(shape, -1, dtype=np.int64)
        self.q_value = np.full(shape, np.nan)
        self.computed = np.zeros(self.npix, dtype=bool)
        self._settings = settings

    # -----------------------------------------------------------------------
    # 2. One bin: its box and its integrand
    # -----------------------------------------------------------------------

    def bin_limits(self, em_bin: int, phi_bin: int, pixel: int) -> list[list[float]]:
        """
        VEGAS box of one bin: [[Em lo, hi] keV, [phi lo, hi] rad, [z lo, hi], [0, 2 pi] rad].

        z = cos psi; its range is the pixel's (from the pixel boundary, 16 points per side).
        """
        z_edge = hp.boundaries(self.nside, pixel, step=16, nest=self.nest)[2]   # z along the pixel edge
        em_range = [float(self.em_edges_kev[em_bin]), float(self.em_edges_kev[em_bin + 1])]
        phi_range = [float(x) for x in np.deg2rad(self.phi_edges_deg[phi_bin:phi_bin + 2])]
        return [em_range, phi_range, [float(z_edge.min()), float(z_edge.max())], [0.0, 2 * np.pi]]

    def _bin_integrand(self, pixel: int, n_eval: list[int]):
        """
        NF density [keV^-1 rad^-1 sr^-1] at points inside the pixel, 0 outside (a VEGAS batch integrand).

        n_eval[0] is increased by the number of density evaluations (points inside the pixel).
        """
        @vegas.batchintegrand
        def integrand(x: np.ndarray) -> np.ndarray:
            em, phi, z, chi = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
            psi = np.arccos(z)                                                     # colatitude [rad]
            inside = hp.ang2pix(self.nside, psi, chi, nest=self.nest) == pixel     # point in this pixel?
            chi = self._clip_seam(chi)                                             # chi = 0 seam strip
            density = np.zeros(len(em))
            density[inside] = self._evaluate_density(em[inside], phi[inside], chi[inside], psi[inside])
            n_eval[0] += int(np.count_nonzero(inside))
            return density
        return integrand

    def _integrate_bin(self, em_bin: int, phi_bin: int, pixel: int) -> tuple[float, float, int, float, int]:
        """
        VEGAS integral of one bin with the stored settings.

        Returns
        -------
        P, P error, density evaluations, Q, result iterations
        """
        n_eval = [0]
        integrand = self._bin_integrand(pixel, n_eval)
        integrator = vegas.Integrator(self.bin_limits(em_bin, phi_bin, pixel))

        # Reproducible random numbers: one generator per (seed, pixel, Em bin, Phi bin), so each bin
        # gives the same result whatever pixels or order are run. None = vegas' default generator.
        if self.seed is not None:
            rng = np.random.default_rng([self.seed, int(pixel), int(em_bin), int(phi_bin)])
            integrator.set(ran_array_generator=rng.random)

        # Warm-up: adapts the grid; its estimate only sets the goal
        warmup = integrator(integrand, nitn=self.nitn_warmup, neval=self.neval_warmup)
        n_first = max(self.counts_per_probability * warmup.mean, 1.0)             # first N [counts], at least 1
        atol = self.z_tol * np.sqrt(n_first) / self.counts_per_probability        # goal z_tol * sqrt(N), as a probability

        # Result: stops once the error is below atol, or after nitn_max iterations
        result = integrator(integrand, nitn=self.nitn_max, neval=self.neval_step, atol=atol)
        return float(result.mean), float(result.sdev), n_eval[0], float(result.Q), len(result.itn_results)

    # -----------------------------------------------------------------------
    # 3. The integral over pixels
    # -----------------------------------------------------------------------

    def compute(self,
                axes: Axes,
                counts_per_probability: float,
                pixels: ArrayLike | None = None,
                z_tol: float = 0.3,
                neval_warmup: int = 20_000,
                nitn_warmup: int = 5,
                neval_step: int = 20_000,
                nitn_max: int = 30,
                seed: int | None = None,
                verbose: bool = False) -> np.ndarray:
        """
        Integrate the NF density over every (Em, Phi) bin of the given pixels, by VEGAS.

        Results are stored pixel by pixel (a finished pixel survives an
        interruption). The given pixels are always recomputed.

        Parameters
        ----------
        axes : histpy.Axes
            Binning with "Em", "Phi" and "PsiChi"; other axes are ignored.
        counts_per_probability : float
            R * T [counts]: turns P into expected counts N, for the stopping rule.
        pixels : array_like of int, optional
            PsiChi pixel indices; None = all pixels.
        z_tol : float, default 0.3
            Goal per bin: error < z_tol * sqrt(max(N, 1)) counts.
        neval_warmup, nitn_warmup : int, default 20_000, 5
            Points per warm-up iteration, and warm-up iterations.
        neval_step, nitn_max : int, default 20_000, 30
            Points per result iteration, and result iterations at most
            (2,000 points gave a low bias in notebook 21; keep >= 20,000).
        seed : int, optional
            Seed for reproducible results; None = vegas' default generator.
        verbose : bool, default False
            Print progress per pixel.

        Returns
        -------
        np.ndarray (n_em_bins, n_phi_bins, n_pixels)
            P_i (dimensionless) of the given pixels.
        """
        self._set_binning(axes, counts_per_probability, z_tol, neval_warmup, nitn_warmup, neval_step,
                          nitn_max, seed)
        assert self.computed is not None                                # set by _set_binning
        pixels = self._check_pixels(pixels)

        for i, pixel in enumerate(pixels):
            start_time = time.perf_counter()
            self.computed[pixel] = False
            for a in range(self.n_em_bins):
                for b in range(self.n_phi_bins):
                    (self.probability[a, b, pixel], self.probability_error[a, b, pixel],
                     self.n_evaluations_used[a, b, pixel], self.q_value[a, b, pixel],
                     self.n_iterations_used[a, b, pixel]) = self._integrate_bin(a, b, int(pixel))
            self.computed[pixel] = True

            if verbose:
                elapsed = time.perf_counter() - start_time
                n_eval = int(self.n_evaluations_used[:, :, pixel].sum())
                n_limit = int((self.n_iterations_used[:, :, pixel] >= self.nitn_max).sum())
                print(f"pixel {pixel} ({i + 1}/{len(pixels)}): {n_eval:,} evaluations, {elapsed:.0f} s, "
                      f"{n_limit} bins at the iteration limit", flush=True)

        return self.probability[:, :, pixels].copy()

    # -----------------------------------------------------------------------
    # 4. Outputs
    # -----------------------------------------------------------------------

    def get_binned_background(self,
                              axes: Axes,
                              frame: str,
                              sc_history: SpacecraftHistory | str | Path,
                              tmin: Time | float | None = None,
                              tmax: Time | float | None = None,
                              pixels: ArrayLike | None = None,
                              z_tol: float = 0.3,
                              neval_warmup: int = 20_000,
                              nitn_warmup: int = 5,
                              neval_step: int = 20_000,
                              nitn_max: int = 30,
                              seed: int | None = None,
                              scatt_nside: int = 32,
                              verbose: bool = False) -> Histogram:
        """
        Expected background counts, binned in Em x Phi x PsiChi.

        N_i = R * T * P_i, with R = ``rate`` [1/s] and T the live time [s] of
        the history; R * T is also the counts_per_probability of the stopping
        rule. Missing pixels are computed first.

        Parameters
        ----------
        axes, pixels, z_tol, neval_warmup, nitn_warmup, neval_step, nitn_max, seed, verbose
            As in ``compute``. ``pixels`` only for "local" (others are NaN).
        frame : str
            "local" (spacecraft frame) or "galactic".
        sc_history : SpacecraftHistory, str or Path
            Attitude and live time: a SpacecraftHistory, or an orientation file.
        tmin, tmax : astropy Time or float (unix time [s]), optional
            Time window; None = the whole history.
        scatt_nside : int, default 32
            Attitude grouping for the Galactic rotation.

        Returns
        -------
        histpy.Histogram (n_em_bins, n_phi_bins, npix)
            Expected counts.
        """
        _check_frame(frame, pixels)
        history = _open_history(sc_history, tmin, tmax)
        counts_per_probability = self.rate * _total_livetime(history)

        self._set_binning(axes, counts_per_probability, z_tol, neval_warmup, nitn_warmup, neval_step,
                          nitn_max, seed)
        assert self.computed is not None                                # set by _set_binning
        requested = self._check_pixels(pixels)
        missing = requested[~self.computed[requested]]
        if missing.size:
            self.compute(axes, counts_per_probability, missing, z_tol, neval_warmup, nitn_warmup, neval_step,
                         nitn_max, seed, verbose)

        return self._counts_histogram(frame, history, self.probability, scatt_nside)

    def get_free_norm_background(self,
                                 axes: Axes,
                                 frame: str,
                                 sc_history: SpacecraftHistory | str | Path,
                                 tmin: Time | float | None = None,
                                 tmax: Time | float | None = None,
                                 z_tol: float = 0.3,
                                 neval_warmup: int = 20_000,
                                 nitn_warmup: int = 5,
                                 neval_step: int = 20_000,
                                 nitn_max: int = 30,
                                 seed: int | None = None,
                                 scatt_nside: int = 32) -> FreeNormBinnedBackground:
        """
        The template as cosipy's binned background model, for the fit (all pixels needed).

        Parameters
        ----------
        All as in ``get_binned_background``.
        """
        history = _open_history(sc_history, tmin, tmax)
        counts = self.get_binned_background(axes, frame, history, pixels=None, z_tol=z_tol,
                                            neval_warmup=neval_warmup, nitn_warmup=nitn_warmup,
                                            neval_step=neval_step, nitn_max=nitn_max, seed=seed,
                                            scatt_nside=scatt_nside)
        return self._free_norm(counts, history)

    def counts_error(self) -> np.ndarray:
        """
        VEGAS error of the expected counts over the stopping-rule R * T: R * T * error of P_i.

        Returns
        -------
        np.ndarray (n_em_bins, n_phi_bins, npix)
            Error [counts]. NaN = not computed.
        """
        self._check_binning_set()
        return self.counts_per_probability * self.probability_error


def _check_positive(value: float, name: str) -> float:
    """Finite number > 0."""
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value}.")
    return value
