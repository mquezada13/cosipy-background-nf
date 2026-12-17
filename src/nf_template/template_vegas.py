"""``NFVegasTemplate``: binned NF template by VEGAS (adaptive Monte Carlo) integration.

The template is the NF density integrated over every Compton-data-space bin,

    P_i = integral over bin i of p(Em, phi, psi, chi) dEm dphi dOmega,

with p in keV^-1 rad^-1 sr^-1, so P_i is dimensionless. This module holds only
the VEGAS integral (package ``vegas``, G. P. Lepage); the model, the density,
the binning and the outputs are in ``base`` (``NFTemplateBase``). Nothing here
depends on the Gauss-Legendre module ``template``.

One VEGAS run per pixel fills all (Em, Phi) bins of that pixel at once. The box is

    x = (Em [keV], phi [rad], z = cos psi, chi [rad]),
    Em and phi: the whole binning range; z and chi: the pixel's range,

with the density set to 0 outside the HEALPix pixel. dz dchi = dOmega [sr],
so no extra Jacobian. The integrand returns one value per bin: p(x) in the
bin that x falls in, 0 in the others. Each density evaluation therefore counts
for one bin, and the VEGAS grid is adapted once per pixel (to the pixel's
total density), not once per bin. Only points inside the pixel are passed to
the flow.

Stopping rule (per pixel): warm-up iterations adapt the VEGAS grid (results
discarded). Then result iterations run on the frozen grid and are averaged
with equal weights (independent, identically distributed iterations: no bias
from variance-weighted averaging). They stop once every bin has an error below
z_tol * sqrt(max(N, 1)) counts (N = R * T * P, from the running mean), or after
nitn_max iterations.
"""
import logging
import time
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
import healpy as hp
import vegas
from scipy.special import gammaincc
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
    n_evaluations_used : np.ndarray of int (npix,)
        Density evaluations per pixel (points inside the pixel, warm-up included); -1 where not computed.
    n_iterations_used : np.ndarray of int (npix,)
        Result iterations per pixel (after the warm-up); -1 where not computed.
        Equal to nitn_max means the pixel stopped at the limit, not at the goal.
    q_value : np.ndarray (n_em_bins, n_phi_bins, npix)
        Q of each bin: probability of a chi^2 at least as large as that of
        its result iterations around their mean (NaN with one iteration or not computed).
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
        self.n_evaluations_used = np.full(self.npix, -1, dtype=np.int64)
        self.n_iterations_used = np.full(self.npix, -1, dtype=np.int64)
        self.q_value = np.full(shape, np.nan)
        self.computed = np.zeros(self.npix, dtype=bool)
        self._settings = settings

    # -----------------------------------------------------------------------
    # 2. One pixel: its box and its integrands
    # -----------------------------------------------------------------------

    def pixel_limits(self, pixel: int) -> list[list[float]]:
        """
        VEGAS box of one pixel: [[Em lo, hi] keV, [phi lo, hi] rad, [z lo, hi], [chi lo, hi] rad].

        Em and phi: the whole binning range. z = cos psi and chi: the pixel's
        range, from its boundary (16 points per side), widened by 1 % of the
        width on each side so the box surely contains the pixel (points outside
        the pixel are rejected by the integrand anyway). The chi range may start
        below 0 (pixel across chi = 0); the integrand wraps chi into [0, 2 pi).
        """
        vec = hp.boundaries(self.nside, pixel, step=16, nest=self.nest)        # (3, n) points on the pixel edge
        z_edge = vec[2]
        chi_edge = np.arctan2(vec[1], vec[0])
        chi_centre = hp.pix2ang(self.nside, pixel, nest=self.nest)[1]

        # chi of the edge relative to the pixel centre, in (-pi, pi]; the pole (chi undefined) is left out
        off_pole = np.abs(z_edge) < 1 - 1e-12
        d_chi = (chi_edge[off_pole] - chi_centre + np.pi) % (2 * np.pi) - np.pi
        margin = 0.01 * (d_chi.max() - d_chi.min())
        chi_range = [chi_centre + d_chi.min() - margin, chi_centre + d_chi.max() + margin]
        if chi_range[1] - chi_range[0] >= 2 * np.pi:
            chi_range = [0.0, 2 * np.pi]                                       # never wider than the circle

        margin = 0.01 * (z_edge.max() - z_edge.min())
        z_range = [max(z_edge.min() - margin, -1.0), min(z_edge.max() + margin, 1.0)]

        em_range = [float(self.em_edges_kev[0]), float(self.em_edges_kev[-1])]
        phi_range = [float(x) for x in np.deg2rad([self.phi_edges_deg[0], self.phi_edges_deg[-1]])]
        return [em_range, phi_range, [float(z) for z in z_range], [float(c) for c in chi_range]]

    def _density_in_pixel(self, x: np.ndarray, pixel: int, n_eval: list[int]) -> np.ndarray:
        """
        NF density [keV^-1 rad^-1 sr^-1] at the box points x, 0 outside the pixel.

        n_eval[0] is increased by the number of density evaluations (points inside the pixel).
        """
        em, phi, z, chi = x[:, 0], x[:, 1], x[:, 2], x[:, 3] % (2 * np.pi)    # chi wrapped into [0, 2 pi)
        psi = np.arccos(z)                                                     # colatitude [rad]
        inside = hp.ang2pix(self.nside, psi, chi, nest=self.nest) == pixel     # point in this pixel?
        chi = self._clip_seam(chi)                                             # chi = 0 seam strip
        density = np.zeros(len(em))
        density[inside] = self._evaluate_density(em[inside], phi[inside], chi[inside], psi[inside])
        n_eval[0] += int(np.count_nonzero(inside))
        return density

    def _pixel_integrands(self, pixel: int, n_eval: list[int]):
        """
        The two VEGAS batch integrands of one pixel.

        Returns
        -------
        total : batch integrand, (n,) -> density in the pixel (warm-up: the grid adapts to it)
        per_bin : batch integrand, (n,) -> (n, 1 + n_em_bins * n_phi_bins):
            column 0 the density (VEGAS adapts to the first column), column
            1 + a * n_phi_bins + b the density if the point is in bin (a, b), else 0.
        """
        phi_edges_rad = np.deg2rad(self.phi_edges_deg)
        n_bins = self.n_em_bins * self.n_phi_bins

        @vegas.batchintegrand
        def total(x: np.ndarray) -> np.ndarray:
            return self._density_in_pixel(x, pixel, n_eval)

        @vegas.batchintegrand
        def per_bin(x: np.ndarray) -> np.ndarray:
            density = self._density_in_pixel(x, pixel, n_eval)
            # Bin of each point (the box is the binning range, so every point is in one bin)
            a = np.clip(np.searchsorted(self.em_edges_kev, x[:, 0], side="right") - 1, 0, self.n_em_bins - 1)
            b = np.clip(np.searchsorted(phi_edges_rad, x[:, 1], side="right") - 1, 0, self.n_phi_bins - 1)
            values = np.zeros((len(x), 1 + n_bins))
            values[:, 0] = density
            values[np.arange(len(x)), 1 + a * self.n_phi_bins + b] = density
            return values

        return total, per_bin

    def _integrate_pixel(self, pixel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """
        VEGAS integral of all bins of one pixel with the stored settings.

        Returns
        -------
        P, P error, Q (each (n_em_bins, n_phi_bins)), density evaluations, result iterations
        """
        n_eval = [0]
        total, per_bin = self._pixel_integrands(pixel, n_eval)
        # Batches of at most ~self.batch_size * 5 points keep the (points x bins) array small;
        # covariances between bins are not needed
        integrator = vegas.Integrator(self.pixel_limits(pixel), min_neval_batch=5 * self.batch_size,
                                      correlate_integrals=False)

        # Reproducible random numbers: one generator per (seed, pixel), so each pixel gives the
        # same result whatever pixels or order are run. None = vegas' default generator.
        if self.seed is not None:
            rng = np.random.default_rng([self.seed, int(pixel)])
            integrator.set(ran_array_generator=rng.random)

        # Warm-up: adapts the grid to the pixel's density; results discarded
        integrator(total, nitn=self.nitn_warmup, neval=self.neval_warmup)

        # Result iterations on the frozen grid, averaged with equal weights
        shape = (self.n_em_bins, self.n_phi_bins)
        means, variances = [], []
        while True:
            itn = integrator(per_bin, nitn=1, neval=self.neval_step, adapt=False).itn_results[0][1:]
            means.append(np.array([g.mean for g in itn]))
            variances.append(np.array([g.var for g in itn]))
            k = len(means)
            mean = np.mean(means, axis=0)                                   # P of every bin
            error = np.sqrt(np.sum(variances, axis=0)) / k                  # error of the equal-weight mean

            # Goal: error < z_tol * sqrt(max(N, 1)) counts in every bin
            counts = self.counts_per_probability * mean
            goal = self.z_tol * np.sqrt(np.maximum(counts, 1.0))
            if np.all(self.counts_per_probability * error <= goal) or k >= self.nitn_max:
                break

        # Q per bin: are the iterations consistent with their errors?
        q = np.full(mean.shape, np.nan)
        if k > 1:
            var_k = np.array(variances)
            with np.errstate(divide="ignore", invalid="ignore"):
                chi2 = np.sum(np.where(var_k > 0, (np.array(means) - mean) ** 2 / var_k, 0.0), axis=0)
            q = gammaincc((k - 1) / 2, chi2 / 2)

        return mean.reshape(shape), error.reshape(shape), q.reshape(shape), n_eval[0], k

    # -----------------------------------------------------------------------
    # 3. The integral over pixels
    # -----------------------------------------------------------------------

    def compute(self,
                axes: Axes,
                counts_per_probability: float,
                pixels: ArrayLike | None = None,
                z_tol: float = 0.3,
                neval_warmup: int = 100_000,
                nitn_warmup: int = 5,
                neval_step: int = 100_000,
                nitn_max: int = 100,
                seed: int | None = None,
                verbose: bool = False) -> np.ndarray:
        """
        Integrate the NF density over every (Em, Phi) bin of the given pixels, by VEGAS (one run per pixel).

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
        neval_warmup, nitn_warmup : int, default 100_000, 5
            Points per warm-up iteration (whole pixel), and warm-up iterations.
        neval_step, nitn_max : int, default 100_000, 100
            Points per result iteration (whole pixel), and result iterations at most.
            Defaults are starting values, not validated.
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
            (self.probability[:, :, pixel], self.probability_error[:, :, pixel], self.q_value[:, :, pixel],
             self.n_evaluations_used[pixel], self.n_iterations_used[pixel]) = self._integrate_pixel(int(pixel))
            self.computed[pixel] = True

            if verbose:
                elapsed = time.perf_counter() - start_time
                at_limit = "at the iteration limit" if self.n_iterations_used[pixel] >= self.nitn_max else "goal reached"
                print(f"pixel {pixel} ({i + 1}/{len(pixels)}): {int(self.n_evaluations_used[pixel]):,} evaluations, "
                      f"{int(self.n_iterations_used[pixel])} result iterations, {elapsed:.0f} s, {at_limit}", flush=True)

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
                              neval_warmup: int = 100_000,
                              nitn_warmup: int = 5,
                              neval_step: int = 100_000,
                              nitn_max: int = 100,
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
                                 neval_warmup: int = 100_000,
                                 nitn_warmup: int = 5,
                                 neval_step: int = 100_000,
                                 nitn_max: int = 100,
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
