"""Time-averaged NF background: a time-dependent model used as a time-independent one.

A time-dependent NF background model (major version 1 or 2, e.g. Pascal's
``nfbackground_v2-00.pt``) has a density p(x | t) and a rate R(t). Over the
intervals k of an orientation file, its count-weighted time average is

    p_bar(x) = sum_k w_k p(x | t_k),   w_k = n_k / sum(n),   n_k = R(t_k) * livetime_k,

with t_k the interval midpoint (midpoint rule, as cosipy's
``nf_unbinned_background.py:_integrate_rate``). p_bar is time independent, so
``NFBinnedTemplate`` can integrate it unchanged:

    N_i = sum_k n_k * integral over bin i of p(x | t_k) = sum(n) * integral over bin i of p_bar(x).

p_bar is estimated with one random time per point, drawn from a pool of times
distributed like w. The estimate is unbiased and costs one NF evaluation per
point, as for a version 3 model. A single point carries the spread of p over
time (a few percent at 511 keV); it averages out over the many quadrature
nodes of a bin. No energy selection is needed in the weights: R(t) is the
full-band rate because p(x | t) is normalized over the whole data space; the
bin is chosen by the template.

Validated in notebooks/02_511_template/17_nf_v2_bckg_511_model.ipynb
(version 2, DC4 orientation; Sections 4.2 and 4.3). Tested with version 2 only.

Example (from the repository root)
----------------------------------
    from src.nf_template.time_averaged import TimeAveragedNFDensity, TimeAveragedTemplate

    v2_avg = TimeAveragedNFDensity.from_files("model/nfbackground_v2-00.pt",
                                              "data/DC4_orientation.ori")
    template = TimeAveragedTemplate(v2_avg)          # same settings as NFBinnedTemplate
"""

from pathlib import Path

import numpy as np
import torch
import astropy.units as u
from cosipy.spacecraftfile import SpacecraftHistory                                       # cosipy's spacecraft_file.py
from cosipy.response.ml.NFModelIO import load_nf_model                                    # Pascal's NFModelIO.py
from cosipy.background_estimation.ml.NFBackground import (BackgroundDensityApproximation,  # cosipy's NFBackground.py
                                                          BackgroundRateApproximation)

from .template import NFBinnedTemplate

# Major versions whose density and rate take the time as context (NFBackground.py:14-17, 35-38)
TIME_DEPENDENT_VERSIONS = (1, 2)


class TimeAveragedNFDensity:
    """Density of a time-dependent NF model, averaged over the intervals of an orientation file.

        p_bar(x) = sum_k w_k p(x | t_k),   w_k = n_k / sum(n),   n_k = R(t_k) * livetime_k

    ``evaluate`` gives each point one random time from ``times`` (a pool
    distributed like w). Normalization as a version 3 model: ``counts``,
    ``livetime``, ``rate`` = counts / livetime.

    Parameters
    ----------
    density : BackgroundDensityApproximation
        Built time-dependent density; its context is the unix time [s].
    times : array_like of float
        Pool of times [unix s], distributed like the count weights w.
    counts : float
        Expected counts sum(n) over the orientation file.
    livetime : float
        Total live time [s] over the orientation file.
    seed : int, default 0
        Seed of the per-point time draws (same seed and call order = same result).
    model_version : str, optional
        Version of the model file (informative).
    model_path : str or Path, optional
        Model file (informative).

    Attributes
    ----------
    times, counts, livetime, model_version, model_path
        As given.
    rate : float
        Mean rate counts / livetime [Hz].
    """

    def __init__(self, density, times, counts, livetime, seed=0, model_version=None, model_path=None):
        # Built time-dependent density
        self._density = density
        # Pool of times [unix s]
        self.times = np.asarray(times, dtype=np.float64)
        # Normalization over the orientation file
        self.counts = float(counts)
        self.livetime = float(livetime)
        self.rate = self.counts / self.livetime
        # Informative metadata
        self.model_version = model_version
        self.model_path = model_path
        # Random generator of the per-point times
        self._rng = np.random.default_rng(seed)

    @classmethod
    def from_files(cls, model_path, ori_path, n_pool=100_000, pool_seed=31, seed=0,
                   batch_size=4096, device="cpu", rate_block_size=100):
        """
        Build the time average from a model file and an orientation file.

        Parameters
        ----------
        model_path : str or Path
            Time-dependent NF model file (major version 1 or 2), e.g. ``nfbackground_v2-00.pt``.
        ori_path : str or Path
            Orientation file: interval times and live times.
        n_pool : int, default 100_000
            Size of the time pool (its sampling error is the spread of p over time / sqrt(n_pool)).
        pool_seed : int, default 31
            Seed of the pool draw (31 = notebook 17).
        seed : int, default 0
            Seed of the per-point time draws in ``evaluate``.
        batch_size : int, default 4096
            Points per flow call (>= 2048 is fastest on the M5).
        device : str, default "cpu"
            Torch device.
        rate_block_size : int, default 100
            Intervals per ``evaluate_rate`` call (large calls segfaulted before:
            scripts/sample_v2_with_event_times.py:121).
        """
        # Model dictionary: "version", "density_input", "rate_input"
        model_file = load_nf_model(model_path)                                  # Pascal's NFModelIO.py
        model_version = str(model_file["version"])
        major_version = int(model_version.split(".")[0])
        if major_version not in TIME_DEPENDENT_VERSIONS:
            raise ValueError(f"Major version {major_version} is not time dependent "
                             f"(expected one of {TIME_DEPENDENT_VERSIONS}); use NFBinnedTemplate directly.")

        # Density and rate classes picked from the major version (NFBackground.py); None = no torch.compile
        density = BackgroundDensityApproximation(major_version, model_file["density_input"],
                                                 device, batch_size, None)
        rate_model = BackgroundRateApproximation(major_version, model_file["rate_input"])

        # Interval midpoints [unix s] and live times [s]
        history = SpacecraftHistory.open(ori_path)                              # cosipy's spacecraft_file.py
        t_mid = 0.5 * (history.intervals_tstart.unix + history.intervals_tstop.unix)
        livetime = history.livetime.to_value(u.s)

        # Expected counts per interval n_k = R(t_k) * livetime_k, and the weights w_k
        counts_per_interval = expected_counts_per_interval(rate_model, t_mid, livetime, rate_block_size)
        weights = counts_per_interval / counts_per_interval.sum()

        # Pool of times distributed like w
        rng_pool = np.random.default_rng(pool_seed)
        times = rng_pool.choice(t_mid, size=n_pool, replace=True, p=weights)

        return cls(density, times, counts_per_interval.sum(), livetime.sum(), seed=seed,
                   model_version=model_version, model_path=Path(model_path))

    def evaluate(self, em, phi, chi, psi):
        """
        p_bar at paired points, with one random pool time per point.

        Parameters
        ----------
        em, phi, chi, psi : np.ndarray (n,)
            Em [keV], Phi, chi, psi [rad], spacecraft frame.

        Returns
        -------
        np.ndarray (n,)
            Density [keV^-1 rad^-1 sr^-1], float64. Unbiased per point; exact only
            after averaging over many points (e.g. the nodes of a bin).
        """
        # Source coordinates, column order of template.py:250
        source = torch.from_numpy(np.stack([em, phi, chi, psi], axis=1).astype(np.float64))
        # One random pool time per point
        t_points = self._rng.choice(self.times, size=len(source))
        # Context: unix time, float64 (float32 resolves 1.8e9 s only to ~128 s), shape (n, 1)
        context = torch.from_numpy(t_points).reshape(-1, 1)
        return self._density.evaluate_density(context, source).numpy().astype(np.float64)   # cosipy's NFBase.py


class TimeAveragedTemplate(NFBinnedTemplate):
    """``NFBinnedTemplate`` for a ``TimeAveragedNFDensity``.

    Replaces only the model loading and the density call; the integration,
    binning, Galactic conversion and cosipy background are those of
    ``NFBinnedTemplate`` unchanged. ``model_counts``, ``model_livetime`` and
    ``rate`` are the time-averaged normalization.

    Parameters
    ----------
    averaged_density : TimeAveragedNFDensity
        The time-averaged density.
    **settings
        Settings of ``NFBinnedTemplate`` (sky-node corrections, ...). Its
        ``batch_size`` and ``device`` do not apply to the density, which was built
        with its own.
    """

    def __init__(self, averaged_density, **settings):
        self.averaged_density = averaged_density
        # The parent calls _load_model, then sets up the rest
        super().__init__(averaged_density.model_path, **settings)

    def _load_model(self, model_path):
        """Normalization and density from the time-averaged density (no file is read)."""
        averaged = self.averaged_density
        self.model_version = averaged.model_version
        self.model_counts = averaged.counts
        self.model_livetime = averaged.livetime
        self.rate = averaged.rate
        # The underlying time-dependent density and flow (as template.py:153-155)
        self._density = averaged._density
        self._density_model = averaged._density._model

    def _evaluate_density(self, em, phi, chi, psi):
        """Time-averaged density at paired points (one random time per point)."""
        return self.averaged_density.evaluate(em, phi, chi, psi)


def expected_counts_per_interval(rate_model, t_mid, livetime, block_size=100):
    """
    Expected counts per interval, n_k = R(t_k) * livetime_k.

    Parameters
    ----------
    rate_model : BackgroundRateApproximation
        Time-dependent rate; its context is the unix time [s].
    t_mid : np.ndarray (n,)
        Interval midpoints [unix s].
    livetime : np.ndarray (n,)
        Live time of each interval [s].
    block_size : int, default 100
        Intervals per ``evaluate_rate`` call.

    Returns
    -------
    np.ndarray (n,)
        Expected counts per interval.
    """
    rate_mid = np.empty(len(t_mid))
    for start in range(0, len(t_mid), block_size):
        stop = min(start + block_size, len(t_mid))
        # Context: unix time, float64, shape (n, 1)
        t_block = torch.tensor(t_mid[start:stop], dtype=torch.float64).reshape(-1, 1)
        rate_mid[start:stop] = rate_model.evaluate_rate(t_block).numpy()
    return rate_mid * livetime
