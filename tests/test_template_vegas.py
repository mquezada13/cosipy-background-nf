"""Tests of src/nf_template/template_vegas.py (run from the repository root: .venv/bin/python -m pytest tests).

``AnalyticVegasTemplate`` is ``NFVegasTemplate`` with an analytic density
instead of the flow (no model file); the box, the pixel mask, the seam strip,
the stopping rule and the bookkeeping are the real code. Small grids
(NSIDE 1, few points per iteration) keep the tests fast.
"""

import sys
from pathlib import Path

import numpy as np
import healpy as hp
import astropy.units as u
from histpy import Axes, Axis, HealpixAxis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # so that "src.nf_template" is found
from src.nf_template import NFVegasTemplate      # noqa: E402

EM_EDGES = [100.0, 500.0]
PHI_EDGES = [0.0, 60.0, 180.0]
NSIDE = 1
VOLUME = (EM_EDGES[-1] - EM_EDGES[0]) * np.pi * 4 * np.pi      # keV x rad x sr
FAST = dict(neval_warmup=2_000, nitn_warmup=3, neval_step=2_000, nitn_max=30)
COUNTS_PER_PROBABILITY = 1e4                                   # R * T for the stopping rule


class AnalyticVegasTemplate(NFVegasTemplate):
    """NFVegasTemplate with ``density(em, phi, chi, psi)`` instead of the NF model."""

    def __init__(self, density, **settings):
        self._analytic_density = density
        self.points = []                         # (em, phi, chi, psi) of every evaluation
        super().__init__("no model file", **settings)

    def _load_model(self, model_path):
        self.model_version = "3.00"
        self.model_counts = 1000.0
        self.model_livetime = 100.0
        self.rate = 10.0

    def _evaluate_density(self, em, phi, chi, psi):
        self.points.append(np.stack([em, phi, chi, psi], axis=1))
        return self._analytic_density(em, phi, chi, psi)


def make_axes(nside=NSIDE, scheme="ring"):
    return Axes([Axis(np.asarray(EM_EDGES) * u.keV, label="Em"),
                 Axis(np.asarray(PHI_EDGES) * u.deg, label="Phi"),
                 HealpixAxis(nside=nside, scheme=scheme, label="PsiChi")])


def constant_density(em, phi, chi, psi):
    """Normalized constant density over the whole box: its integral over all bins is 1."""
    return np.full(len(em), 1.0 / VOLUME)


def test_constant_density_gives_bin_volumes():
    """P of each bin = its volume / total volume, within the VEGAS error; all bins sum to 1."""
    # The old one-run-per-bin version was 4 sigma low here with 2,000 points (variance-weighted
    # average of iterations); the equal-weight average on a frozen grid is not (seeds 1-3 with
    # FAST: -0.4, +0.2, +0.4 sigma). 20,000 points keep the test strict.
    accurate = dict(FAST, neval_warmup=20_000, neval_step=20_000)
    template = AnalyticVegasTemplate(constant_density)
    P = template.compute(make_axes(), COUNTS_PER_PROBABILITY, seed=1, **accurate)   # (1, 2, 12)

    phi_fraction = (np.diff(np.deg2rad(PHI_EDGES)) / np.pi)[None, :, None]       # dphi, not dcos(phi)
    expected = phi_fraction / hp.nside2npix(NSIDE) * np.ones_like(P)
    pull = (P - expected) / template.probability_error
    assert np.all(np.abs(pull) < 4)

    total_error = np.sqrt(np.sum(template.probability_error**2))
    assert abs(P.sum() - 1) < 4 * total_error
    assert template.computed.all()
    assert np.all(template.n_iterations_used < FAST["nitn_max"])                 # goal reached, not the limit


def test_density_is_evaluated_only_inside_the_pixel_and_off_the_seam():
    template = AnalyticVegasTemplate(constant_density, seam_delta_deg=0.5)
    pixel = 4
    template.compute(make_axes(), COUNTS_PER_PROBABILITY, pixels=[pixel], seed=2, **FAST)
    points = np.concatenate(template.points)

    # psi, chi given to the density: in the pixel (up to the seam clip, which moves chi by <= 0.5 deg)
    psi, chi = points[:, 3], points[:, 2]
    delta = np.deg2rad(0.5)
    assert chi.min() >= delta and chi.max() <= 2 * np.pi - delta
    inside = hp.ang2pix(NSIDE, psi, chi) == pixel
    assert inside.mean() > 0.99

    # The evaluation count is the number of points given to the density
    assert template.n_evaluations_used[pixel] == len(points)


def test_seed_makes_each_bin_reproducible_whatever_the_pixel_order():
    first = AnalyticVegasTemplate(constant_density).compute(make_axes(), COUNTS_PER_PROBABILITY,
                                                            pixels=[3, 7], seed=5, **FAST)
    second = AnalyticVegasTemplate(constant_density).compute(make_axes(), COUNTS_PER_PROBABILITY,
                                                             pixels=[7], seed=5, **FAST)
    np.testing.assert_array_equal(first[:, :, 1], second[:, :, 0])


def test_settings_change_discards_results():
    template = AnalyticVegasTemplate(constant_density)
    axes = make_axes()
    template.compute(axes, COUNTS_PER_PROBABILITY, pixels=[0], seed=1, **FAST)
    assert template.computed[0]

    template.compute(axes, COUNTS_PER_PROBABILITY, pixels=[1], seed=1, **FAST)    # same settings: kept
    assert template.computed[[0, 1]].all()

    template.compute(axes, COUNTS_PER_PROBABILITY, pixels=[1], seed=1, **dict(FAST, z_tol=0.2))
    assert not template.computed[0] and template.computed[1]
    assert np.isnan(template.probability[:, :, 0]).all()


def test_counts_error_is_counts_per_probability_times_error():
    template = AnalyticVegasTemplate(constant_density)
    template.compute(make_axes(), COUNTS_PER_PROBABILITY, pixels=[2], seed=1, **FAST)
    np.testing.assert_allclose(template.counts_error()[:, :, 2],
                               COUNTS_PER_PROBABILITY * template.probability_error[:, :, 2])
    assert np.isnan(template.counts_error()[:, :, 3]).all()
