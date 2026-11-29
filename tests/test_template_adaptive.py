"""Tests of the adaptive integrator (src/nf_template/template_adaptive.py), with analytic densities (no NF model)."""

import logging
from pathlib import Path

import numpy as np
import healpy as hp
import astropy.units as u
import pytest
from scipy.integrate import quad
from histpy import Axes, Axis, HealpixAxis

from src.nf_template import NFBinnedTemplate
from src.nf_template.template_adaptive import (genz_malik_rule, AdaptiveIntegrator, NFAdaptiveTemplate,
                                               em_phi_pieces, phi_limit, inverse_projection, GM_POINTS)
from src.nf_template.quadrature import compton_phi_rad
from src.adaptive_helpers import run_or_load, cell_centres

ORI_FILE = Path(__file__).resolve().parents[1] / "data/DC4_orientation.ori"
TMIN = 1835487300.0                              # start of the DC4 orientation file [unix s]


class AnalyticTemplate:
    """Stands in for NFBinnedTemplate: an analytic density, no seam clip."""
    seam_delta_rad = 0.0
    rate = 1.0

    def __init__(self, density):
        self.density = density

    def _evaluate_density(self, em, phi, chi, psi):
        return self.density(em, phi, chi, psi)


def test_genz_malik_rule_is_exact_for_low_degree_polynomials():
    points, w7, w5, _, _ = genz_malik_rule(4)
    assert len(points) == 57
    for powers in [(0, 0, 0, 0), (2, 0, 0, 0), (2, 2, 0, 0), (4, 0, 0, 0), (2, 2, 2, 0), (4, 2, 0, 0), (6, 0, 0, 0),
                   (2, 2, 2, 1), (3, 3, 1, 0)]:
        exact = np.prod([0 if k % 2 else 2 / (k + 1) for k in powers])
        values = np.prod(points**np.array(powers), axis=1)
        if sum(powers) <= 7:
            assert np.isclose(values @ w7, exact, atol=1e-12)
        if sum(powers) <= 5:
            assert np.isclose(values @ w5, exact, atol=1e-12)


def test_sky_cells_cover_every_pixel_exactly():
    nside = 8
    pixels = np.arange(hp.nside2npix(nside))
    integ = AdaptiveIntegrator(AnalyticTemplate(lambda em, phi, chi, psi: np.ones_like(em)), [100, 101], [0, 1],
                               nside, pixels, 1.0, psi_cuts_deg=[90.0, 90.3, 168.0])
    c = integ.cells
    value, _, _ = integ._evaluate(c)
    area = np.bincount(c["q"], value) / np.deg2rad(1.0)                 # divide by dEm dphi = 1 keV x 1 deg
    assert np.allclose(area, hp.nside2pixarea(nside), rtol=1e-12)

    g = integ.geometry
    pts = 0.5 * (c["lo"] + c["hi"])[:, None, :] + 0.5 * (c["hi"] - c["lo"])[:, None, :] * GM_POINTS[None]
    y, s, q = pts[..., 2], pts[..., 3], c["q"][:, None]
    psi, chi = inverse_projection(g["xc"][q] + (g["a"] - np.abs(y - g["yc"][q])) * s, y, g["chi_facet"][q])
    assert np.all(hp.ang2pix(nside, psi, chi) == g["pixels"][q])


def test_phi_pieces_fill_the_phi_bin_at_every_em():
    e1, e2 = np.array([7.5, 10.0, 18.0]), np.array([500.0, 511.0])
    for em_lo, em_hi in [(100, 158.5), (398.1, 631.0), (1584.9, 2511.9)]:
        for j in range(30):
            rows = em_phi_pieces(em_lo, em_hi, np.deg2rad(6 * j), np.deg2rad(6 * j + 6), np.array([264.0]),
                                 np.deg2rad([16.0, 155.0]), e1, e2)
            for em in np.linspace(em_lo + 0.01, em_hi - 0.01, 23):
                widths = [phi_limit(np.array(k1), np.array(v1), np.array(em)) - phi_limit(np.array(k0), np.array(v0), np.array(em))
                          for a0, a1, k0, v0, k1, v1 in rows if a0 <= em < a1]
                assert min(widths) >= -1e-12
                assert np.isclose(sum(widths), np.deg2rad(6), atol=1e-12)


@pytest.mark.parametrize("pixel", [0, 4, 148, 372, 756])
def test_step_on_a_compton_curve_and_sky_variation(pixel):
    def f_em_phi(em, phi):
        step = np.where(phi > np.nan_to_num(compton_phi_rad(em, 10.0), nan=np.pi), 1.0, 1e-3)
        return np.exp(-em / 300) * (1 + 0.5 * np.cos(phi)) * step

    def g_sky(psi, chi):
        return 1 + 0.3 * np.cos(psi) + 0.2 * np.sin(3 * chi) * np.sin(psi)

    integ = AdaptiveIntegrator(AnalyticTemplate(lambda em, phi, chi, psi: f_em_phi(em, phi) * g_sky(psi, chi)),
                               [100, 158.5], [42, 48, 54], 8, [pixel], 1e6, phi_e1_breaks_kev=[10.0])
    result = integ.run(rel_tol=1e-7, verbose=False)

    def em_phi_reference(p0, p1):
        def inner(em):
            pc = min(max(np.nan_to_num(compton_phi_rad(em, 10.0), nan=np.pi), p0), p1)
            F = lambda a, b: (b - a) + 0.5 * (np.sin(b) - np.sin(a))
            return np.exp(-em / 300) * (1e-3 * F(p0, pc) + F(pc, p1))
        return quad(inner, 100, 158.5, limit=500, epsabs=0, epsrel=1e-12)[0]

    k = 10
    children = hp.ring2nest(8, pixel) * 4**k + np.arange(4**k)
    psi, chi = hp.pix2ang(8 * 2**k, children, nest=True)
    sky = hp.nside2pixarea(8) / 4**k * g_sky(psi, chi).sum()
    for j, (p0, p1) in enumerate([(42, 48), (48, 54)]):
        reference = em_phi_reference(np.deg2rad(p0), np.deg2rad(p1)) * sky
        assert np.isclose(result["probability"][0, j, 0], reference, rtol=1e-6)


def test_min_cells_per_bin_is_reached_and_keeps_the_integral():
    density = lambda em, phi, chi, psi: np.exp(-em / 300) * (1 + 0.5 * np.cos(phi))
    integ = AdaptiveIntegrator(AnalyticTemplate(density), [100, 158.5], [42, 48, 54], 8, [148], 1e6)
    coarse = integ.run(rel_tol=1e-3, verbose=False)["probability"].copy()
    integ = AdaptiveIntegrator(AnalyticTemplate(density), [100, 158.5], [42, 48, 54], 8, [148], 1e6)
    result = integ.run(rel_tol=1e-3, min_cells_per_bin=16, verbose=False)
    assert np.all(result["n_cells"] >= 16) and np.all(result["done"])
    assert np.allclose(result["probability"], coarse, rtol=1e-6)


# ---------------------------------------------------------------------------
# AdaptiveIntegrator: memory chunks, cell limit, cell volumes, saved results
# ---------------------------------------------------------------------------

def smooth_density(em, phi, chi, psi):
    return np.exp(-em / 300) * (1 + 0.5 * np.cos(phi)) * (1 + 0.3 * np.cos(psi) + 0.2 * np.sin(3 * chi) * np.sin(psi))


def test_chunks_of_cells_do_not_change_the_result():
    integ = AdaptiveIntegrator(AnalyticTemplate(smooth_density), [100, 158.5], [42, 48, 54], 8, [148, 372], 1e6,
                               phi_e1_breaks_kev=[10.0], psi_cuts_deg=[90.0])
    whole = integ._evaluate(integ.cells)
    chunked = integ._evaluate(integ.cells, chunk=57 * 3)
    # equal up to rounding (the matrix product rounds differently for a different number of cells)
    assert np.allclose(chunked[0], whole[0], rtol=1e-14, atol=0)
    assert np.allclose(chunked[1], whole[1], rtol=0, atol=1e-14 * whole[0].max())
    assert np.array_equal(chunked[2], whole[2])


def test_max_cells_is_not_exceeded():
    step = lambda em, phi, chi, psi: np.where(psi > 1.0, 1.0, 1e-3)          # an edge without a cut
    integ = AdaptiveIntegrator(AnalyticTemplate(step), [100, 158.5], [42, 48], 8, [148], 1e6)
    max_cells = len(integ.cells["em0"]) + 10
    integ.run(rel_tol=1e-9, max_cells=max_cells, verbose=False)
    assert len(integ.cells["em0"]) <= max_cells


def test_cell_volumes_add_up_to_the_initial_cells():
    integ = AdaptiveIntegrator(AnalyticTemplate(smooth_density), [100, 158.5], [42, 48, 54], 8, [148], 1e6)
    n_initial = len(integ.cells["em0"])
    result = integ.run(rel_tol=1e-8, verbose=False)
    assert result["n_cells"].sum() > n_initial                           # some cells were cut
    assert np.isclose(cell_centres(integ)["volume"].sum(), n_initial, rtol=1e-12)
    assert result["bin_evaluations"].sum() == result["evaluations"]


def test_run_or_load_checks_the_settings(tmp_path):
    path = tmp_path / "result.npz"
    new = lambda pixel: AdaptiveIntegrator(AnalyticTemplate(smooth_density), [100, 158.5], [42, 48], 8, [pixel], 1e6)
    saved = run_or_load(path, new(148), rel_tol=1e-4, verbose=False)
    loaded = run_or_load(path, new(148), rel_tol=1e-4, verbose=False)        # same settings: loaded
    assert np.array_equal(loaded["probability"], saved["probability"])
    with pytest.raises(ValueError):
        run_or_load(path, new(148), rel_tol=1e-5, verbose=False)             # other stopping rule
    with pytest.raises(ValueError):
        run_or_load(path, new(149), rel_tol=1e-4, verbose=False)             # other pixel


# ---------------------------------------------------------------------------
# NFAdaptiveTemplate: the same template as NFBinnedTemplate, adaptive integral
# ---------------------------------------------------------------------------

class AnalyticAdaptive(NFAdaptiveTemplate):
    """NFAdaptiveTemplate with ``density(em, phi, chi, psi)`` instead of the NF model."""

    def __init__(self, density, **settings):
        self._analytic_density = density
        super().__init__("no model file", **settings)

    def _load_model(self, model_path):
        self.model_version = "3.00"
        self.model_counts = 1000.0
        self.model_livetime = 100.0
        self.rate = 10.0

    def _evaluate_density(self, em, phi, chi, psi):
        return self._analytic_density(em, phi, chi, psi)


class AnalyticFixed(NFBinnedTemplate):
    """NFBinnedTemplate with an analytic density (as in test_nf_template.py)."""

    def __init__(self, density, **settings):
        self._analytic_density = density
        super().__init__("no model file", **settings)

    _load_model = AnalyticAdaptive._load_model

    def _evaluate_density(self, em, phi, chi, psi):
        return self._analytic_density(em, phi, chi, psi)


def make_axes(em_edges_kev, phi_edges_deg, nside, scheme="ring"):
    return Axes([Axis(np.asarray(em_edges_kev, dtype=float) * u.keV, label="Em"),
                 Axis(np.asarray(phi_edges_deg, dtype=float) * u.deg, label="Phi"),
                 HealpixAxis(nside=nside, scheme=scheme, label="PsiChi")])


EM_EDGES = [100.0, 200.0, 500.0]
PHI_EDGES = np.arange(0, 181, 30)
E_RANGE = EM_EDGES[-1] - EM_EDGES[0]


def constant_density(em, phi, chi, psi):
    """Normalized constant density over [100, 500] keV x [0, pi] x full sky."""
    return np.full(len(em), 1.0 / (E_RANGE * np.pi * 4 * np.pi))


def test_constant_density_integrates_to_one():
    template = AnalyticAdaptive(constant_density)
    P = template.compute(make_axes(EM_EDGES, PHI_EDGES, nside=4), counts_per_probability=1e6)
    bin_volume = (np.diff(EM_EDGES)[:, None, None] * np.deg2rad(np.diff(PHI_EDGES))[None, :, None]
                  * hp.nside2pixarea(4))
    assert np.allclose(P, bin_volume / (E_RANGE * np.pi * 4 * np.pi), rtol=1e-12)
    assert np.isclose(P.sum(), 1.0, rtol=1e-12)
    assert template.computed.all() and template.done.all()


def test_same_template_as_nf_binned_template_where_both_are_exact():
    # Density ~ Em**3: 2 GL nodes per Em bin and the Genz-Malik rule (degree 7) are both exact
    density = lambda em, phi, chi, psi: em**3
    axes = make_axes(EM_EDGES, [0, 90, 180], nside=2)
    fixed = AnalyticFixed(density).compute(axes, subpixel_level=0, n_em_per_bin=2, n_phi_per_bin=1)
    adaptive = AnalyticAdaptive(density).compute(axes, counts_per_probability=1e6)
    assert np.allclose(adaptive, fixed, rtol=1e-12)


def test_class_matches_the_integrator():
    template = AnalyticAdaptive(smooth_density)
    axes = make_axes([100, 158.5, 251.2], [0, 60, 120, 180], nside=4)
    pixels = [0, 50, 100]
    P = template.compute(axes, 1e6, pixels, phi_e1_breaks_kev=[10.0], psi_cuts_deg=[90.0])
    for k, pixel in enumerate(pixels):
        integ = AdaptiveIntegrator(template, [100, 158.5, 251.2], [0, 60, 120, 180], 4, [pixel], 1e6,
                                   phi_e1_breaks_kev=[10.0], psi_cuts_deg=[90.0])
        assert np.allclose(P[:, :, k], integ.run(verbose=False)["probability"][:, :, 0], rtol=1e-12)


def test_pixels_per_run_and_chunks_do_not_change_the_result():
    template = AnalyticAdaptive(smooth_density)
    axes = make_axes([100, 158.5, 251.2], [0, 60, 120, 180], nside=4)
    one = template.compute(axes, 1e6, pixels_per_run=1, points_per_chunk=57 * 5)
    many = template.compute(axes, 1e6, pixels_per_run=50, points_per_chunk=10_000_000)
    assert np.allclose(one, many, rtol=1e-12)


def test_nested_pixels_give_the_same_result():
    pixels_ring = np.array([0, 50, 100, 191])
    pixels_nest = hp.ring2nest(4, pixels_ring)
    ring = AnalyticAdaptive(smooth_density).compute(make_axes(EM_EDGES, PHI_EDGES, 4, "ring"), 1e6, pixels_ring)
    nest = AnalyticAdaptive(smooth_density).compute(make_axes(EM_EDGES, PHI_EDGES, 4, "nested"), 1e6, pixels_nest)
    assert np.allclose(ring, nest, rtol=1e-12)


def test_changed_settings_discard_results(caplog):
    template = AnalyticAdaptive(constant_density)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    template.compute(axes, 1e6, [0, 1])
    template.compute(axes, 1e6, [0, 1], pixels_per_run=1)               # run settings only: results kept
    assert template.computed.sum() == 2
    with caplog.at_level(logging.WARNING):
        template.compute(axes, 1e6, [0], z_tol=0.05)
    assert "discarded" in caplog.text
    assert template.computed.sum() == 1


def test_input_checks():
    template = AnalyticAdaptive(constant_density)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    with pytest.raises(ValueError):
        template.compute(axes, None, [0])                               # z_tol rule without R * T
    with pytest.raises(ValueError):
        template.compute(axes, 1e6, [0], psi_cuts_deg=[180.0])
    with pytest.raises(ValueError):
        template.compute(axes, 1e6, [0], z_tol=0.0)
    with pytest.raises(NotImplementedError):
        template.n_evaluations(axes)
    with pytest.raises(RuntimeError):
        AnalyticAdaptive(constant_density).to_histogram()               # no binning yet
    template.compute(axes, None, [0], rel_tol=1e-6)                     # rel_tol rule: no R * T needed


needs_ori = pytest.mark.skipif(not ORI_FILE.is_file(), reason="orientation file not available")


@pytest.fixture(scope="module")
def history():
    """One day of the DC4 orientation file."""
    from src.nf_template.template import _open_history
    return _open_history(ORI_FILE, TMIN, TMIN + 86400.0)


@needs_ori
@pytest.mark.parametrize("frame", ["local", "galactic"])
def test_free_norm_background_matches_counts(history, frame):
    template = AnalyticAdaptive(lambda em, phi, chi, psi: 1.0 + np.cos(psi)**2)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    counts = template.get_binned_background(axes, frame, history)
    background = template.get_free_norm_background(axes, frame, history)
    assert np.allclose(background.expectation().contents, counts.contents, rtol=1e-12)
    if frame == "local":
        livetime = history.livetime.to_value(u.s).sum()
        assert np.allclose(counts.contents, template.rate * livetime * template.probability, rtol=1e-14)


@needs_ori
def test_galactic_counts_as_nf_binned_template(history):
    # Constant density: both integrals exact, so the Galactic counts must agree
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    fixed = AnalyticFixed(constant_density).get_binned_background(axes, "galactic", history, subpixel_level=0,
                                                                  n_em_per_bin=1, n_phi_per_bin=1)
    adaptive = AnalyticAdaptive(constant_density).get_binned_background(axes, "galactic", history)
    assert np.allclose(adaptive.contents, fixed.contents, rtol=1e-10)
