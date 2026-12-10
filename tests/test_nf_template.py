"""Tests of src/nf_template (run from the repository root: .venv/bin/python -m pytest tests).

The NF model files are ~210 MB, so the template tests use ``AnalyticTemplate``:
the same class with an analytic density instead of the flow. The integral,
binning, chunking and outputs are the real code. Tests that need the
orientation file are skipped if it is missing.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import healpy as hp
import astropy.units as u
import pytest
from histpy import Axes, Axis, HealpixAxis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # so that "src.nf_template" is found
from src.nf_template import NFBinnedTemplate, galactic_conversion_matrix   # noqa: E402
from src.nf_template.quadrature import (gl_nodes, binned_gl_nodes, node_to_bin_matrix,   # noqa: E402
                                        healpix_subpixel_nodes, polar_pixel_nodes, near_pole,
                                        ring_from_pole, compton_phi_rad, compton_em_kev, compton_em_breaks,
                                        compton_phi_gl_nodes, compton_phi_e2_rad, compton_em_e2_kev,
                                        equator_pixel_nodes, touches_chi_zero)

ORI_FILE = ROOT / "data/DC4_orientation.ori"
TMIN = 1835487300.0                              # start of the DC4 orientation file [unix s]


# ---------------------------------------------------------------------------
# A template with an analytic density (no model file)
# ---------------------------------------------------------------------------

class AnalyticTemplate(NFBinnedTemplate):
    """NFBinnedTemplate with ``density(em, phi, chi, psi)`` instead of the NF model."""

    def __init__(self, density, **settings):
        self._analytic_density = density
        self.n_points = 0                        # density evaluations made so far
        super().__init__("no model file", **settings)

    def _load_model(self, model_path):
        self.model_version = "3.00"
        self.model_counts = 1000.0
        self.model_livetime = 100.0
        self.rate = 10.0

    def _evaluate_density(self, em, phi, chi, psi):
        self.n_points += len(em)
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


# Pole settings scaled to NSIDE 4 (its pixel centres are > 4 deg from the poles), small levels for speed
POLE_SETTINGS = dict(polar_rings=1, polar_subpixel_level=2, pole_colat_deg=8.0, pole_subpixel_level=3,
                     near_pole_rings=3, near_pole_subpixel_level=1)


# ---------------------------------------------------------------------------
# Quadrature (pure geometry)
# ---------------------------------------------------------------------------

def test_gl_nodes_integrate_polynomials_exactly():
    # n Gauss-Legendre nodes integrate polynomials of degree <= 2n - 1 exactly
    x, w = gl_nodes(2.0, 5.0, 4)
    assert np.isclose(np.sum(w * x**7), (5.0**8 - 2.0**8) / 8, rtol=1e-13)


def test_binned_gl_weights_sum_to_bin_widths():
    edges = np.array([0.0, 1.0, 3.0])
    nodes, weights, bin_index = binned_gl_nodes(edges, 3, breaks=[2.0])
    assert len(nodes) == 3 * 3                                   # bin 1 is split at 2.0: two pieces
    matrix = node_to_bin_matrix(weights, bin_index, 2)
    assert np.allclose(matrix.sum(axis=1), np.diff(edges))
    assert np.all((nodes[bin_index == 1] > 1.0) & (nodes[bin_index == 1] < 3.0))


@pytest.mark.parametrize("nest", [True, False])
def test_subpixel_weights_cover_the_sky(nest):
    nside, level = 4, 2
    pixels = np.arange(hp.nside2npix(nside))
    _, _, weights = healpix_subpixel_nodes(nside, level, pixels, nest=nest)
    assert np.allclose(weights.sum(axis=1), hp.nside2pixarea(nside))
    assert np.isclose(weights.sum(), 4 * np.pi)


def test_ring_from_pole():
    # 1 = the ring touching the nearer pole (4 pixels at each pole), up to 2 * nside at the equator
    for nside in (1, 2, 4, 8, 16):
        for nest in (False, True):
            pixels = np.arange(hp.nside2npix(nside))
            ring = ring_from_pole(nside, pixels, nest)
            colatitude = hp.pix2ang(nside, pixels, nest=nest)[0]
            to_pole = np.minimum(colatitude, np.pi - colatitude)
            assert ring.min() == 1 and ring.max() == 2 * nside and np.sum(ring == 1) == 8
            assert all(np.ptp(to_pole[ring == r]) < 1e-9 for r in np.unique(ring))   # one distance per ring
            assert np.all(np.diff(ring[np.argsort(to_pole)]) >= 0)                   # rings ordered by distance


def test_rings_select_the_511_kev_pixels():
    # At NSIDE 16, 1 and 3 rings are exactly the former angles: centre within 4 and 10 deg of a pole
    pixels = np.arange(hp.nside2npix(16))
    ring = ring_from_pole(16, pixels, False)
    assert np.array_equal(ring <= 1, near_pole(16, pixels, False, np.deg2rad(4.0)))
    assert np.array_equal(ring <= 3, near_pole(16, pixels, False, np.deg2rad(10.0)))
    levels = AnalyticTemplate(constant_density).subpixel_levels(16, pixels, False, 2)          # defaults
    assert np.array_equal(levels, np.where(ring <= 1, 5, np.where(ring <= 3, 3, 2)))
    off = AnalyticTemplate(constant_density, polar_rings=0, near_pole_rings=0)                 # corrections off
    assert np.all(off.subpixel_levels(16, pixels, False, 2) == 2)


def test_touches_chi_zero():
    # NSIDE 16: pixel 1440 has its centre on chi = 0; 1441 (next to it) and 435 (chi = 90 deg) do not touch it
    nside = 16
    pixels = np.arange(hp.nside2npix(nside))
    seam = touches_chi_zero(nside, pixels, False)
    assert seam[1440] and not seam[1441] and not seam[435]
    ring = ring_from_pole(nside, pixels, False)
    assert all(seam[ring == r].any() for r in np.unique(ring))                   # every ring has a seam pixel
    # Same pixels in NESTED ordering
    assert np.array_equal(touches_chi_zero(nside, hp.ring2nest(nside, pixels), True), seam)
    # Away from the polar ring, a touching pixel has its centre close to chi = 0 (polar-cap pixels are wide in chi)
    _, chi_centre = hp.pix2ang(nside, pixels[seam])
    off_pole = ring[seam] > 1
    assert np.all(np.rad2deg(np.minimum(chi_centre, 2 * np.pi - chi_centre))[off_pole] < 30)


def test_seam_pixel_level_option():
    nside = 16
    pixels = np.arange(hp.nside2npix(nside))
    default = AnalyticTemplate(constant_density).subpixel_levels(nside, pixels, False, 2)
    # Off by default: same levels as with the option set to None explicitly
    off = AnalyticTemplate(constant_density, seam_pixel_subpixel_level=None).subpixel_levels(nside, pixels, False, 2)
    assert np.array_equal(default, off)
    # On: only pixels touching chi = 0 change (polar pixels keep their level), to at least 4
    on = AnalyticTemplate(constant_density, seam_pixel_subpixel_level=4).subpixel_levels(nside, pixels, False, 2)
    seam = touches_chi_zero(nside, pixels, False)
    polar = ring_from_pole(nside, pixels, False) <= 1
    assert np.array_equal(on[~seam | polar], default[~seam | polar])
    assert np.all(on[seam & ~polar] == np.maximum(default[seam & ~polar], 4))
    assert on[1440] == 4


def test_seam_near_pole_level_option():
    nside = 16
    pixels = np.arange(hp.nside2npix(nside))
    seam = touches_chi_zero(nside, pixels, False)
    ring = ring_from_pole(nside, pixels, False)
    base = AnalyticTemplate(constant_density, seam_pixel_subpixel_level=4).subpixel_levels(nside, pixels, False, 2)
    # Off by default (no near-pole seam level): same as base
    off = AnalyticTemplate(constant_density, seam_pixel_subpixel_level=4, seam_near_pole_rings=4)
    assert np.array_equal(off.subpixel_levels(nside, pixels, False, 2), base)
    # On: chi = 0 pixels in rings 2-4 go to level 5; all other pixels as base
    on = AnalyticTemplate(constant_density, seam_pixel_subpixel_level=4, seam_near_pole_rings=4,
                          seam_near_pole_subpixel_level=5).subpixel_levels(nside, pixels, False, 2)
    raised = seam & (ring >= 2) & (ring <= 4)
    assert np.all(on[raised] == 5)
    assert np.array_equal(on[~raised], base[~raised])
    # The 12 near-pole test pixels of notebook 26 (5.8) all touch chi = 0
    assert np.all(raised[[4, 11, 12, 23, 24, 39, 3032, 3047, 3048, 3059, 3060, 3067]])


def test_seam_pixel_level_keeps_the_integral():
    # Constant density: exact at any level, so the option must not change P; the seam pixels use the higher level
    template = AnalyticTemplate(constant_density, **POLE_SETTINGS, seam_pixel_subpixel_level=2)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    pixels = np.arange(hp.nside2npix(4))
    planned = template.n_evaluations(axes, pixels, subpixel_level=1)
    P = template.compute(axes, pixels, subpixel_level=1)
    assert template.n_points == planned
    assert np.isclose(P.sum(), 1.0, rtol=1e-12)
    seam = touches_chi_zero(4, pixels, False) & (ring_from_pole(4, pixels, False) > 1)
    assert np.all(template.subpixel_level_used[seam] == 2)
    assert np.all(template.subpixel_level_used[~seam & (ring_from_pole(4, pixels, False) > 3)] == 1)


def test_compton_curve_and_its_inverse():
    # Edges of notebook 12 (Section 1.5): E1 = 8.9 keV at 59.9 / 13.8 deg, E1 = 19.5 keV at 103.8 / 20.8 / 16.2 deg
    phi = np.rad2deg(compton_phi_rad([100, 400, 100, 400, 511], [8.9, 8.9, 19.5, 19.5, 19.5]))
    assert np.allclose(phi, [59.9, 13.8, 103.8, 20.8, 16.2], atol=0.06)
    em = np.array([60.0, 120.0, 511.0, 3000.0])
    assert np.allclose(compton_em_kev(compton_phi_rad(em, 10.0), 10.0), em, rtol=1e-10)
    assert np.isnan(compton_phi_rad(10.0, 10.0)) and np.isnan(compton_phi_rad(12.0, 10.0))   # Em <= E1; cos phi < -1


def test_compton_e2_curve_and_its_inverse():
    # Narrow peak of notebook 12 (Section 1.12) at ~75 / 80 / 84 deg for 2 / 3 / 5 MeV: E2 = 511 keV
    phi = np.rad2deg(compton_phi_e2_rad([2000.0, 3000.0, 5000.0], 511.0))
    assert np.allclose(phi, [75.2, 80.2, 84.1], atol=0.06)
    assert np.all(np.diff(phi) > 0)                                  # fixed E2: phi rises with Em
    em = np.array([600.0, 2000.0, 9000.0])
    assert np.allclose(compton_em_e2_kev(compton_phi_e2_rad(em, 511.0), 511.0), em, rtol=1e-10)
    assert np.isclose(compton_em_e2_kev(0.0, 511.0), 511.0)          # the curve starts at phi = 0, Em = E2
    assert np.isnan(compton_phi_e2_rad(400.0, 511.0))                # Em <= E2
    assert np.isnan(compton_em_e2_kev(np.pi / 2 + 0.01, 511.0))      # E2 = 511 keV never passes 90 deg


def test_compton_phi_weights_sum_to_bin_widths():
    phi_edges = np.deg2rad(np.arange(0, 181, 30))
    em_nodes = np.array([100.0, 150.0, 400.0])
    nodes, weights = compton_phi_gl_nodes(phi_edges, 3, np.deg2rad([20.0]), em_nodes, [7.5, 18.0])
    assert nodes.shape == weights.shape[1:] and weights.shape[:2] == (6, 3)
    assert np.allclose(weights.sum(axis=2), np.diff(phi_edges)[:, None], rtol=1e-12)   # every Em node, every bin
    for e, em in enumerate(em_nodes):                    # each curve is a piece boundary: no node on it
        curves = compton_phi_rad(em, [7.5, 18.0])
        assert np.all(np.abs(nodes[e][:, None] - curves[None, :]) > 0)


@pytest.mark.parametrize("nest", [True, False])
def test_equator_nodes_cover_the_pixel(nest):
    # Equator ring: weights sum to the pixel area, every node lies inside its pixel
    for nside in (4, 8):
        pixels = np.arange(hp.nside2npix(nside))
        equator = pixels[np.isclose(hp.pix2ang(nside, pixels, nest=nest)[0], np.pi / 2)]
        assert len(equator) == 4 * nside
        colatitude, longitude, weights = equator_pixel_nodes(nside, equator, nest, [0.1, 0.3, 1, 3], 4)
        assert np.allclose(weights.sum(axis=1), hp.nside2pixarea(nside), rtol=1e-12)
        assert np.all(hp.ang2pix(nside, colatitude, longitude, nest=nest) == equator[:, None])
        assert not np.any(np.isclose(colatitude, np.pi / 2))         # no node on psi = 90 deg
    with pytest.raises(ValueError):
        equator_pixel_nodes(4, [0], False, [], 4)                     # not an equator pixel


def test_polar_nodes_cover_the_pixel():
    nside = 16
    polar = np.flatnonzero(near_pole(nside, np.arange(hp.nside2npix(nside)), False, np.deg2rad(4.0)))
    assert len(polar) == 8
    for pixel in polar:
        _, _, weights = polar_pixel_nodes(nside, pixel, False, 5, 7, np.deg2rad(1.0))
        assert np.isclose(weights.sum(), hp.nside2pixarea(nside), rtol=1e-12)


# ---------------------------------------------------------------------------
# The integral
# ---------------------------------------------------------------------------

def test_constant_density_integrates_to_one():
    template = AnalyticTemplate(constant_density, **POLE_SETTINGS)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    P = template.compute(axes, subpixel_level=1)

    # Each bin: density x dEm x dphi x pixel area; all bins together: 1
    bin_volume = (np.diff(EM_EDGES)[:, None, None] * np.deg2rad(np.diff(PHI_EDGES))[None, :, None]
                  * hp.nside2pixarea(4))
    assert np.allclose(P, bin_volume / (E_RANGE * np.pi * 4 * np.pi), rtol=1e-12)
    assert np.isclose(P.sum(), 1.0, rtol=1e-12)


def test_polynomial_in_energy_is_exact():
    # Density proportional to Em**3: 4 GL nodes per bin integrate it exactly
    template = AnalyticTemplate(lambda em, phi, chi, psi: em**3)
    axes = make_axes(EM_EDGES, [0, 180], nside=2)
    P = template.compute(axes, subpixel_level=0, n_em_per_bin=2, n_phi_per_bin=1)
    expected = np.diff(np.asarray(EM_EDGES)**4) / 4 * np.pi * hp.nside2pixarea(2)
    assert np.allclose(P[:, 0, :], expected[:, None], rtol=1e-12)


def test_n_evaluations_matches_compute():
    template = AnalyticTemplate(constant_density, **POLE_SETTINGS)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    pixels = np.arange(hp.nside2npix(4))
    planned = template.n_evaluations(axes, pixels, subpixel_level=1, em_breaks_kev=[150.0])
    template.compute(axes, pixels, subpixel_level=1, em_breaks_kev=[150.0], points_per_chunk=5_000)
    assert template.n_points == planned
    assert set(np.unique(template.subpixel_level_used)) == {1, 2}    # normal/near-pole level 1, polar level 2


def test_chunk_size_does_not_change_the_result():
    template = AnalyticTemplate(lambda em, phi, chi, psi: np.cos(psi)**2 + 0.1 * np.sin(chi) + em / 1000,
                                **POLE_SETTINGS)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    small = template.compute(axes, subpixel_level=1, points_per_chunk=1_000)
    large = template.compute(axes, subpixel_level=1, points_per_chunk=10_000_000)
    assert np.allclose(small, large, rtol=1e-12)


def test_changed_binning_discards_results(caplog):
    template = AnalyticTemplate(constant_density)
    template.compute(make_axes(EM_EDGES, PHI_EDGES, nside=4), [0, 1])
    with caplog.at_level(logging.WARNING):
        template.compute(make_axes(EM_EDGES, PHI_EDGES, nside=2), [0])
    assert "discarded" in caplog.text
    assert np.sum(template.subpixel_level_used >= 0) == 1


def test_step_on_a_compton_curve_is_integrated_exactly():
    # Density = 1 above the Compton curve of E1 = 10 keV, 0 below: an edge that moves with Em.
    # With Phi breaks on the curve (and Em breaks where it crosses a Phi edge) the integral is
    # exact to 1e-8; with fixed nodes the error is ~5 %.
    e1 = 10.0
    template = AnalyticTemplate(lambda em, phi, chi, psi: (phi > compton_phi_rad(em, e1)).astype(float),
                                polar_rings=0, near_pole_rings=0)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=1)
    quad = dict(subpixel_level=0, n_em_per_bin=8, n_phi_per_bin=2)

    # Reference: integral over Em of the Phi range above the curve, by scipy, split at the crossings
    from scipy.integrate import quad as scipy_quad
    phi_edges = np.deg2rad(PHI_EDGES)
    crossings = compton_em_breaks(phi_edges, [e1])
    exact = np.zeros((len(EM_EDGES) - 1, len(PHI_EDGES) - 1))
    for a, (em_lo, em_hi) in enumerate(zip(EM_EDGES[:-1], EM_EDGES[1:])):
        inside = crossings[(crossings > em_lo) & (crossings < em_hi)]
        for b, (phi_lo, phi_hi) in enumerate(zip(phi_edges[:-1], phi_edges[1:])):
            def above(em):
                return max(0.0, phi_hi - max(phi_lo, float(compton_phi_rad(em, e1))))
            exact[a, b] = scipy_quad(above, em_lo, em_hi, points=inside if inside.size else None,
                                     epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    exact *= hp.nside2pixarea(1)
    filled = exact > 0

    planned = template.n_evaluations(axes, [0], phi_e1_breaks_kev=[e1], **quad)
    on = template.compute(axes, [0], phi_e1_breaks_kev=[e1], **quad)[:, :, 0]
    assert template.n_points == planned
    assert np.allclose(on[filled], exact[filled], rtol=1e-8)
    assert np.all(on[~filled] == 0)

    off = template.compute(axes, [0], **quad)[:, :, 0]
    assert np.max(np.abs(off[filled] / exact[filled] - 1)) > 1e-2


def test_step_on_a_fixed_e2_curve_is_integrated_exactly():
    # Density = 1 below the Compton curve of E2 = 300 keV (it rises with Em from 55 to 101 deg), 0 above;
    # Em 400-1000 keV, where the curve exists everywhere.
    # With phi_e2_breaks_kev the integral is exact to 1e-8 (also with E1 curves switched on at the same time).
    e2 = 300.0
    template = AnalyticTemplate(lambda em, phi, chi, psi: (phi < compton_phi_e2_rad(em, e2)).astype(float),
                                polar_rings=0, near_pole_rings=0)
    em_edges = [400.0, 600.0, 1000.0]
    axes = make_axes(em_edges, PHI_EDGES, nside=1)
    quad = dict(subpixel_level=0, n_em_per_bin=8, n_phi_per_bin=2)

    from scipy.integrate import quad as scipy_quad
    phi_edges = np.deg2rad(PHI_EDGES)
    crossings = compton_em_breaks(phi_edges, [], [e2])
    exact = np.zeros((len(em_edges) - 1, len(PHI_EDGES) - 1))
    for a, (em_lo, em_hi) in enumerate(zip(em_edges[:-1], em_edges[1:])):
        inside = crossings[(crossings > em_lo) & (crossings < em_hi)]
        for b, (phi_lo, phi_hi) in enumerate(zip(phi_edges[:-1], phi_edges[1:])):
            def below(em):
                return max(0.0, min(phi_hi, float(compton_phi_e2_rad(em, e2))) - phi_lo)
            exact[a, b] = scipy_quad(below, em_lo, em_hi, points=inside if inside.size else None,
                                     epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    exact *= hp.nside2pixarea(1)
    filled = exact > 0

    for extra in (dict(), dict(phi_e1_breaks_kev=[10.0])):
        planned = template.n_evaluations(axes, [0], phi_e2_breaks_kev=[e2], **extra, **quad)
        template.n_points = 0
        on = template.compute(axes, [0], phi_e2_breaks_kev=[e2], **extra, **quad)[:, :, 0]
        assert template.n_points == planned
        assert np.allclose(on[filled], exact[filled], rtol=1e-8)
        assert np.all(on[~filled] == 0)

    off = template.compute(axes, [0], **quad)[:, :, 0]
    assert np.max(np.abs(off[filled] / exact[filled] - 1)) > 1e-2


def test_needle_at_psi_90_is_integrated_on_the_equator():
    # Density with a needle at psi = 90 deg (x16, decay length 0.05 deg), independent of Em, Phi, chi.
    # Equator option: exact to 1e-6; HEALPix sub-pixels (option off) put nodes on the needle: far off.
    nside, length = 4, np.deg2rad(0.05)

    def needle(em, phi, chi, psi):
        return 1 + 15 * np.exp(-np.abs(psi - np.pi / 2) / length)

    axes = make_axes([100.0, 200.0], [0, 180], nside=nside)
    quad = dict(subpixel_level=2, n_em_per_bin=1, n_phi_per_bin=1)
    pixels = np.arange(hp.nside2npix(nside))
    equator = pixels[np.isclose(hp.pix2ang(nside, pixels)[0], np.pi / 2)]

    # Reference: integral of f(z) * 2 w (1 - |z| / h) dz over the diamond (f depends on z = cos psi only)
    from scipy.integrate import quad as scipy_quad
    h, w = 2 / (3 * nside), np.pi / (4 * nside)
    def integrand(z):
        return needle(0, 0, 0, np.arccos(z)) * 2 * w * (1 - abs(z) / h)
    sky = 2 * scipy_quad(integrand, 0, h, points=[np.sin(length)], epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    expected = 100.0 * np.pi * sky                                   # x dEm x dphi

    on = AnalyticTemplate(needle, polar_rings=0, near_pole_rings=0, equator_psi_cuts_deg=[0.1, 0.3, 1, 3],
                          equator_points=8)
    planned = on.n_evaluations(axes, equator, **quad)
    P_on = on.compute(axes, equator, **quad)[0, 0]
    assert on.n_points == planned
    assert np.allclose(P_on, expected, rtol=1e-6)

    off = AnalyticTemplate(needle, polar_rings=0, near_pole_rings=0)
    P_off = off.compute(axes, equator, **quad)[0, 0]
    assert np.all(np.abs(P_off / expected - 1) > 0.1)


def test_n_evaluations_matches_compute_with_equator_option():
    template = AnalyticTemplate(constant_density, equator_psi_cuts_deg=[0.5, 2], **POLE_SETTINGS)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    planned = template.n_evaluations(axes, None, subpixel_level=1)
    P = template.compute(axes, subpixel_level=1, points_per_chunk=5_000)
    assert template.n_points == planned
    bin_volume = (np.diff(EM_EDGES)[:, None, None] * np.deg2rad(np.diff(PHI_EDGES))[None, :, None]
                  * hp.nside2pixarea(4))
    assert np.allclose(P, bin_volume / (E_RANGE * np.pi * 4 * np.pi), rtol=1e-12)   # constant density: exact


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def test_input_checks():
    template = AnalyticTemplate(constant_density)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    with pytest.raises(ValueError):
        template.compute(axes, subpixel_level=-1)
    with pytest.raises(ValueError):
        template.compute(axes, pixels=[hp.nside2npix(4)])            # pixel out of range
    with pytest.raises(ValueError):
        template.compute(axes, pixels=[3, 3])                         # repeated pixel
    with pytest.raises(ValueError):
        template.compute(make_axes(EM_EDGES, [0, 200], nside=4))      # Phi beyond 180 deg
    with pytest.raises(ValueError):
        template.get_binned_background(axes, "galactic", "unused.ori", pixels=[0])
    with pytest.raises(ValueError):
        template.get_binned_background(axes, "icrs", "unused.ori")
    with pytest.raises(ValueError):
        template.compute(axes, phi_e1_breaks_kev=[-1.0])            # E1 must be > 0
    with pytest.raises(ValueError):
        template.compute(axes, phi_e2_breaks_kev=[0.0])             # E2 must be > 0
    with pytest.raises(ValueError):
        AnalyticTemplate(constant_density, equator_psi_cuts_deg=[-1.0])       # cuts in (0, 90) deg
    with pytest.raises(ValueError):
        AnalyticTemplate(constant_density, equator_psi_cuts_deg=[0.5], equator_points=0)
    with pytest.raises(ValueError):
        AnalyticTemplate(constant_density, seam_delta_deg=2.0)
    with pytest.raises(RuntimeError):
        AnalyticTemplate(constant_density).to_histogram()             # no binning yet


# ---------------------------------------------------------------------------
# Outputs that need the orientation file
# ---------------------------------------------------------------------------

needs_ori = pytest.mark.skipif(not ORI_FILE.is_file(), reason="orientation file not available")


@pytest.fixture(scope="module")
def history():
    """One day of the DC4 orientation file."""
    from src.nf_template.template import _open_history
    return _open_history(ORI_FILE, TMIN, TMIN + 86400.0)


@needs_ori
def test_galactic_matrix_rows_and_sparse(history):
    livetime = history.livetime.to_value(u.s).sum()
    dense = galactic_conversion_matrix(history, 4, nest=False)
    sparse = galactic_conversion_matrix(history, 4, nest=False, sparse=True)
    assert np.allclose(dense.sum(axis=1), livetime, rtol=1e-10)
    assert np.allclose(sparse.toarray(), dense, rtol=1e-12, atol=0)


@needs_ori
@pytest.mark.parametrize("frame", ["local", "galactic"])
def test_free_norm_background_matches_counts(history, frame):
    template = AnalyticTemplate(lambda em, phi, chi, psi: 1.0 + np.cos(psi)**2, **POLE_SETTINGS)
    axes = make_axes(EM_EDGES, PHI_EDGES, nside=4)
    counts = template.get_binned_background(axes, frame, history)
    background = template.get_free_norm_background(axes, frame, history)
    assert np.allclose(background.expectation().contents, counts.contents, rtol=1e-12)
    if frame == "local":
        livetime = history.livetime.to_value(u.s).sum()
        assert np.allclose(counts.contents, template.rate * livetime * template.probability, rtol=1e-14)
