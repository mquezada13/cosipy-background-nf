"""Tests of src/convergence_helpers.py (run from the repository root: .venv/bin/python -m pytest tests).

No NF model file: the density comes from ``AnalyticTemplate`` (tests/test_nf_template.py), the template
class with an analytic density. Densities are chosen so the exact integrals are known.
"""

import sys
from pathlib import Path

import numpy as np
import healpy as hp
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # so that "src" is found
from src import convergence_helpers as ch        # noqa: E402
from test_nf_template import AnalyticTemplate, make_axes   # noqa: E402

NSIDE = 16
PIXELS = [91, 435, 1520]
EM_EDGES_KEV = [1805.0, 1812.0]
PHI_EDGES_DEG = np.arange(0, 181, 3)


def ones(em, phi, chi, psi):
    return np.ones(len(em))


# ---------------------------------------------------------------------------
# Grids, density, Gauss-Legendre integrals
# ---------------------------------------------------------------------------

def test_fine_grid_centres():
    grid = ch.fine_grid(3.0, 6.0, 0.02)
    assert len(grid) == 150
    assert np.isclose(grid[0], 3.01) and np.isclose(grid[-1], 5.99)
    assert np.allclose(np.diff(grid), 0.02)


def test_density_at_pixel_centre_uses_the_pixel_centre():
    # density = colatitude psi, so the result must be the pixel-centre colatitude
    template = AnalyticTemplate(lambda em, phi, chi, psi: psi)
    for pixel in PIXELS:
        values = ch.density_at_pixel_centre(template, NSIDE, pixel, [1808.0, 1809.0], [10.0, 20.0])
        psi, _ = hp.pix2ang(NSIDE, pixel)
        assert np.allclose(values, psi)


def test_phi_integral_is_exact_for_a_cubic_with_and_without_breaks():
    # density = phi**3 (phi in rad): 4 points per piece integrate it exactly
    template = AnalyticTemplate(lambda em, phi, chi, psi: phi**3)
    low, high = 30.0, 33.0
    exact = (np.deg2rad(high)**4 - np.deg2rad(low)**4) / 4
    for breaks in ([], [31.0], [30.5, 31.7, 32.2]):
        value = ch.phi_integral(template, NSIDE, 435, 1808.5, low, high, breaks, 4)
        assert np.isclose(value, exact, rtol=1e-12)


def test_em_integral_is_exact_for_a_cubic_with_pieces():
    template = AnalyticTemplate(lambda em, phi, chi, psi: (em - 1800.0)**3)
    exact = ((1812.0 - 1800.0)**4 - (1805.0 - 1800.0)**4) / 4
    for pieces in ([1805.0, 1812.0], [1805.0, 1807.0, 1809.8, 1812.0]):
        value = ch.em_integral(template, NSIDE, 435, 45.0, pieces, 2)
        assert np.isclose(value, exact, rtol=1e-12)


def test_fine_phi_integrals_of_a_constant_are_the_bin_widths():
    template = AnalyticTemplate(ones)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, PIXELS, 1808.5, phi_fine)
    integrals = ch.fine_phi_integrals(density_phi, PHI_EDGES_DEG, 0.02)
    for pixel in PIXELS:
        assert np.allclose(integrals[pixel], np.deg2rad(3.0))


def test_density_along_em_shape():
    template = AnalyticTemplate(ones)
    em_fine = ch.fine_grid(1805.0, 1812.0, 0.01)
    phi_centres = 0.5 * (PHI_EDGES_DEG[:-1] + PHI_EDGES_DEG[1:])
    density_em = ch.density_along_em(template, NSIDE, PIXELS, em_fine, phi_centres)
    assert set(density_em) == set(PIXELS)
    assert density_em[435].shape == (60, 700)


# ---------------------------------------------------------------------------
# Phi breaks
# ---------------------------------------------------------------------------

def step_density(em, phi, chi, psi):
    # 1 below Phi = 4.36 deg, 2 above (4.36 deg lies on a boundary of the 0.02 deg grid)
    return np.where(phi < np.deg2rad(4.36), 1.0, 2.0)


def test_minimal_phi_breaks_constant_needs_none():
    template = AnalyticTemplate(ones)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, PIXELS, 1808.5, phi_fine)
    breaks, pieces = ch.minimal_phi_breaks(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5)
    assert breaks == []
    assert all(n == 1 for n in pieces.values())


def test_minimal_phi_breaks_only_in_the_bin_with_a_step():
    template = AnalyticTemplate(step_density)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, PIXELS, 1808.5, phi_fine)
    breaks, pieces = ch.minimal_phi_breaks(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5)

    # every break lies in the 3-6 deg bin, which needs more than one piece; the other bins none
    assert len(breaks) > 0
    assert all(3.0 < x < 6.0 for x in breaks)
    assert pieces[3.0] > 1
    assert all(n == 1 for low, n in pieces.items() if low != 3.0)

    # with the chosen breaks the bin is within 0.5 % of the exact integral
    exact = np.deg2rad(4.36 - 3.0) * 1.0 + np.deg2rad(6.0 - 4.36) * 2.0
    value = ch.phi_integral(template, NSIDE, 435, 1808.5, 3.0, 6.0, breaks, 4)
    assert abs(100 * (value / exact - 1)) <= 0.5


def test_minimal_phi_breaks_reports_a_bin_that_always_fails():
    # limit below zero: no rule can pass, the bin gets no breaks and is marked None
    template = AnalyticTemplate(ones)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, [435], 1808.5, phi_fine)
    breaks, pieces = ch.minimal_phi_breaks(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5,
                                           pieces_to_try=(1, 2), limit_percent=-1.0)
    assert breaks == []
    assert all(n is None for n in pieces.values())


def test_replace_breaks_in_bin():
    breaks = [3.5, 27.5, 28.5, 31.0]
    new = ch.replace_breaks_in_bin(breaks, 27.0, 30.0, 3)
    assert new == [3.5, 28.0, 29.0, 31.0]


def test_finer_reference_and_rule_comparison():
    template = AnalyticTemplate(step_density)
    reference = ch.finer_phi_reference(template, NSIDE, PIXELS, 1808.5, 3.0, 6.0, step_deg=0.002)
    exact = np.deg2rad(4.36 - 3.0) * 1.0 + np.deg2rad(6.0 - 4.36) * 2.0
    for pixel in PIXELS:
        assert np.isclose(reference[pixel], exact, rtol=1e-9)

    # a break on the step is exact, no break is not
    largest = ch.compare_phi_rules(template, NSIDE, reference, 1808.5, 3.0, 6.0,
                                   {"on the step": [4.36], "no break": []})
    assert largest["on the step"] < 1e-6
    assert largest["no break"] > 0.5


# ---------------------------------------------------------------------------
# Em rule
# ---------------------------------------------------------------------------

def test_check_em_rules_kink():
    # kink at 1807 keV (on a boundary of the 0.01 keV grid): a break there is exact, 2 points without fail
    template = AnalyticTemplate(lambda em, phi, chi, psi: np.abs(em - 1807.0) + 1.0)
    em_fine = ch.fine_grid(1805.0, 1812.0, 0.01)
    phi_centres = 0.5 * (PHI_EDGES_DEG[:-1] + PHI_EDGES_DEG[1:])
    density_em = ch.density_along_em(template, NSIDE, [435], em_fine, phi_centres)
    rules = {
        "2 points": ([1805.0, 1812.0], 2),
        "2 points, break 1807": ([1805.0, 1807.0, 1812.0], 2),
    }
    largest = ch.check_em_rules(template, NSIDE, density_em, 0.01, PHI_EDGES_DEG, rules)
    assert largest["2 points, break 1807"] < 1e-6
    assert largest["2 points"] > 0.5


# ---------------------------------------------------------------------------
# Template check: settings vs doubled
# ---------------------------------------------------------------------------

def test_compare_settings_doubled():
    doubled = np.ones((60, 3))
    settings = doubled.copy()
    settings[10, :] = 1.02                       # Phi bin 30-33 deg: +2 % at every pixel
    doubled[20, :] = 0.001                       # Phi bin 60-63 deg: +2 %, but below min_counts (0.01)
    settings[20, :] = 0.00102
    largest_pixel, failing = ch.compare_settings_doubled(settings, doubled, [91, 435, 1520], PHI_EDGES_DEG)
    assert failing == [30.0]
    # per pixel: 0.02 extra counts over about 60 counts
    assert 0.0 < largest_pixel < 0.5


# ---------------------------------------------------------------------------
# Sky regions the full-sky check skips (template class replaced by the analytic one)
# ---------------------------------------------------------------------------

class ConstantTemplate(AnalyticTemplate):
    """Called like NFBinnedTemplate(model_path, **settings); constant density, no model file."""

    def __init__(self, model_path, **settings):
        super().__init__(ones, **settings)


@pytest.fixture
def constant_sky(monkeypatch):
    monkeypatch.setattr(ch, "NFBinnedTemplate", ConstantTemplate)
    settings = dict(polar_rings=1, polar_subpixel_level=5, pole_colat_deg=1.0, pole_subpixel_level=7,
                    near_pole_rings=3, near_pole_subpixel_level=3, equator_psi_cuts_deg=[0.1, 0.3, 1, 3],
                    equator_points=4)
    axes = make_axes(EM_EDGES_KEV, [0, 90, 180], nside=NSIDE)
    return settings, axes


def test_polar_search_stops_at_the_first_that_passes(constant_sky):
    settings, axes = constant_sky
    chosen, counts = ch.polar_levels_search("no model file", settings, axes)
    # constant density: every level gives the pixel area, so the cheapest passes and nothing else is computed
    assert chosen == (3, 5)
    assert set(counts) == {(6, 8), (3, 5)}
    assert np.allclose(counts[3, 5], counts[6, 8], rtol=1e-9)


def test_polar_search_none_passes(constant_sky):
    settings, axes = constant_sky
    chosen, counts = ch.polar_levels_search("no model file", settings, axes, limit_percent=-1.0)
    assert chosen is None
    assert set(counts) == {(6, 8), (3, 5), (4, 6), (5, 7)}


def test_near_pole_search(constant_sky):
    settings, axes = constant_sky
    chosen, counts = ch.near_pole_levels_search("no model file", settings, axes)
    assert chosen == 2
    assert set(counts) == {"reference", 2}


def test_equator_points_comparison(constant_sky):
    settings, axes = constant_sky
    counts = ch.equator_points_comparison("no model file", settings, axes)
    assert set(counts) == {4, 8}
    assert np.isclose(counts[4], counts[8], rtol=1e-9)


# ---------------------------------------------------------------------------
# Cheapest-first additions (notebook 28): pixel average, cost search
# ---------------------------------------------------------------------------

def test_pixel_average_of_the_colatitude():
    # density = colatitude: the k = 2 pixel average is the mean colatitude of the 16 sub-pixel centres
    from src.nf_template.quadrature import healpix_subpixel_nodes
    template = AnalyticTemplate(lambda em, phi, chi, psi: psi)
    psi_sub, _, _ = healpix_subpixel_nodes(NSIDE, 2, [435], nest=False)
    value = ch.density_at_pixel(template, NSIDE, 435, [1808.0], [10.0], sky_level=2)
    assert np.isclose(value[0], psi_sub[0].mean())
    # sky_level None: the pixel centre
    centre = ch.density_at_pixel(template, NSIDE, 435, [1808.0], [10.0], sky_level=None)
    assert np.isclose(centre[0], hp.pix2ang(NSIDE, 435)[0])


def test_density_along_em_matches_point_by_point():
    template = AnalyticTemplate(lambda em, phi, chi, psi: em * phi + psi)
    em_fine = ch.fine_grid(1805.0, 1812.0, 0.5)
    phi_centres = np.array([1.5, 4.5, 7.5])
    density_em = ch.density_along_em(template, NSIDE, [435], em_fine, phi_centres, sky_level=1)
    for b, phi in enumerate(phi_centres):
        expected = ch.density_at_pixel(template, NSIDE, 435, em_fine, np.full(len(em_fine), phi), sky_level=1)
        assert np.allclose(density_em[435][b], expected)


def test_cheapest_phi_rule_constant():
    # constant: every bin passes with one piece, so the cheapest is the fewest points per piece
    template = AnalyticTemplate(ones)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, [435], 1808.5, phi_fine, sky_level=1)
    n_points, breaks, pieces = ch.cheapest_phi_rule(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5,
                                                    points_to_try=(2, 3, 4), sky_level=1)
    assert n_points == 2
    assert breaks == []


def test_cheapest_phi_rule_step_is_within_the_limit():
    template = AnalyticTemplate(step_density)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, [435], 1808.5, phi_fine)
    n_points, breaks, pieces = ch.cheapest_phi_rule(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5,
                                                    points_to_try=(2, 4))
    exact = np.deg2rad(4.36 - 3.0) * 1.0 + np.deg2rad(6.0 - 4.36) * 2.0
    value = ch.phi_integral(template, NSIDE, 435, 1808.5, 3.0, 6.0, breaks, n_points)
    assert abs(100 * (value / exact - 1)) <= 0.5
    assert all(3.0 < x < 6.0 for x in breaks)


def test_finer_reference_is_used_for_many_pieces():
    # with finer_from_pieces = 1 every bin with breaks is re-checked against the finer reference
    template = AnalyticTemplate(step_density)
    phi_fine = ch.fine_grid(0.0, 180.0, 0.02)
    density_phi = ch.density_along_phi(template, NSIDE, [435], 1808.5, phi_fine)
    breaks, pieces = ch.minimal_phi_breaks(template, NSIDE, density_phi, PHI_EDGES_DEG, 0.02, 1808.5,
                                           finer_step_deg=0.002, finer_from_pieces=1)
    assert pieces[3.0] > 1
    assert all(3.0 < x < 6.0 for x in breaks)


def test_cheapest_em_rule_picks_the_cheapest_that_passes():
    template = AnalyticTemplate(lambda em, phi, chi, psi: np.abs(em - 1807.0) + 1.0)
    em_fine = ch.fine_grid(1805.0, 1812.0, 0.01)
    phi_centres = 0.5 * (PHI_EDGES_DEG[:-1] + PHI_EDGES_DEG[1:])
    density_em = ch.density_along_em(template, NSIDE, [435], em_fine, phi_centres)
    rules = {
        "8 points": ([1805.0, 1812.0], 8),
        "2 points": ([1805.0, 1812.0], 2),
        "2 points, break 1807": ([1805.0, 1807.0, 1812.0], 2),
    }
    chosen = ch.cheapest_em_rule(template, NSIDE, density_em, 0.01, PHI_EDGES_DEG, rules)
    # 2 points (cost 2) fails at the kink; next by cost: the break rule (cost 4) passes before 8 points
    assert chosen[0] == "2 points, break 1807"
    assert chosen[1] == [1805.0, 1807.0, 1812.0] and chosen[2] == 2


def test_equator_points_search(constant_sky):
    settings, axes = constant_sky
    chosen, counts = ch.equator_points_search("no model file", settings, axes)
    assert chosen == 2
    assert set(counts) == {8, 2}


# ---------------------------------------------------------------------------
# 511 criterion: each rule vs the same rule doubled
# ---------------------------------------------------------------------------

def test_cheapest_phi_rule_doubling_constant():
    template = AnalyticTemplate(ones)
    n_points, breaks, pieces = ch.cheapest_phi_rule_doubling(template, NSIDE, [435], PHI_EDGES_DEG, 1808.5,
                                                             points_to_try=(2, 4))
    assert n_points == 2 and breaks == []


def test_doubling_is_blind_to_a_step():
    # Known limit of the 511 criterion: for a step at 4.36 deg, 2 and 4 points without breaks agree (both 4.5 deg
    # units) although both are 3 % below the exact integral (4.64): no break is asked for
    template = AnalyticTemplate(step_density)
    n_points, breaks, pieces = ch.cheapest_phi_rule_doubling(template, NSIDE, [435], PHI_EDGES_DEG, 1808.5,
                                                             points_to_try=(2, 4))
    assert n_points == 2 and breaks == []
    exact = np.deg2rad(4.36 - 3.0) * 1.0 + np.deg2rad(6.0 - 4.36) * 2.0
    value = ch.phi_integral(template, NSIDE, 435, 1808.5, 3.0, 6.0, breaks, n_points)
    assert 100 * (1 - value / exact) > 2.5


def test_doubling_is_blind_to_a_kink():
    # Known limit of the 511 criterion: with a kink at 1807 keV, 2 vs 4 points change by ~0.2 %, so "2 points"
    # passes, although its error vs the exact integral is ~1.6 % (test_check_em_rules_kink)
    template = AnalyticTemplate(lambda em, phi, chi, psi: np.abs(em - 1807.0) + 1.0)
    rules = {
        "2 points": ([1805.0, 1812.0], 2),
        "2 points, break 1807": ([1805.0, 1807.0, 1812.0], 2),
    }
    chosen = ch.cheapest_em_rule_doubling(template, NSIDE, [435], PHI_EDGES_DEG, rules)
    assert chosen[0] == "2 points"
    exact = (2.0**2 / 2 + 5.0**2 / 2) + 7.0
    value = ch.em_integral(template, NSIDE, 435, 45.0, [1805.0, 1812.0], 2)
    assert 100 * (1 - value / exact) > 1.0


def test_sky_searches_doubling(constant_sky):
    settings, axes = constant_sky
    chosen, counts = ch.polar_levels_search_doubling("no model file", settings, axes)
    assert chosen == (3, 5) and set(counts) == {(3, 5), (4, 6)}
    chosen, counts = ch.near_pole_levels_search_doubling("no model file", settings, axes)
    assert chosen == 2 and set(counts) == {2, 3}
    chosen, counts = ch.equator_points_search_doubling("no model file", settings, axes)
    assert chosen == 2 and set(counts) == {2, 4}


def test_ring_test_pixels_nside16():
    # rings 2-3 match the near-pole pixels used so far (first pixel and middle pixel of each ring)
    assert ch.ring_test_pixels(16, 2) == {"first": [4, 3060], "middle": [8, 3064], "last": [11, 3067]}
    assert ch.ring_test_pixels(16, 3)["first"] == [12, 3048]
    # pixel 3047 (worst chi = 0 pixel of 1173 part 01) is the last pixel of south ring 4
    assert ch.ring_test_pixels(16, 4)["last"][1] == 3047
    # the first and last pixels touch chi = 0, the middle one does not
    from src.nf_template.quadrature import touches_chi_zero
    for ring in (2, 3, 4, 5):
        pixels = ch.ring_test_pixels(16, ring)
        assert touches_chi_zero(16, pixels["first"], nest=False).all()
        assert touches_chi_zero(16, pixels["last"], nest=False).all()
        assert not touches_chi_zero(16, pixels["middle"], nest=False).any()


def test_seam_and_ring_searches(constant_sky):
    settings, axes = constant_sky
    # constant density: "off" already passes, so only the reference and "off" are computed
    chosen, passed, counts = ch.sky_option_search("no model file", settings, axes, [1440],
                                                  "seam_pixel_subpixel_level", (None, 3, 4))
    assert chosen is None and passed and set(counts) == {"reference", None}
    chosen, passed, counts = ch.sky_option_search("no model file", settings, axes, [1440],
                                                  "seam_pixel_subpixel_level", (None, 3, 4), limit_percent=-1.0)
    assert chosen is None and not passed and set(counts) == {"reference", None, 3, 4}
    # every ring is checked; none fails, so the template value (3) is kept
    pixels = {ring: ch.ring_test_pixels(16, ring)["middle"] for ring in (4, 5, 6)}
    rings, fix_passes, differences = ch.near_pole_rings_search("no model file", settings, axes, pixels)
    assert rings == 3 and fix_passes and set(differences) == {4, 5, 6}


def test_sky_option_search_skips_values_with_the_same_levels(constant_sky):
    settings, axes = constant_sky
    # pixel 4 (ring 2) touches chi = 0 and already gets the near-pole level 3: the option at 2 or 3 changes nothing
    calls = []
    original = ch._sky_counts
    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    ch._sky_counts = counting
    try:
        chosen, passed, counts = ch.sky_option_search("no model file", settings, axes, [4],
                                                      "seam_near_pole_subpixel_level", (None, 2, 3, 4),
                                                      limit_percent=-1.0, extra_settings={"seam_near_pole_rings": 5})
    finally:
        ch._sky_counts = original
    # computed: reference, off, 4 (levels 2 and 3 reuse "off")
    assert len(calls) == 3
    assert np.array_equal(counts[2], counts[None]) and np.array_equal(counts[3], counts[None])


def test_near_pole_rings_search_checks_every_ring(constant_sky, monkeypatch):
    settings, axes = constant_sky
    pixels = {ring: ch.ring_test_pixels(16, ring)["middle"] for ring in (4, 5, 6)}
    ring_of_pixel = {p: ring for ring, ps in pixels.items() for p in ps}
    original = ch._sky_counts
    # fake: ring 5 fails at k = 2 (1 % off), rings 4 and 6 pass; everything passes at k >= 3
    def fake(template, axes_, pixels_, subpixel_level, n_em, n_phi):
        counts = original(template, axes_, pixels_, subpixel_level, n_em, n_phi)
        if subpixel_level == 2 and ring_of_pixel[list(pixels_)[0]] == 5:
            return counts * 1.01
        return counts
    monkeypatch.setattr(ch, "_sky_counts", fake)
    rings, fix_passes, differences = ch.near_pole_rings_search("no model file", settings, axes, pixels)
    # ring 4 passes but ring 5 fails: rings up to 5 need the near-pole level
    assert rings == 5 and fix_passes and set(differences) == {4, 5, 6}
    # outermost ring failing: no answer
    rings, _, _ = ch.near_pole_rings_search("no model file", settings, axes, {4: pixels[4], 5: pixels[5]})
    assert rings is None
