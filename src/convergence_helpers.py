"""Helpers for the Gauss-Legendre convergence tests of the NF binned template, cheapest settings first.

The helpers of notebook 27 (1809 keV), with its globals turned into arguments, so every line
(1332, 1157, the 1173 review, ...) uses the same code; notebook 28 uses them to find the CHEAPEST
settings that converge. The decisions (special bins, Em kinks, which rule to keep) stay in the notebook.

Density used in the tests
-------------------------
``sky_level=None``: the density at the pixel centre (notebook 27).
``sky_level=k``: the density averaged over the 4**k sub-pixel centres of the pixel, i.e. the sky
points ``template.compute`` uses at sub-pixel level k for a normal pixel. Ripples that cancel in this
average do not ask for breaks (notebook 28).

511 criterion (notebook 28)
---------------------------
As for 511 (notebooks 09, 13) and 1173 (notebook 26): a setting passes if doubling it (points x 2,
or one sub-pixel level finer) changes the result by at most the limit. Functions ``*_doubling``.
No fine reference, so it is blind to a narrow peak that both rules miss.

Workflow per part with a fine reference (notebook 27 style)
-----------------------------------------------------------
1. Density map (no template integral):
   - Phi: ``density_along_phi``, then ``cheapest_phi_rule`` (for every number of points per piece,
     the fewest equal pieces per Phi bin; keeps the lowest total number of Phi points). Bins that need
     many pieces are re-checked against a finer reference (the 0.02 deg grid can be off by ~0.4 % on
     a narrow peak, notebook 27 Section 10).
   - Em: ``density_along_em``, then ``cheapest_em_rule`` (rules tried in order of cost, stops at the
     first that passes).
2. Template check on the test pixels: ``template.compute`` in the notebook (settings and everything
   doubled), then ``compare_settings_doubled``.
3. Sky regions the full-sky k = 2 vs 3 check skips (check_template_convergence_v3.py):
   ``polar_levels_search``, ``near_pole_levels_search``, ``equator_points_search``.

Conventions
-----------
Em in keV, Phi in deg, pixels in RING ordering. Differences in percent: 100 * (rule / reference - 1).
Bins with a reference below ``empty_fraction`` of the largest bin of that pixel are not tested.
"""

from functools import lru_cache

import healpy as hp
import numpy as np

from .nf_template import NFBinnedTemplate
from .nf_template.quadrature import binned_gl_nodes, gl_nodes, healpix_subpixel_nodes

# Pixels of rings 2-3 from each pole at NSIDE 16: first pixel of the ring (touches chi = 0) and one in the middle
NEAR_POLE_PIXELS_NSIDE16 = (4, 6, 12, 17, 3048, 3053, 3060, 3062)
# Polar pixels at NSIDE 16 (ring 1): north and south, both touch chi = 0
POLAR_PIXELS_NSIDE16 = (0, 3071)
# Equator pixel at NSIDE 16 (colatitude 90 deg, chi 90 deg)
EQUATOR_PIXEL_NSIDE16 = 1520
# Numbers of equal pieces per Phi bin tried by the break search (cost grows with the number)
PIECES_TO_TRY = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40, 60)


# ------------------------------------------------------------------ grids and density

def fine_grid(low, high, step):
    """Centres of the steps of width ``step`` between ``low`` and ``high``."""
    n_steps = round((high - low) / step)
    return low + step * (np.arange(n_steps) + 0.5)


@lru_cache(maxsize=None)
def pixel_directions(nside, pixel, sky_level):
    """Directions (colatitude psi, longitude chi [rad]) and normalised weights used for one pixel.

    sky_level None: the pixel centre (weight 1). sky_level k: the 4**k sub-pixel centres (equal weights).
    """
    if sky_level is None:
        psi, chi = hp.pix2ang(nside, pixel, nest=False)
        return np.array([psi]), np.array([chi]), np.array([1.0])
    psi, chi, weights = healpix_subpixel_nodes(nside, sky_level, [pixel], nest=False)
    return psi[0], chi[0], weights[0] / weights[0].sum()


def density_at_pixel(template, nside, pixel, em_kev, phi_deg, sky_level=None):
    """NF density for arrays of Em [keV] and Phi [deg] at one pixel: at its centre, or averaged over its sky points."""
    psi_dirs, chi_dirs, weights = pixel_directions(nside, int(pixel), sky_level)
    em_kev = np.asarray(em_kev, dtype=float)
    phi_rad = np.deg2rad(np.asarray(phi_deg, dtype=float))
    n_points = len(em_kev)
    n_dirs = len(weights)

    # every (Em, Phi) point at every direction: point i, direction j -> row i * n_dirs + j
    density = template._evaluate_density(
        np.repeat(em_kev, n_dirs),
        np.repeat(phi_rad, n_dirs),
        np.tile(chi_dirs, n_points),
        np.tile(psi_dirs, n_points),
    )
    return density.reshape(n_points, n_dirs) @ weights


def density_at_pixel_centre(template, nside, pixel, em_kev, phi_deg):
    """NF density at the centre of one pixel (same call as the template); notebook 27."""
    return density_at_pixel(template, nside, pixel, em_kev, phi_deg, sky_level=None)


def density_along_phi(template, nside, pixels, em_kev, phi_fine_deg, sky_level=None):
    """Density along Phi at one Em, per pixel: {pixel: array (n_phi_fine,)}."""
    em_values = np.full(len(phi_fine_deg), em_kev)
    density_phi = {}
    for pixel in pixels:
        density_phi[pixel] = density_at_pixel(template, nside, pixel, em_values, phi_fine_deg, sky_level)
    return density_phi


def density_along_em(template, nside, pixels, em_fine_kev, phi_centres_deg, sky_level=None):
    """Density along Em at every Phi bin centre, per pixel: {pixel: array (n_phi_bins, n_em_fine)}."""
    em_fine_kev = np.asarray(em_fine_kev, dtype=float)
    n_em = len(em_fine_kev)
    n_phi = len(phi_centres_deg)
    density_em = {}
    for pixel in pixels:
        # all Phi bin centres in one call: row b * n_em + i = Phi centre b, Em point i
        values = density_at_pixel(template, nside, pixel, np.tile(em_fine_kev, n_phi),
                                  np.repeat(np.asarray(phi_centres_deg, dtype=float), n_em), sky_level)
        density_em[pixel] = values.reshape(n_phi, n_em)
    return density_em


# ------------------------------------------------------------------ Gauss-Legendre integrals at one pixel

def phi_integral(template, nside, pixel, em_kev, phi_low_deg, phi_high_deg, breaks_deg, n_points, sky_level=None):
    """Gauss-Legendre integral over one Phi bin [rad], split at the breaks inside it (``binned_gl_nodes``)."""
    nodes_deg, weights_deg, _ = binned_gl_nodes([phi_low_deg, phi_high_deg], n_points, breaks_deg)
    density_nodes = density_at_pixel(template, nside, pixel, np.full(len(nodes_deg), em_kev), nodes_deg, sky_level)
    # the weights are in deg: convert the sum to rad
    return np.deg2rad(np.sum(weights_deg * density_nodes))


def em_integral(template, nside, pixel, phi_deg, em_pieces_kev, n_points, sky_level=None):
    """Gauss-Legendre integral over Em at one Phi, summed over the pieces between the edges and the breaks."""
    nodes_all = []
    weights_all = []
    for i in range(len(em_pieces_kev) - 1):
        nodes_kev, weights_kev = gl_nodes(em_pieces_kev[i], em_pieces_kev[i + 1], n_points)
        nodes_all.append(nodes_kev)
        weights_all.append(weights_kev)
    nodes_all = np.concatenate(nodes_all)
    weights_all = np.concatenate(weights_all)
    density_nodes = density_at_pixel(template, nside, pixel, nodes_all, np.full(len(nodes_all), phi_deg), sky_level)
    return np.sum(weights_all * density_nodes)


# ------------------------------------------------------------------ Phi breaks

def fine_phi_integrals(density_phi, phi_edges_deg, phi_step_deg):
    """Fine integral of every Phi bin [rad], per pixel: {pixel: array (n_phi_bins,)}.

    The fine grid must start at the first edge and every bin must hold the same number of steps.
    """
    n_phi_bins = len(phi_edges_deg) - 1
    integral_fine = {}
    for pixel, density in density_phi.items():
        points_per_bin = len(density) // n_phi_bins
        integral_fine[pixel] = np.zeros(n_phi_bins)
        for b in range(n_phi_bins):
            first = b * points_per_bin
            last = (b + 1) * points_per_bin
            integral_fine[pixel][b] = density[first:last].sum() * np.deg2rad(phi_step_deg)
    return integral_fine


def _pieces_for_bin(template, nside, pixels, em_kev, low, high, reference, largest_bin, n_phi_points,
                    pieces_to_try, limit_percent, empty_fraction, sky_level):
    """Fewest equal pieces of one Phi bin within the limit at every pixel (None if none passes)."""
    for n_pieces in pieces_to_try:
        breaks = np.linspace(low, high, n_pieces + 1)[1:-1]
        passes_all_pixels = True
        for pixel in pixels:
            if reference[pixel] < empty_fraction * largest_bin[pixel]:
                continue                                       # almost empty: not tested
            gauss = phi_integral(template, nside, pixel, em_kev, low, high, breaks, n_phi_points, sky_level)
            if abs(100 * (gauss / reference[pixel] - 1)) > limit_percent:
                passes_all_pixels = False
                break
        if passes_all_pixels:
            return n_pieces
    return None


def minimal_phi_breaks(template, nside, density_phi, phi_edges_deg, phi_step_deg, em_kev,
                       n_phi_points=4, pieces_to_try=PIECES_TO_TRY, limit_percent=0.5, empty_fraction=1e-3,
                       sky_level=None, finer_step_deg=None, finer_from_pieces=15, verbose=True, finer_cache=None):
    """Fewest equal pieces per Phi bin that pass the limit at all pixels (notebook 27, 5.11).

    With ``finer_step_deg`` (e.g. 0.002): a bin that needs ``finer_from_pieces`` pieces or more, or fails
    with every number, is searched again against a finer reference of that bin (``finer_phi_reference``).
    A bin that still fails gets no breaks: decide it in the notebook.
    ``finer_cache``: optional dict {lower bin edge: finer reference}, reused between calls (cheapest_phi_rule).

    Returns
    -------
    breaks : list of float
        Phi breaks [deg] of all bins, rounded to 0.01 deg.
    pieces : dict
        {lower bin edge [deg]: chosen number of pieces, or None if none passes}
    """
    integral_fine = fine_phi_integrals(density_phi, phi_edges_deg, phi_step_deg)
    pixels = list(density_phi)
    largest_bin = {pixel: integral_fine[pixel].max() for pixel in pixels}
    breaks_all = []
    pieces = {}

    for b in range(len(phi_edges_deg) - 1):
        low = float(phi_edges_deg[b])
        high = float(phi_edges_deg[b + 1])
        reference = {pixel: integral_fine[pixel][b] for pixel in pixels}
        chosen = _pieces_for_bin(template, nside, pixels, em_kev, low, high, reference, largest_bin,
                                 n_phi_points, pieces_to_try, limit_percent, empty_fraction, sky_level)
        finer = False

        # many pieces or none: the fine reference itself may be too coarse on a narrow peak
        if finer_step_deg is not None and (chosen is None or chosen >= finer_from_pieces):
            if finer_cache is not None and low in finer_cache:
                reference = finer_cache[low]
            else:
                reference = finer_phi_reference(template, nside, pixels, em_kev, low, high, finer_step_deg, sky_level)
                if finer_cache is not None:
                    finer_cache[low] = reference
            chosen = _pieces_for_bin(template, nside, pixels, em_kev, low, high, reference, largest_bin,
                                     n_phi_points, pieces_to_try, limit_percent, empty_fraction, sky_level)
            finer = True

        pieces[low] = chosen
        if chosen is not None:
            breaks_all.extend(np.round(np.linspace(low, high, chosen + 1)[1:-1], 2))
        if verbose and (chosen is None or chosen > 1):
            note = f" (vs the {finer_step_deg} deg reference)" if finer else ""
            if chosen is None:
                print("Phi", low, "-", high, "deg: fails even with", pieces_to_try[-1], "pieces" + note)
            else:
                print("Phi", low, "-", high, "deg:", chosen, "pieces" + note)

    if verbose:
        print(len(breaks_all), "breaks")
    return [float(x) for x in breaks_all], pieces


def cheapest_phi_rule(template, nside, density_phi, phi_edges_deg, phi_step_deg, em_kev,
                      points_to_try=(2, 3, 4, 5, 6), pieces_to_try=PIECES_TO_TRY, limit_percent=0.5,
                      empty_fraction=1e-3, sky_level=None, finer_step_deg=0.002, finer_from_pieces=15):
    """Cheapest Phi rule: for each number of points per piece, the minimal breaks; keep the lowest total cost.

    Cost = Phi points per (Em point, sky point) = points per piece x total number of pieces (60 bins).
    A number of points with a bin that fails even with the most pieces is not eligible.
    Prints one line per number of points.

    Returns (n_phi_points, breaks, pieces) of the cheapest eligible rule, or (None, None, results) if none
    is eligible; results = {n_points: (cost or None, breaks, pieces)}.
    """
    results = {}
    finer_cache = {}                                   # finer references, computed once per bin
    for n_points in points_to_try:
        breaks, pieces = minimal_phi_breaks(template, nside, density_phi, phi_edges_deg, phi_step_deg, em_kev,
                                            n_points, pieces_to_try, limit_percent, empty_fraction, sky_level,
                                            finer_step_deg, finer_from_pieces, verbose=False,
                                            finer_cache=finer_cache)
        failing = [low for low, n in pieces.items() if n is None]
        cost = None if failing else n_points * sum(pieces.values())
        results[n_points] = (cost, breaks, pieces)
        if cost is None:
            print(n_points, "points per piece: not eligible, failing bins (lower edge, deg):", failing)
        else:
            print(n_points, "points per piece:", len(breaks), "breaks, Phi points", cost)

    eligible = {n: r for n, r in results.items() if r[0] is not None}
    if not eligible:
        print("no eligible rule")
        return None, None, results
    best = min(eligible, key=lambda n: eligible[n][0])
    print("cheapest:", best, "points per piece,", len(eligible[best][1]), "breaks, Phi points", eligible[best][0])
    return best, eligible[best][1], eligible[best][2]


def replace_breaks_in_bin(breaks_deg, low_deg, high_deg, n_pieces):
    """Breaks with those inside (low, high) replaced by ``n_pieces`` equal pieces of that bin (sorted)."""
    outside = [x for x in breaks_deg if x <= low_deg or x >= high_deg]
    inside = np.round(np.linspace(low_deg, high_deg, n_pieces + 1)[1:-1], 2)
    return sorted(outside + [float(x) for x in inside])


def finer_phi_reference(template, nside, pixels, em_kev, low_deg, high_deg, step_deg=0.002, sky_level=None):
    """Fine integral of one Phi bin [rad] with a finer grid (default 0.002 deg), per pixel: {pixel: float}."""
    phi_finer_deg = fine_grid(low_deg, high_deg, step_deg)
    em_values = np.full(len(phi_finer_deg), em_kev)
    reference = {}
    for pixel in pixels:
        density = density_at_pixel(template, nside, pixel, em_values, phi_finer_deg, sky_level)
        reference[pixel] = density.sum() * np.deg2rad(step_deg)
    return reference


def compare_phi_rules(template, nside, reference, em_kev, low_deg, high_deg, rules, n_phi_points=4, sky_level=None):
    """Difference [%] of Phi break rules vs a reference, for one Phi bin; prints per pixel.

    rules : {name: breaks [deg]}; reference : {pixel: integral [rad]} (e.g. ``finer_phi_reference``).
    Returns {name: largest |difference| over the pixels}.
    """
    largest = {name: 0.0 for name in rules}
    for pixel, value in reference.items():
        print("pixel", pixel)
        for name, breaks in rules.items():
            gauss = phi_integral(template, nside, pixel, em_kev, low_deg, high_deg, breaks, n_phi_points, sky_level)
            difference = 100 * (gauss / value - 1)
            largest[name] = max(largest[name], abs(difference))
            print("  ", name, ":", round(difference, 3), "%")
    return largest


# ------------------------------------------------------------------ Em rule

def em_rule_cost(pieces, n_points):
    """Total Em points of a rule (its cost): (number of pieces) x points per piece."""
    return (len(pieces) - 1) * n_points


def check_em_rules(template, nside, density_em, em_step_kev, phi_edges_deg, rules,
                   limit_percent=0.5, empty_fraction=1e-3, sky_level=None):
    """Em rules vs the fine Em integral at every Phi bin centre of each pixel (notebook 27, 10.4).

    rules : {name: (Em pieces [keV] = bin edges with the breaks in between, points per piece)}.
    Prints, per rule, the largest difference at each pixel and the Phi bins above the limit at any pixel.

    Returns {name: largest |difference| over pixels and Phi bins}.
    """
    phi_edges_deg = np.asarray(phi_edges_deg, dtype=float)
    phi_centres_deg = 0.5 * (phi_edges_deg[:-1] + phi_edges_deg[1:])
    largest = {}

    for name, (pieces, n_points) in rules.items():
        print(name, "| Em points:", em_rule_cost(pieces, n_points))
        failing_bins = set()
        largest[name] = 0.0

        for pixel, density in density_em.items():
            fine_all = density.sum(axis=1) * em_step_kev
            not_empty = fine_all > empty_fraction * fine_all.max()

            difference = np.zeros(len(phi_centres_deg))
            for b, phi in enumerate(phi_centres_deg):
                gauss = em_integral(template, nside, pixel, phi, pieces, n_points, sky_level)
                difference[b] = 100 * (gauss / fine_all[b] - 1)
                if abs(difference[b]) > limit_percent and not_empty[b]:
                    failing_bins.add(float(phi_edges_deg[b]))

            largest_pixel = np.abs(difference[not_empty]).max()
            largest[name] = max(largest[name], largest_pixel)
            print("   pixel", pixel, ":", round(largest_pixel, 3), "%")

        print("   Phi bins above", limit_percent, "% (lower edge, deg):", sorted(failing_bins))
    return largest


def cheapest_em_rule(template, nside, density_em, em_step_kev, phi_edges_deg, rules,
                     limit_percent=0.5, empty_fraction=1e-3, sky_level=None):
    """Em rules tried in order of cost (total Em points; ties in the given order); stops at the first that passes.

    Returns (name, pieces, points per piece) of the cheapest rule that passes, or None if none passes.
    """
    order = sorted(rules, key=lambda name: em_rule_cost(*rules[name]))
    for name in order:
        largest = check_em_rules(template, nside, density_em, em_step_kev, phi_edges_deg, {name: rules[name]},
                                 limit_percent, empty_fraction, sky_level)
        if largest[name] <= limit_percent:
            print("cheapest:", name)
            return name, list(rules[name][0]), rules[name][1]
    print("no rule passes")
    return None


# ------------------------------------------------------------------ 511 criterion: each rule vs the same rule doubled

def _phi_bin_values(template, nside, pixels, em_kev, phi_edges_deg, breaks_by_bin, n_points, sky_level):
    """Gauss-Legendre integral of every Phi bin, per pixel: {pixel: array (n_phi_bins,)}; breaks_by_bin[b] = breaks."""
    values = {}
    for pixel in pixels:
        values[pixel] = np.array([
            phi_integral(template, nside, pixel, em_kev, phi_edges_deg[b], phi_edges_deg[b + 1],
                         breaks_by_bin[b], n_points, sky_level)
            for b in range(len(phi_edges_deg) - 1)])
    return values


def cheapest_phi_rule_doubling(template, nside, pixels, phi_edges_deg, em_kev, points_to_try=(2, 3, 4, 5, 6),
                               pieces_to_try=PIECES_TO_TRY, limit_percent=0.5, empty_fraction=1e-3, sky_level=None):
    """Cheapest Phi rule with the 511 criterion: a rule passes a bin if doubling its points changes the bin
    by at most the limit at every pixel (no fine reference).

    For each number of points per piece n: per bin, the fewest equal pieces p (from ``pieces_to_try``) with
    |GL(n, p) / GL(2n, p) - 1| <= limit. Cost = n x total pieces. Keeps the lowest cost.
    Bins below ``empty_fraction`` of the largest bin of a pixel are not tested.

    Returns (n_phi_points, breaks, pieces) of the cheapest eligible rule, or (None, None, results).
    """
    n_bins = len(phi_edges_deg) - 1
    pixels = list(pixels)

    # size of every bin (one piece, 8 points): decides which bins are almost empty
    size = _phi_bin_values(template, nside, pixels, em_kev, phi_edges_deg, [[]] * n_bins, 8, sky_level)
    tested = {pixel: size[pixel] >= empty_fraction * size[pixel].max() for pixel in pixels}

    results = {}
    for n_points in points_to_try:
        pieces = {}
        for b in range(n_bins):
            low = float(phi_edges_deg[b])
            high = float(phi_edges_deg[b + 1])
            pieces[low] = None
            for n_pieces in pieces_to_try:
                breaks = np.linspace(low, high, n_pieces + 1)[1:-1]
                passes_all_pixels = True
                for pixel in pixels:
                    if not tested[pixel][b]:
                        continue
                    rule = phi_integral(template, nside, pixel, em_kev, low, high, breaks, n_points, sky_level)
                    doubled = phi_integral(template, nside, pixel, em_kev, low, high, breaks, 2 * n_points, sky_level)
                    if abs(100 * (rule / doubled - 1)) > limit_percent:
                        passes_all_pixels = False
                        break
                if passes_all_pixels:
                    pieces[low] = n_pieces
                    break

        failing = [low for low, n in pieces.items() if n is None]
        breaks_all = []
        for b in range(n_bins):
            n_pieces = pieces[float(phi_edges_deg[b])]
            if n_pieces is not None:
                breaks_all.extend(np.round(np.linspace(phi_edges_deg[b], phi_edges_deg[b + 1],
                                                       n_pieces + 1)[1:-1], 2))
        breaks_all = [float(x) for x in breaks_all]
        cost = None if failing else n_points * sum(pieces.values())
        results[n_points] = (cost, breaks_all, pieces)
        if cost is None:
            print(n_points, "points per piece: not eligible, failing bins (lower edge, deg):", failing)
        else:
            print(n_points, "points per piece:", len(breaks_all), "breaks, Phi points", cost)

    eligible = {n: r for n, r in results.items() if r[0] is not None}
    if not eligible:
        print("no eligible rule")
        return None, None, results
    best = min(eligible, key=lambda n: eligible[n][0])
    print("cheapest:", best, "points per piece,", len(eligible[best][1]), "breaks, Phi points", eligible[best][0])
    return best, eligible[best][1], eligible[best][2]


def cheapest_em_rule_doubling(template, nside, pixels, phi_edges_deg, rules, limit_percent=0.5,
                              empty_fraction=1e-3, sky_level=None):
    """Cheapest Em rule with the 511 criterion: rules in order of cost (total Em points); a rule passes if doubling
    its points per piece changes the Em integral by at most the limit at every Phi bin centre and pixel.

    rules : {name: (Em pieces [keV], points per piece)}. Prints the largest change of every rule tried.
    Returns (name, pieces, points per piece) of the first that passes, or None.
    """
    phi_edges_deg = np.asarray(phi_edges_deg, dtype=float)
    phi_centres_deg = 0.5 * (phi_edges_deg[:-1] + phi_edges_deg[1:])
    order = sorted(rules, key=lambda name: em_rule_cost(*rules[name]))

    for name in order:
        pieces, n_points = rules[name]
        largest = 0.0
        failing_bins = set()
        for pixel in pixels:
            doubled = np.array([em_integral(template, nside, pixel, phi, pieces, 2 * n_points, sky_level)
                                for phi in phi_centres_deg])
            rule = np.array([em_integral(template, nside, pixel, phi, pieces, n_points, sky_level)
                             for phi in phi_centres_deg])
            tested = doubled >= empty_fraction * doubled.max()
            change = np.abs(100 * (rule / doubled - 1))
            largest = max(largest, change[tested].max())
            failing_bins.update(float(x) for x in phi_edges_deg[:-1][tested & (change > limit_percent)])
        print(name, "| Em points:", em_rule_cost(pieces, n_points), "| largest change vs doubled:",
              round(largest, 3), "% | failing Phi bins:", sorted(failing_bins))
        if largest <= limit_percent:
            print("cheapest:", name)
            return name, list(pieces), n_points
    print("no rule passes")
    return None


# ------------------------------------------------------------------ template check: settings vs doubled

def compare_settings_doubled(counts_settings, counts_doubled, pixels, phi_edges_deg,
                             limit_percent=0.5, min_counts=0.01, labels=("settings", "doubled")):
    """Settings vs everything doubled: per pixel (sum over Phi), then per Phi bin (sum over pixels).

    counts_* : expected counts of one Em bin, shape (n_phi_bins, n_pixels) (model_counts * P[0]).
    Phi bins with fewer than ``min_counts`` doubled counts are not printed.
    ``labels``: names of the two runs in the printout (e.g. ("k = 1", "k = 3")).
    Returns (largest |difference| per pixel, list of failing Phi bins (lower edge [deg])).
    """
    counts_settings_pixel = counts_settings.sum(axis=0)
    counts_doubled_pixel = counts_doubled.sum(axis=0)
    largest_pixel = 0.0
    for i, pixel in enumerate(pixels):
        difference = 100 * (counts_settings_pixel[i] / counts_doubled_pixel[i] - 1)
        largest_pixel = max(largest_pixel, abs(difference))
        print("pixel", pixel,
              f"| {labels[0]}:", round(counts_settings_pixel[i], 4),
              f"| {labels[1]}:", round(counts_doubled_pixel[i], 4),
              "| difference:", round(difference, 3), "%")

    counts_settings_phi = counts_settings.sum(axis=1)
    counts_doubled_phi = counts_doubled.sum(axis=1)
    failing_bins = []
    print("Phi bins above", limit_percent, "%:")
    for b in range(len(phi_edges_deg) - 1):
        difference = 100 * (counts_settings_phi[b] / counts_doubled_phi[b] - 1)
        if abs(difference) > limit_percent and counts_doubled_phi[b] >= min_counts:
            failing_bins.append(float(phi_edges_deg[b]))
            print("  Phi", phi_edges_deg[b], "-", phi_edges_deg[b + 1], "deg",
                  f"| {labels[0]}:", round(counts_settings_phi[b], 4),
                  f"| {labels[1]}:", round(counts_doubled_phi[b], 4),
                  "| difference:", round(difference, 3), "%")
    return largest_pixel, failing_bins


# ------------------------------------------------------------------ sky regions the full-sky check skips

def _sky_counts(template, axes, pixels, subpixel_level, n_em, n_phi):
    """Counts per pixel (summed over Em and Phi) with the cheap Em/Phi rule (no breaks)."""
    P = template.compute(
        axes,
        list(pixels),
        subpixel_level=subpixel_level,
        n_em_per_bin=n_em,
        n_phi_per_bin=n_phi,
        em_breaks_kev=[],
        phi_breaks_deg=[],
    )
    return template.model_counts * P.sum(axis=(0, 1))


def polar_levels_search(model_path, template_settings, axes, pixels=POLAR_PIXELS_NSIDE16,
                        levels_to_try=((3, 5), (4, 6), (5, 7)), reference_levels=(6, 8),
                        limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest (polar_subpixel_level, pole_subpixel_level) within the limit at all polar pixels (nb 27, 12.2).

    First the reference, then ``levels_to_try`` in order; stops at the first that passes (the higher ones
    are not computed). Cheap Em/Phi rule (no breaks): only the sky points differ.
    Prints every computed setting vs the reference.

    Returns (chosen levels or None, {levels: counts per pixel}).
    """
    def counts_at(levels):
        settings = dict(template_settings)
        settings["polar_subpixel_level"] = levels[0]
        settings["pole_subpixel_level"] = levels[1]
        template = NFBinnedTemplate(model_path, **settings)
        # subpixel_level is not used for polar pixels (they use the levels of the template)
        return _sky_counts(template, axes, pixels, 2, n_em, n_phi)

    counts = {tuple(reference_levels): counts_at(reference_levels)}
    print("reference", reference_levels, ":", np.round(counts[tuple(reference_levels)], 4))
    chosen = None
    for levels in levels_to_try:
        counts[tuple(levels)] = counts_at(levels)
        difference = 100 * (counts[tuple(levels)] / counts[tuple(reference_levels)] - 1)
        print("  ", levels, "| difference per pixel", list(pixels), ":", np.round(difference, 3), "%")
        if np.all(np.abs(difference) <= limit_percent):
            chosen = tuple(levels)
            break
    print("chosen:", chosen)
    return chosen, counts


def near_pole_levels_search(model_path, template_settings, axes, pixels=NEAR_POLE_PIXELS_NSIDE16,
                            levels_to_try=(2, 3), subpixel_level=2, reference_k=5,
                            limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest near_pole_subpixel_level within the limit at all near-pole pixels.

    A near-pole pixel gets level max(k, near_pole_subpixel_level). Reference: requested k = ``reference_k``.
    Tries ``levels_to_try`` in order at k = ``subpixel_level``; stops at the first that passes.

    Returns (chosen level or None, {level or "reference": counts per pixel}).
    """
    reference_template = NFBinnedTemplate(model_path, **template_settings)
    counts = {"reference": _sky_counts(reference_template, axes, pixels, reference_k, n_em, n_phi)}
    print("reference k =", reference_k, ":", np.round(counts["reference"], 4))
    chosen = None
    for level in levels_to_try:
        settings = dict(template_settings)
        settings["near_pole_subpixel_level"] = level
        template = NFBinnedTemplate(model_path, **settings)
        counts[level] = _sky_counts(template, axes, pixels, subpixel_level, n_em, n_phi)
        difference = 100 * (counts[level] / counts["reference"] - 1)
        print("  level", level, "| difference per pixel", list(pixels), ":", np.round(difference, 3), "%")
        if np.all(np.abs(difference) <= limit_percent):
            chosen = level
            break
    print("chosen:", chosen)
    return chosen, counts


def polar_levels_search_doubling(model_path, template_settings, axes, pixels=POLAR_PIXELS_NSIDE16,
                                 levels_to_try=((3, 5), (4, 6), (5, 7)), limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest polar levels with the 511 criterion: each (polar, pole) setting vs one level finer (+1, +1);
    tried in order, stops at the first that passes at all polar pixels. Returns (chosen or None, {levels: counts})."""
    def counts_at(levels):
        settings = dict(template_settings)
        settings["polar_subpixel_level"] = levels[0]
        settings["pole_subpixel_level"] = levels[1]
        template = NFBinnedTemplate(model_path, **settings)
        # subpixel_level is not used for polar pixels (they use the levels of the template)
        return _sky_counts(template, axes, pixels, 2, n_em, n_phi)

    counts = {}
    chosen = None
    for levels in levels_to_try:
        finer = (levels[0] + 1, levels[1] + 1)
        for key in (tuple(levels), finer):
            if key not in counts:
                counts[key] = counts_at(key)
        change = 100 * (counts[tuple(levels)] / counts[finer] - 1)
        print("  ", tuple(levels), "vs", finer, "| change per pixel", list(pixels), ":", np.round(change, 3), "%")
        if np.all(np.abs(change) <= limit_percent):
            chosen = tuple(levels)
            break
    print("chosen:", chosen)
    return chosen, counts


def near_pole_levels_search_doubling(model_path, template_settings, axes, pixels=NEAR_POLE_PIXELS_NSIDE16,
                                     levels_to_try=(2, 3), subpixel_level=2, limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest near_pole_subpixel_level with the 511 criterion: each level vs one level finer, at k = subpixel_level.
    Stops at the first that passes at all near-pole pixels. Returns (chosen or None, {level: counts})."""
    def counts_at(level):
        settings = dict(template_settings)
        settings["near_pole_subpixel_level"] = level
        template = NFBinnedTemplate(model_path, **settings)
        return _sky_counts(template, axes, pixels, subpixel_level, n_em, n_phi)

    counts = {}
    chosen = None
    for level in levels_to_try:
        for key in (level, level + 1):
            if key not in counts:
                counts[key] = counts_at(key)
        change = 100 * (counts[level] / counts[level + 1] - 1)
        print("  level", level, "vs", level + 1, "| change per pixel", list(pixels), ":", np.round(change, 3), "%")
        if np.all(np.abs(change) <= limit_percent):
            chosen = level
            break
    print("chosen:", chosen)
    return chosen, counts


def equator_points_search_doubling(model_path, template_settings, axes, pixel=EQUATOR_PIXEL_NSIDE16,
                                   points_to_try=(2, 3, 4), limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest equator_points with the 511 criterion: each number of points vs twice as many.
    Returns (chosen or None, {points: counts})."""
    def counts_at(n_points):
        settings = dict(template_settings)
        settings["equator_points"] = n_points
        template = NFBinnedTemplate(model_path, **settings)
        # subpixel_level is not used for the equator ring when the option is on (psi grid)
        return float(_sky_counts(template, axes, [pixel], 2, n_em, n_phi)[0])

    counts = {}
    chosen = None
    for n_points in points_to_try:
        for key in (n_points, 2 * n_points):
            if key not in counts:
                counts[key] = counts_at(key)
        change = 100 * (counts[n_points] / counts[2 * n_points] - 1)
        print("  ", n_points, "vs", 2 * n_points, "points:", round(change, 3), "%")
        if abs(change) <= limit_percent:
            chosen = n_points
            break
    print("chosen:", chosen)
    return chosen, counts


def ring_test_pixels(nside, ring):
    """Test pixels of one ring from each pole (RING ordering): "first", "middle", "last", each [north, south].

    The first and last pixels of a polar-cap ring touch chi = 0 (from either side); the middle one lies at
    chi ~ 180 deg, away from it. Valid for rings 1 ... nside (polar caps).
    """
    npix = 12 * nside**2
    first_north = 2 * ring * (ring - 1)                   # first pixel of ring `ring` from the north pole
    first_south = npix - 2 * ring * (ring + 1)            # first pixel of ring `ring` from the south pole
    n_in_ring = 4 * ring
    return {"first": [first_north, first_south],
            "middle": [first_north + n_in_ring // 2, first_south + n_in_ring // 2],
            "last": [first_north + n_in_ring - 1, first_south + n_in_ring - 1]}


def _sky_levels(template, axes, pixels, subpixel_level):
    """Sub-pixel level each pixel gets in ``template`` at the requested k (no density evaluation)."""
    psichi = axes["PsiChi"]
    return template.subpixel_levels(psichi.nside, list(pixels), psichi.scheme == "nested", subpixel_level)


def sky_option_search(model_path, template_settings, axes, pixels, key, values_to_try, reference_value=5,
                      subpixel_level=2, limit_percent=0.5, extra_settings=None, n_em=2, n_phi=1):
    """Cheapest value of an integer sky-level option ``key`` against a fine reference (nb 28, Section 6).

    For seam_pixel_subpixel_level (pixels touching chi = 0) or seam_near_pole_subpixel_level. A pixel the option
    applies to gets level max(k, value), so ``reference_value`` = 5 is the k = 5 reference of notebook 26 for
    those pixels. ``values_to_try`` in order of cost; None = option off. ``extra_settings`` are added to every
    run (e.g. {"seam_near_pole_rings": 5}). Stops at the first value that passes at all pixels.
    A value that gives every pixel the same level as a value already computed is not computed again (no density
    evaluation; e.g. level 3 when the pixels already get 3 from other settings).

    Returns (chosen, passed, {value or "reference": counts per pixel}); chosen is None when nothing passes or
    when "off" passes, so use ``passed`` to tell them apart.
    """
    def template_at(value):
        settings = dict(template_settings)
        settings.update(extra_settings or {})
        settings[key] = value
        return NFBinnedTemplate(model_path, **settings)

    reference_template = template_at(reference_value)
    counts = {"reference": _sky_counts(reference_template, axes, pixels, subpixel_level, n_em, n_phi)}
    print("reference", key, "=", reference_value, ":", np.round(counts["reference"], 4))
    computed_levels = []                                  # (levels per pixel, value) already computed
    for value in values_to_try:
        template = template_at(value)
        levels = _sky_levels(template, axes, pixels, subpixel_level)
        same = [done for levels_done, done in computed_levels if np.array_equal(levels_done, levels)]
        if same:
            counts[value] = counts[same[0]]
            print("  ", key, "=", value, "| same sky levels as", key, "=", same[0], ": not computed again")
            continue
        computed_levels.append((levels, value))
        counts[value] = _sky_counts(template, axes, pixels, subpixel_level, n_em, n_phi)
        difference = 100 * (counts[value] / counts["reference"] - 1)
        print("  ", key, "=", value, "| difference per pixel", list(pixels), ":", np.round(difference, 3), "%")
        if np.all(np.abs(difference) <= limit_percent):
            print("chosen:", value)
            return value, True, counts
    print("chosen: none passes")
    return None, False, counts


def near_pole_rings_search(model_path, template_settings, axes, pixels_per_ring, subpixel_level=2,
                           reference_k=5, fix_level=None, limit_percent=0.5, n_em=2, n_phi=1):
    """How many rings from each pole need the near-pole level (``near_pole_rings``), against the k = 5 reference.

    ``pixels_per_ring``: {ring: pixels}, pixels away from chi = 0. EVERY ring is checked (k vs the reference):
    a ring that passes does not mean the rings farther out pass (nb 28, part 01: ring 5 worse than ring 4).
    A ring that fails is checked again at ``fix_level`` (default: the template's near_pole_subpixel_level),
    the level it gets if near_pole_rings covers it.
    near_pole_rings = the outermost failing ring (at least the template value).

    Returns (near_pole_rings, or None if the outermost ring checked fails (check rings farther out),
    fix_passes, {ring: difference per pixel at k}); fix_passes is False if a failing ring also fails at
    ``fix_level`` (then the level must be raised).
    """
    if fix_level is None:
        fix_level = template_settings["near_pole_subpixel_level"]
    template = NFBinnedTemplate(model_path, **template_settings)
    differences = {}
    failing_rings = []
    fix_passes = True
    for ring, pixels in pixels_per_ring.items():
        reference = _sky_counts(template, axes, pixels, reference_k, n_em, n_phi)
        at_k = _sky_counts(template, axes, pixels, subpixel_level, n_em, n_phi)
        differences[ring] = 100 * (at_k / reference - 1)
        print("  ring", ring, "pixels", list(pixels), "| k =", subpixel_level, "vs k =", reference_k, ":",
              np.round(differences[ring], 3), "%")
        if np.all(np.abs(differences[ring]) <= limit_percent):
            continue
        failing_rings.append(ring)
        at_fix = _sky_counts(template, axes, pixels, max(subpixel_level, fix_level), n_em, n_phi)
        difference_fix = 100 * (at_fix / reference - 1)
        print("     at near-pole level", fix_level, ":", np.round(difference_fix, 3), "%")
        if not np.all(np.abs(difference_fix) <= limit_percent):
            fix_passes = False
    if failing_rings and failing_rings[-1] == max(pixels_per_ring):
        print("near_pole_rings: none (the outermost ring checked fails: check rings farther out)",
              "| fix level", fix_level, "passes:", fix_passes)
        return None, fix_passes, differences
    chosen = max([template_settings.get("near_pole_rings", 0)] + failing_rings)
    print("near_pole_rings:", chosen, "| failing rings:", failing_rings, "| fix level", fix_level,
          "passes:", fix_passes)
    return chosen, fix_passes, differences


def equator_points_comparison(model_path, template_settings, axes, pixel=EQUATOR_PIXEL_NSIDE16,
                              points=(4, 8), n_em=2, n_phi=1):
    """Equator ring (psi grid): counts in one equator pixel for each number of equator points.

    Prints the counts and each setting vs the last (finest) one. Returns {points: counts}.
    """
    counts = {}
    for n_points in points:
        settings = dict(template_settings)
        settings["equator_points"] = n_points
        template = NFBinnedTemplate(model_path, **settings)
        # subpixel_level is not used for the equator ring when the option is on (psi grid)
        counts[n_points] = float(_sky_counts(template, axes, [pixel], 2, n_em, n_phi)[0])
    reference = counts[points[-1]]
    for n_points in points:
        print("equator_points", n_points, "| counts:", round(counts[n_points], 4),
              "| vs", points[-1], ":", round(100 * (counts[n_points] / reference - 1), 3), "%")
    return counts


def equator_points_search(model_path, template_settings, axes, pixel=EQUATOR_PIXEL_NSIDE16,
                          points_to_try=(2, 3, 4), reference_points=8, limit_percent=0.5, n_em=2, n_phi=1):
    """Cheapest equator_points within the limit vs ``reference_points``; stops at the first that passes.

    Returns (chosen points or None, {points: counts}).
    """
    def counts_at(n_points):
        settings = dict(template_settings)
        settings["equator_points"] = n_points
        template = NFBinnedTemplate(model_path, **settings)
        # subpixel_level is not used for the equator ring when the option is on (psi grid)
        return float(_sky_counts(template, axes, [pixel], 2, n_em, n_phi)[0])

    counts = {reference_points: counts_at(reference_points)}
    print("reference", reference_points, "points:", round(counts[reference_points], 4))
    chosen = None
    for n_points in points_to_try:
        counts[n_points] = counts_at(n_points)
        difference = 100 * (counts[n_points] / counts[reference_points] - 1)
        print("  ", n_points, "points:", round(difference, 3), "%")
        if abs(difference) <= limit_percent:
            chosen = n_points
            break
    print("chosen:", chosen)
    return chosen, counts
