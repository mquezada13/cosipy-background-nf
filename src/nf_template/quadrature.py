"""Integration nodes and weights of the binned NF template.

Pure geometry: nothing in this module depends on the NF model. Each function
returns nodes (where the density is evaluated) and weights (the dEm, dphi or
dOmega of the integral), so that

    integral of f over a bin  ~=  sum over nodes of  f(node) * weight

Em and Phi
    Gauss-Legendre nodes in every bin (``binned_gl_nodes``) and the matrix that
    adds weighted node values into bins (``node_to_bin_matrix``). Optionally,
    Phi breaks that follow Compton curves of fixed E1 or E2 (``compton_phi_gl_nodes``),
    with Em breaks where those curves cross a Phi bin edge (``compton_em_breaks``).
Sky (PsiChi)
    Centres and areas of HEALPix sub-pixels (``healpix_subpixel_nodes``), with
    an extra refinement close to the poles (``polar_pixel_nodes``) and, as an
    option, a grid cut at colatitude 90 deg for the equator ring (``equator_pixel_nodes``).
"""

import numpy as np
from numpy.typing import ArrayLike
import healpy as hp

# ---------------------------------------------------------------------------
# Em and Phi: Gauss-Legendre nodes per bin
# ---------------------------------------------------------------------------


def gl_nodes(
        a: float, 
        b: float, 
        n: int
        ) -> tuple[np.ndarray, np.ndarray]:
    """
    Gauss-Legendre nodes and weights on one interval [a, b].

    Parameters
    ----------
    a, b : float
        Interval limits.
    n : int
        Number of nodes.

    Returns
    -------
    nodes, weights : np.ndarray (n,)
        Node positions and weights; the weights sum to b - a.
    """
    x, w = np.polynomial.legendre.leggauss(n)     # standard nodes and weights on [-1, 1]
    # Map [-1, 1] linearly onto [a, b]
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def binned_gl_nodes(
        edges: ArrayLike, 
        n_per_bin: int,
        breaks: ArrayLike = ()
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gauss-Legendre nodes for every bin; bins are split at break points.

    A bin with break points inside is cut into pieces, and each piece gets its
    own ``n_per_bin`` nodes (useful where the density has a kink or a line).

    Parameters
    ----------
    edges : array_like (n_bins + 1,)
        Bin edges.
    n_per_bin : int
        Nodes per bin (per piece, if the bin is split).
    breaks : array_like, optional
        Break points, in the unit of ``edges``.

    Returns
    -------
    nodes, weights : np.ndarray (n_nodes,)
        Node positions and weights, in the unit of ``edges``.
    bin_index : np.ndarray of int (n_nodes,)
        Bin of each node.
    """
    edges = np.asarray(edges, dtype=np.float64)
    breaks = np.unique(np.asarray(breaks, dtype=np.float64))

    nodes, weights, bin_index = [], [], []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        # Split the bin at the break points inside it, then GL nodes in each piece
        inside = breaks[(breaks > lo) & (breaks < hi)]
        pieces = np.concatenate([[lo], inside, [hi]])
        for a, b in zip(pieces[:-1], pieces[1:]):
            x, w = gl_nodes(a, b, n_per_bin)
            nodes.append(x)
            weights.append(w)
            bin_index.append(np.full(n_per_bin, i))

    return np.concatenate(nodes), np.concatenate(weights), np.concatenate(bin_index)


def node_to_bin_matrix(
        weights: np.ndarray, 
        bin_index: np.ndarray, 
        n_bins: int
        ) -> np.ndarray:
    """
    Matrix that adds weighted node values into bins.

    ``matrix @ values`` gives, for every bin, the sum of ``weight * value``
    over the nodes of that bin, i.e. the integral over the bin.

    Returns
    -------
    np.ndarray (n_bins, n_nodes)
        Row = bin, column = node, value = the node's weight (0 if the node is
        in another bin).
    """
    matrix = np.zeros((n_bins, len(weights)))
    matrix[bin_index, np.arange(len(weights))] = weights
    return matrix


def as_breaks(
        breaks: ArrayLike | None
        ) -> np.ndarray:
    """
    Break points as a 1D float array (None = no break points).
    """
    return np.atleast_1d(np.asarray([] if breaks is None else breaks, dtype=np.float64))


# ---------------------------------------------------------------------------
# Phi breaks that move with Em: Compton curves of fixed E1 (first interaction)
# or fixed E2 (absorbed photon), with Em = E1 + E2
# ---------------------------------------------------------------------------

ME_C2_KEV = 510.99895                            # electron rest energy [keV]


def compton_phi_rad(
        em_kev: ArrayLike,
        e1_kev: ArrayLike
        ) -> np.ndarray:
    """
    Compton angle of a fully absorbed photon with first-interaction energy E1.

        cos phi = 1 - m_e c^2 * (1 / (Em - E1) - 1 / Em)

    The NF density has edges along these curves (notebook 12, Sections 1.5-1.7).

    Parameters
    ----------
    em_kev, e1_kev : array_like
        Measured energy Em and energy deposited in the first interaction E1 [keV] (broadcast).

    Returns
    -------
    np.ndarray
        phi [rad]; NaN where the curve does not exist (Em <= E1, or cos phi < -1).
    """
    em = np.asarray(em_kev, dtype=np.float64)
    e1 = np.asarray(e1_kev, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_phi = 1 - ME_C2_KEV * (1 / (em - e1) - 1 / em)
        return np.where((em > e1) & (cos_phi >= -1), np.arccos(np.clip(cos_phi, -1, 1)), np.nan)


def compton_em_kev(
        phi_rad: ArrayLike,
        e1_kev: ArrayLike
        ) -> np.ndarray:
    """
    Em at which the Compton curve of E1 reaches phi (inverse of ``compton_phi_rad`` in Em).

    From 1 / (Em - E1) - 1 / Em = k with k = (1 - cos phi) / m_e c^2:
    Em = (E1 + sqrt(E1**2 + 4 E1 / k)) / 2.

    Returns
    -------
    np.ndarray
        Em [keV] (broadcast of the inputs); inf at phi = 0.
    """
    k = (1 - np.cos(np.asarray(phi_rad, dtype=np.float64))) / ME_C2_KEV
    e1 = np.asarray(e1_kev, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return 0.5 * (e1 + np.sqrt(e1**2 + 4 * e1 / k))


def compton_phi_e2_rad(
        em_kev: ArrayLike,
        e2_kev: ArrayLike
        ) -> np.ndarray:
    """
    Compton angle of a fully absorbed photon whose absorbed (second) energy is E2.

        cos phi = 1 - m_e c^2 * (1 / E2 - 1 / Em)

    Same formula as ``compton_phi_rad`` with E1 = Em - E2. At fixed E2, phi grows
    with Em (towards arccos(1 - m_e c^2 / E2)); at fixed E1 it falls. The NF density
    has a narrow peak along E2 = 511 keV above ~1.6 MeV (notebook 12, Section 1.12).

    Returns
    -------
    np.ndarray
        phi [rad]; NaN where the curve does not exist (Em <= E2, or cos phi < -1).
    """
    em = np.asarray(em_kev, dtype=np.float64)
    e2 = np.asarray(e2_kev, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_phi = 1 - ME_C2_KEV * (1 / e2 - 1 / em)
        return np.where((em > e2) & (cos_phi >= -1), np.arccos(np.clip(cos_phi, -1, 1)), np.nan)


def compton_em_e2_kev(
        phi_rad: ArrayLike,
        e2_kev: ArrayLike
        ) -> np.ndarray:
    """
    Em at which the Compton curve of E2 reaches phi (inverse of ``compton_phi_e2_rad`` in Em).

    From 1 / E2 - 1 / Em = k with k = (1 - cos phi) / m_e c^2: Em = 1 / (1 / E2 - k).

    Returns
    -------
    np.ndarray
        Em [keV] (broadcast of the inputs); E2 at phi = 0; NaN where the curve never
        reaches phi (1 / E2 <= k).
    """
    k = (1 - np.cos(np.asarray(phi_rad, dtype=np.float64))) / ME_C2_KEV
    inverse_em = 1 / np.asarray(e2_kev, dtype=np.float64) - k
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(inverse_em > 0, 1 / inverse_em, np.nan)


def compton_em_breaks(
        phi_edges_rad: ArrayLike,
        e1_kev: ArrayLike,
        e2_kev: ArrayLike = ()
        ) -> np.ndarray:
    """
    Em values where a Compton curve (fixed E1 or fixed E2) crosses a Phi bin edge.

    The Phi integral over one bin has a kink in Em where an edge of the density
    enters or leaves the bin; Em bins are split there.

    Returns
    -------
    np.ndarray
        Sorted, unique Em [keV] (finite values only).
    """
    phi_edges_rad = np.asarray(phi_edges_rad, dtype=np.float64)[:, None]
    em = np.concatenate([compton_em_kev(phi_edges_rad, as_breaks(e1_kev)[None, :]).ravel(),
                         compton_em_e2_kev(phi_edges_rad, as_breaks(e2_kev)[None, :]).ravel()])
    return np.unique(em[np.isfinite(em)])


def compton_phi_gl_nodes(
        phi_edges_rad: ArrayLike,
        n_per_bin: int,
        breaks_rad: ArrayLike,
        em_nodes_kev: ArrayLike,
        e1_kev: ArrayLike,
        e2_kev: ArrayLike = ()
        ) -> tuple[np.ndarray, np.ndarray]:
    """
    Phi nodes for every Em node: fixed breaks plus the Compton curves at that Em.

    At each Em node the Phi bins are split at ``breaks_rad``, at
    ``compton_phi_rad(Em, E1)`` for every E1 and at ``compton_phi_e2_rad(Em, E2)``
    for every E2, then ``binned_gl_nodes``. Em nodes
    with fewer pieces are padded with zero-weight nodes, so all rows have the
    same length.

    Returns
    -------
    nodes : np.ndarray (n_em_nodes, n_phi_nodes)
        Phi nodes [rad] of each Em node (padding: the row's first node).
    weights : np.ndarray (n_phi_bins, n_em_nodes, n_phi_nodes)
        dphi [rad] of each node in its bin, 0 elsewhere and for padding.
    """
    phi_edges_rad = np.asarray(phi_edges_rad, dtype=np.float64)
    em_nodes_kev = np.asarray(em_nodes_kev, dtype=np.float64)
    n_bins = len(phi_edges_rad) - 1

    rows = []
    for em in em_nodes_kev:
        curves = np.concatenate([compton_phi_rad(em, as_breaks(e1_kev)),
                                 compton_phi_e2_rad(em, as_breaks(e2_kev))])
        breaks = np.concatenate([as_breaks(breaks_rad), curves[np.isfinite(curves)]])
        rows.append(binned_gl_nodes(phi_edges_rad, n_per_bin, breaks))

    n_max = max(len(r[0]) for r in rows)
    nodes = np.empty((len(rows), n_max))
    weights = np.zeros((n_bins, len(rows), n_max))
    for e, (x, w, b) in enumerate(rows):
        nodes[e, :len(x)] = x
        nodes[e, len(x):] = x[0]                                  # padding: a valid Phi, weight 0
        weights[b, e, np.arange(len(x))] = w
    return nodes, weights


# ---------------------------------------------------------------------------
# Sky: HEALPix sub-pixel nodes
# ---------------------------------------------------------------------------


def near_pole(
        nside: int, 
        pixels: ArrayLike, 
        nest: bool, 
        cap_rad: float
        ) -> np.ndarray:
    """
    Which pixels have their centre within ``cap_rad`` of a pole.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE.
    pixels : array_like of int
        Pixel indices.
    nest : bool
        True for NESTED ordering, False for RING.
    cap_rad : float
        Angular distance from the nearer pole [rad].

    Returns
    -------
    np.ndarray of bool (n_pixels,)
    """
    colatitude, _ = hp.pix2ang(nside, pixels, nest=nest)
    return np.minimum(colatitude, np.pi - colatitude) < cap_rad   # distance to the nearer pole


def ring_from_pole(
        nside: int,
        pixels: ArrayLike,
        nest: bool
        ) -> np.ndarray:
    """
    HEALPix ring of each pixel, counted from the nearer pole: 1 = the ring touching the pole.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE.
    pixels : array_like of int
        Pixel indices.
    nest : bool
        True for NESTED ordering, False for RING.

    Returns
    -------
    np.ndarray of int (n_pixels,)
        1 to 2 * nside (the equator ring has 2 * nside).
    """
    all_colatitudes = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))[0]
    ring_colatitudes = np.unique(np.round(all_colatitudes, 12))                   # the 4 * nside - 1 rings, north to south
    colatitude, _ = hp.pix2ang(nside, np.atleast_1d(pixels), nest=nest)
    from_north = np.searchsorted(ring_colatitudes, np.round(colatitude, 12)) + 1  # 1 = northernmost ring
    return np.minimum(from_north, len(ring_colatitudes) + 1 - from_north)


def touches_chi_zero(
        nside: int,
        pixels: ArrayLike,
        nest: bool,
        step: int = 4
        ) -> np.ndarray:
    """
    Which pixels have a boundary point on the meridian chi = 0 (edge or corner).

    A pixel touches chi = 0 if a boundary point lies on it, or if its boundary
    has points on both sides of it (the meridian crosses the pixel, e.g. pixel
    1440 at NSIDE 16). Boundary points at a pole (chi undefined) are ignored.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE.
    pixels : array_like of int
        Pixel indices.
    nest : bool
        True for NESTED ordering, False for RING.
    step : int, default 4
        Boundary points per pixel side (``healpy.boundaries``).

    Returns
    -------
    np.ndarray of bool (n_pixels,)
    """
    pixels = np.atleast_1d(np.asarray(pixels, dtype=np.int64))
    # Boundary points as unit vectors, shape (n_pixels, 3, 4 * step)
    vectors = np.asarray(hp.boundaries(nside, pixels, step=step, nest=nest)).reshape(len(pixels), 3, -1)
    x, y = vectors[:, 0, :], vectors[:, 1, :]
    chi = np.mod(np.arctan2(y, x), 2 * np.pi)                           # longitude in [0, 2 pi)
    off_pole = np.hypot(x, y) > 1e-9                                    # chi is undefined at a pole

    tol = 1e-9
    on_meridian = (np.minimum(chi, 2 * np.pi - chi) < tol) & off_pole   # boundary point on chi = 0
    near_zero = (chi < np.pi / 2) & off_pole                            # points just east of chi = 0 ...
    near_2pi = (chi > 3 * np.pi / 2) & off_pole                         # ... and just west of it
    crossed = near_zero.any(axis=1) & near_2pi.any(axis=1)              # boundary on both sides: the meridian crosses
    return on_meridian.any(axis=1) | crossed


def healpix_subpixel_nodes(
        nside: int, 
        level: int, 
        pixels: ArrayLike,
        nest: bool = True
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sky nodes: centres of the 4**level sub-pixels of each pixel.

    In NESTED numbering, pixel p at ``nside`` has the 4**level children
    p * 4**level, ..., p * 4**level + 4**level - 1 at ``nside * 2**level``,
    and they cover p exactly.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE of the pixels (a power of 2).
    level : int
        Sub-pixel level (0 = the pixel itself).
    pixels : array_like of int
        Pixel indices.
    nest : bool, default True
        Ordering of ``pixels``: True for NESTED, False for RING.

    Returns
    -------
    colatitude, longitude : np.ndarray (n_pixels, 4**level)
        Sub-pixel centres [rad].
    weights : np.ndarray (n_pixels, 4**level)
        Sub-pixel areas [sr]; they sum to the pixel area.
    """
    pixels = np.atleast_1d(np.asarray(pixels, dtype=np.int64))
    parents_nest = pixels if nest else hp.ring2nest(nside, pixels)         # sub-pixels are defined in NESTED numbering

    n_sub = 4**level                                                       # sub-pixels per pixel
    nside_sub = nside * 2**level                                           # finer grid of the sub-pixels
    children = parents_nest[:, None] * n_sub + np.arange(n_sub)[None, :]   # sub-pixel indices, (n_pixels, n_sub)

    colatitude, longitude = hp.pix2ang(nside_sub, children.ravel(), nest=True)   # centre of each sub-pixel
    weights = np.full(children.shape, hp.nside2pixarea(nside_sub))         # all equal in HEALPix
    return colatitude.reshape(children.shape), longitude.reshape(children.shape), weights


def equator_pixel_nodes(
        nside: int,
        pixels: ArrayLike,
        nest: bool,
        psi_cuts_deg: ArrayLike,
        n_points: int
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sky nodes of pixels on the equator ring (centre at colatitude 90 deg), cut at colatitude 90 deg.

    In (z = cos colatitude, longitude) an equator pixel is an exact diamond,
    |z| / h + |lon - lon_c| / w <= 1 with h = 2 / (3 nside), w = pi / (4 nside),
    and dOmega = dz dlon. z is split at 0 (colatitude 90 deg) and at
    +-sin(cut) for every cut; each z piece gets ``n_points`` Gauss-Legendre
    nodes, and at every z node the longitude range of the diamond gets
    ``n_points`` nodes. The NF density has a narrow peak at psi = 90 deg
    (notebook 12, Sections 2.2-2.4), which HEALPix sub-pixel centres sit on.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE of the pixels.
    pixels : array_like of int
        Equator-ring pixel indices.
    nest : bool
        Ordering of ``pixels``: True for NESTED, False for RING.
    psi_cuts_deg : array_like of float
        Offsets from colatitude 90 deg [deg] where z is also cut (both sides).
    n_points : int
        Gauss-Legendre nodes per z piece and per longitude range.

    Returns
    -------
    colatitude, longitude : np.ndarray (n_pixels, n_sky)
        Node positions [rad].
    weights : np.ndarray (n_pixels, n_sky)
        dz dlon [sr]; they sum to the pixel area.
    """
    pixels = np.atleast_1d(np.asarray(pixels, dtype=np.int64))
    colatitude_c, longitude_c = hp.pix2ang(nside, pixels, nest=nest)
    if not np.allclose(colatitude_c, np.pi / 2):
        raise ValueError("equator_pixel_nodes needs pixels of the equator ring (centre at colatitude 90 deg).")

    h, w = 2 / (3 * nside), np.pi / (4 * nside)                         # diamond half-height in z, half-width in lon
    cuts = np.sin(np.deg2rad(np.asarray(psi_cuts_deg, dtype=np.float64)))
    side = np.concatenate([[0.0], np.unique(cuts[(cuts > 0) & (cuts < h)]), [h]])   # z pieces on one side

    x, x_weights = gl_nodes(-1.0, 1.0, n_points)                       # standard nodes, reused for z and lon
    z, z_weights = [], []
    for lo, hi in zip(side[:-1], side[1:]):
        nodes, weights = gl_nodes(lo, hi, n_points)
        z += [nodes, -nodes]                                           # north and south halves
        z_weights += [weights, weights]
    z, z_weights = np.concatenate(z), np.concatenate(z_weights)

    half_width = w * (1 - np.abs(z) / h)                               # diamond half-width in lon at each z node
    colatitude = np.repeat(np.arccos(z), n_points)                     # (n_sky,), z-major
    d_longitude = (half_width[:, None] * x[None, :]).ravel()
    weights = (z_weights[:, None] * half_width[:, None] * x_weights[None, :]).ravel()   # dz * dlon

    shape = (len(pixels), len(weights))
    longitude = np.mod(longitude_c[:, None] + d_longitude[None, :], 2 * np.pi)
    return np.broadcast_to(colatitude, shape).copy(), longitude, np.broadcast_to(weights, shape).copy()


def polar_pixel_nodes(
        nside: int, 
        pixel: int, 
        nest: bool, 
        level: int, 
        pole_level: int,
        pole_colat_rad: float
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sky nodes of one pixel at ``level``, refined to ``pole_level`` close to a pole.

    The pixel is split into its 4**level sub-pixels; those with centre within
    ``pole_colat_rad`` of a pole are replaced by their own children at
    ``pole_level``. Together they still cover the pixel exactly.

    Parameters
    ----------
    nside : int
        HEALPix NSIDE of the pixel (a power of 2).
    pixel : int
        Pixel index.
    nest : bool
        Ordering of ``pixel``: True for NESTED, False for RING.
    level : int
        Sub-pixel level of the pixel.
    pole_level : int
        Sub-pixel level close to the pole (>= ``level``).
    pole_colat_rad : float
        Sub-pixels with centre within this angle of a pole are refined [rad].

    Returns
    -------
    colatitude, longitude, weights : np.ndarray (n_sky,)
        Node positions [rad] and weights [sr]; the weights sum to the pixel area.
    """
    parent_nest = pixel if nest else hp.ring2nest(nside, pixel)
    children = parent_nest * 4**level + np.arange(4**level)                 # NESTED children at nside * 2**level
    close = near_pole(nside * 2**level, children, True, pole_colat_rad)     # sub-pixels close to the pole

    m = 4**(pole_level - level)                                             # children of each of them at pole_level
    fine = (children[close][:, None] * m + np.arange(m)).ravel()

    # Group a: sub-pixels not refined; group b: the fine sub-pixels near the pole
    colat_a, lon_a = hp.pix2ang(nside * 2**level, children[~close], nest=True)
    colat_b, lon_b = hp.pix2ang(nside * 2**pole_level, fine, nest=True)
    weights = np.concatenate([np.full(len(colat_a), hp.nside2pixarea(nside * 2**level)),
                              np.full(len(colat_b), hp.nside2pixarea(nside * 2**pole_level))])
    return np.concatenate([colat_a, colat_b]), np.concatenate([lon_a, lon_b]), weights
