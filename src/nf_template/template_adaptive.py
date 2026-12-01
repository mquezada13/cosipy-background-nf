"""Adaptive integration of an NF background density over Compton-data-space bins.

Same integral as ``NFBinnedTemplate`` (template.py):

    P_i = integral over bin i of p(Em, phi, psi, chi) dEm dphi dOmega

but instead of one fixed grid for every bin, every bin is cut into cells and
each cell is refined only until the bin's error is small enough:

1. Cells. Em is cut at the Compton-curve crossings and at given Em breaks;
   phi is cut along the Compton curves (E1, E2 fixed) and at given phi breaks;
   each sky pixel is a diamond in the HEALPix projection, cut in two halves at
   its centre and at given colatitudes (psi cuts). Inside a cell the density
   should be smooth.
2. Rule. Each cell (a 4D box) gets the Genz-Malik rule: 57 points, a degree-7
   value and a degree-5 value; their difference is the cell's error estimate.
3. Refinement. A bin is done when its summed error, in counts, is below
   ``z_tol * sqrt(N)`` (N = expected counts of the bin). Otherwise its worst
   cells are cut in two along the direction where the density changes most.

Two levels:

AdaptiveIntegrator
    The integral for a list of pixels (one run). Uses only the template's
    density (``_evaluate_density``), its chi = 0 seam clip and its rate.
NFAdaptiveTemplate
    The same template as ``NFBinnedTemplate`` (density, seam clip, rate,
    expected counts, Galactic frame, cosipy background for the fit), with the
    integral done by ``AdaptiveIntegrator``, one group of pixels at a time.
"""

import logging
import time
from pathlib import Path
from typing import cast

import numpy as np
import healpy as hp
from numpy.typing import ArrayLike

from .template import (NFBinnedTemplate, _open_history, _total_livetime, _check_axes, _check_int, _check_frame,
                       _check_compton_breaks)         # template.py imports torch first (import order matters)
from .quadrature import as_breaks, compton_phi_rad, compton_phi_e2_rad, compton_em_breaks
from .galactic import galactic_conversion_matrix

import astropy.units as u
from astropy.time import Time
from histpy import Histogram, Axes
from scoords import SpacecraftFrame
from cosipy.spacecraftfile import SpacecraftHistory                                      # cosipy's spacecraft_file.py
from cosipy.background_estimation.free_norm_threeml_binned_bkg import FreeNormBinnedBackground   # cosipy's free_norm_threeml_binned_bkg.py

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Genz-Malik rule on [-1, 1]^4 (degree 7, with an embedded degree-5 rule)
# ---------------------------------------------------------------------------

def genz_malik_rule(d: int = 4):
    """
    Points and weights of the Genz-Malik rule on [-1, 1]^d.

    Returns
    -------
    points : np.ndarray (n, d)
    w7, w5 : np.ndarray (n,)
        Weights of the degree-7 and degree-5 rules (each sums to 2^d).
    i2, i3 : np.ndarray of int (d, 2)
        Indices of the points +-lambda2 e_i and +-lambda3 e_i (used to pick
        the direction to cut a cell).
    """
    l2, l3, l4, l5 = np.sqrt(9 / 70), np.sqrt(9 / 10), np.sqrt(9 / 10), np.sqrt(9 / 19)
    v = 2.0**d
    points, w7, w5 = [np.zeros(d)], [v * (12824 - 9120 * d + 400 * d**2) / 19683], [v * (729 - 950 * d + 50 * d**2) / 729]
    i2, i3 = np.zeros((d, 2), int), np.zeros((d, 2), int)

    for lam, w7_k, w5_k, index in ((l2, v * 980 / 6561, v * 245 / 486, i2),
                                   (l3, v * (1820 - 400 * d) / 19683, v * (265 - 100 * d) / 1458, i3)):
        for i in range(d):
            for k, sign in enumerate((1, -1)):
                p = np.zeros(d)
                p[i] = sign * lam
                index[i, k] = len(points)
                points.append(p); w7.append(w7_k); w5.append(w5_k)

    for i in range(d):                                                   # (+-l4, +-l4) on every pair of axes
        for j in range(i + 1, d):
            for si in (1, -1):
                for sj in (1, -1):
                    p = np.zeros(d)
                    p[i], p[j] = si * l4, sj * l4
                    points.append(p); w7.append(v * 200 / 19683); w5.append(v * 25 / 729)

    for signs in np.array(np.meshgrid(*[[1, -1]] * d, indexing="ij")).reshape(d, -1).T:   # all corners at l5
        points.append(signs * l5); w7.append(6859 / 19683); w5.append(0.0)

    return np.array(points), np.array(w7), np.array(w5), i2, i3


GM_POINTS, GM_W7, GM_W5, GM_I2, GM_I3 = genz_malik_rule(4)
N_GM = len(GM_W7)                                                        # 57 density evaluations per cell


# ---------------------------------------------------------------------------
# 2. Sky: every HEALPix pixel is a diamond in the HEALPix projection
# ---------------------------------------------------------------------------

def healpix_projection(psi, chi, chi_facet):
    """(x, y) [rad] of sky points in the HEALPix projection (equal area; parallels are horizontal)."""
    z = np.cos(psi)
    cap = np.abs(z) > 2 / 3
    sigma = np.sqrt(3 * (1 - np.abs(z)))
    x = np.where(cap, chi_facet + (chi - chi_facet) * sigma, chi)
    y = np.where(cap, np.sign(z) * np.pi / 4 * (2 - sigma), 3 * np.pi / 8 * z)
    return x, y


def inverse_projection(x, y, chi_facet):
    """(psi, chi) [rad] of projection points; chi_facet = centre of the pixel's 90-deg facet."""
    cap = np.abs(y) > np.pi / 4
    sigma = np.where(cap, 2 - 4 * np.abs(y) / np.pi, 1.0)
    z = np.where(cap, np.sign(y) * (1 - sigma**2 / 3), 8 * y / (3 * np.pi))
    chi = np.where(cap, chi_facet + (x - chi_facet) / sigma, x)
    return np.arccos(np.clip(z, -1, 1)), np.mod(chi, 2 * np.pi)


def colatitude_to_y(psi_deg):
    """y of the parallel at colatitude psi [deg]."""
    psi = np.deg2rad(np.asarray(psi_deg, dtype=float))
    return healpix_projection(psi, np.full(psi.shape, np.pi / 4), np.full(psi.shape, np.pi / 4))[1]


def pixel_geometry(nside, pixels, nest=False):
    """
    Diamond of each pixel: centre (xc, yc), half-diagonal a, facet centre, and dOmega per dx dy.

    ``pixels`` in RING numbering (nest=False) or NESTED (nest=True); only the
    pixel centre depends on the numbering.
    """
    pixels = np.asarray(pixels)
    psi_c, chi_p = hp.pix2ang(nside, pixels, nest=nest)
    chi_facet = (np.floor(chi_p / (np.pi / 2)) + 0.5) * np.pi / 2
    xc, yc = healpix_projection(psi_c, chi_p, chi_facet)
    a = np.pi / (4 * nside)
    jacobian = hp.nside2pixarea(nside) / (2 * a**2)                      # equal area: sr per unit dx dy
    return dict(pixels=pixels, xc=xc, yc=yc, chi_facet=chi_facet, a=a, jacobian=jacobian)


def sky_pieces(geometry, psi_cuts_deg=()):
    """
    Sky pieces of every pixel: (pixel index, half, y0, y1).

    Each diamond is cut at its centre (upper half +1, lower half -1) and at
    the parallels psi_cuts_deg that cross it. In a piece, x runs between the
    diamond edges: x = xc + w(y) * s, s in [-1, 1], w(y) = a - |y - yc|.
    """
    y_cuts = colatitude_to_y(psi_cuts_deg) if len(psi_cuts_deg) else np.array([])
    a = geometry["a"]
    rows = []
    for q, yc in enumerate(geometry["yc"]):
        for half, lo, hi in ((1, yc, yc + a), (-1, yc - a, yc)):
            edges = np.unique(np.concatenate([[lo, hi], y_cuts[(y_cuts > lo + 1e-12) & (y_cuts < hi - 1e-12)]]))
            for y0, y1 in zip(edges[:-1], edges[1:]):
                rows.append((q, half, y0, y1))
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------------------
# 3. Em and phi: pieces in Em, and phi limits that follow the Compton curves
# ---------------------------------------------------------------------------

FIXED, E1_CURVE, E2_CURVE = 0, 1, 2


def phi_limit(kind, value, em):
    """phi [rad] of a cell limit at Em: a fixed angle, or a Compton curve with E1 or E2 fixed [keV]."""
    out = np.where(kind == FIXED, value, 0.0)
    e1 = kind == E1_CURVE
    e2 = kind == E2_CURVE
    if np.any(e1):
        out = np.where(e1, np.nan_to_num(compton_phi_rad(em, np.where(e1, value, 1.0)), nan=np.pi), out)
    if np.any(e2):
        out = np.where(e2, np.nan_to_num(compton_phi_e2_rad(em, np.where(e2, value, 1.0)), nan=0.0), out)
    return out


def em_phi_pieces(em_lo, em_hi, phi_lo, phi_hi, em_breaks, phi_breaks, e1, e2):
    """
    Pieces of one (Em bin, phi bin): (Em0, Em1, lower-limit kind, value, upper-limit kind, value).

    Em is cut where a Compton curve crosses a phi edge or phi break, where an
    E1 and an E2 curve cross (Em = E1 + E2), and at the Em breaks; inside an
    Em piece the order of the phi limits does not change.
    """
    phi_inside = phi_breaks[(phi_breaks > phi_lo) & (phi_breaks < phi_hi)]
    phi_all = np.concatenate([[phi_lo, phi_hi], phi_inside])
    cuts = [em_breaks]
    if len(e1) + len(e2):
        cuts.append(compton_em_breaks(phi_all, e1, e2))
        cuts.append(np.add.outer(e1, e2).ravel())
    cuts = np.concatenate(cuts) if cuts else np.array([])
    em_edges = np.unique(np.concatenate([[em_lo, em_hi], cuts[(cuts > em_lo + 1e-9) & (cuts < em_hi - 1e-9)]]))

    rows = []
    for a0, a1 in zip(em_edges[:-1], em_edges[1:]):
        em_mid = 0.5 * (a0 + a1)
        limits = [(FIXED, phi_lo, phi_lo), (FIXED, phi_hi, phi_hi)] + [(FIXED, p, p) for p in phi_inside]
        for kind, values, func in ((E1_CURVE, e1, compton_phi_rad), (E2_CURVE, e2, compton_phi_e2_rad)):
            for value in values:
                at_mid = float(func(np.array([em_mid]), value)[0])
                if np.isfinite(at_mid) and phi_lo < at_mid < phi_hi:
                    limits.append((kind, value, at_mid))
        limits.sort(key=lambda t: t[2])
        for (k0, v0, _), (k1, v1, _) in zip(limits[:-1], limits[1:]):
            rows.append((a0, a1, k0, v0, k1, v1))
    return rows


def em_phi_table(em_edges_kev, phi_edges_deg, em_breaks_kev=(), phi_breaks_deg=(), phi_e1_breaks_kev=(),
                 phi_e2_breaks_kev=()):
    """
    Em x phi pieces of every (Em bin, phi bin); the same for every pixel.

    Returns
    -------
    np.ndarray (n_pieces, 8)
        Rows (Em bin, phi bin) + the row of ``em_phi_pieces``.
    """
    em_edges = np.asarray(em_edges_kev, float)
    phi_edges = np.deg2rad(np.asarray(phi_edges_deg, float))
    em_breaks = np.asarray(em_breaks_kev, float)
    phi_breaks = np.deg2rad(np.asarray(phi_breaks_deg, float))
    e1 = np.asarray(phi_e1_breaks_kev, float)
    e2 = np.asarray(phi_e2_breaks_kev, float)

    rows = []
    for i in range(len(em_edges) - 1):
        for j in range(len(phi_edges) - 1):
            for row in em_phi_pieces(em_edges[i], em_edges[i + 1], phi_edges[j], phi_edges[j + 1],
                                     em_breaks, phi_breaks, e1, e2):
                rows.append((i, j) + row)
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------------------
# 4. The integral for a list of pixels
# ---------------------------------------------------------------------------

def rate_times_livetime(template, sc_history, tmin=None, tmax=None):
    """R * T: the factor from P_i to expected counts N_i (as in NFBinnedTemplate.get_binned_background)."""
    return template.rate * _total_livetime(_open_history(sc_history, tmin, tmax))


class AdaptiveIntegrator:
    """
    Adaptive integral of a template's density over Em x Phi x pixel bins.

    Parameters
    ----------
    template : NFBinnedTemplate
        Gives the density, the chi = 0 seam clip and the rate.
    em_edges_kev, phi_edges_deg : array_like
        Bin edges.
    nside : int
        HEALPix NSIDE.
    pixels : array_like of int
        Pixels to integrate.
    counts_per_probability : float
        R * T, to turn P into expected counts (``rate_times_livetime``).
    em_breaks_kev, phi_breaks_deg, phi_e1_breaks_kev, phi_e2_breaks_kev, psi_cuts_deg : array_like
        Known edges of the density, used as cell limits (as in notebook 12).
    nest : bool, default False
        ``pixels`` in NESTED numbering (False: RING).
    em_phi : np.ndarray, optional
        ``em_phi_table`` of these edges and breaks, if already built (it is the
        same for every pixel); None = build it here.
    points_per_chunk : int, default 400_000
        Density evaluations per chunk of cells (bounds memory, ~0.1 kB per evaluation).
    """

    def __init__(self, template, em_edges_kev, phi_edges_deg, nside, pixels, counts_per_probability,
                 em_breaks_kev=(), phi_breaks_deg=(), phi_e1_breaks_kev=(), phi_e2_breaks_kev=(),
                 psi_cuts_deg=(), nest=False, em_phi=None, points_per_chunk=400_000):
        self.template = template
        self.em_edges = np.asarray(em_edges_kev, float)
        self.phi_edges = np.deg2rad(np.asarray(phi_edges_deg, float))
        self.nside = nside
        self.geometry = pixel_geometry(nside, pixels, nest)
        self.rt = float(counts_per_probability)
        self.points_per_chunk = int(points_per_chunk)
        self.n_em, self.n_phi, self.n_pix = len(self.em_edges) - 1, len(self.phi_edges) - 1, len(pixels)
        self.n_evaluations = 0

        # What the result depends on (saved with it by adaptive_helpers.run_or_load)
        def sorted_list(values):
            return np.unique(np.asarray(values, float)).tolist()
        self.settings = dict(model=Path(str(getattr(template, "model_path", ""))).name,
                             em_edges_kev=self.em_edges.tolist(),
                             phi_edges_deg=np.asarray(phi_edges_deg, float).tolist(),
                             nside=int(nside), pixels=np.asarray(pixels).astype(int).tolist(), nest=bool(nest),
                             counts_per_probability=self.rt,
                             em_breaks_kev=sorted_list(em_breaks_kev), phi_breaks_deg=sorted_list(phi_breaks_deg),
                             phi_e1_breaks_kev=sorted_list(phi_e1_breaks_kev),
                             phi_e2_breaks_kev=sorted_list(phi_e2_breaks_kev),
                             psi_cuts_deg=sorted_list(psi_cuts_deg),
                             seam_delta_rad=float(template.seam_delta_rad))

        # Em x phi pieces of every (Em bin, phi bin), and the sky pieces of every pixel
        ep = (em_phi_table(em_edges_kev, phi_edges_deg, em_breaks_kev, phi_breaks_deg, phi_e1_breaks_kev,
                           phi_e2_breaks_kev) if em_phi is None else em_phi)        # (n_ep, 8)
        sky = sky_pieces(self.geometry, psi_cuts_deg)                    # (n_sky, 4)

        # Initial cells: every Em x phi piece times every sky piece
        ie = np.repeat(np.arange(len(ep)), len(sky))
        isk = np.tile(np.arange(len(sky)), len(ep))
        n = len(ie)
        c = dict(
            em_bin=ep[ie, 0].astype(int), phi_bin=ep[ie, 1].astype(int), q=sky[isk, 0].astype(int),
            em0=ep[ie, 2], em1=ep[ie, 3], k_lo=ep[ie, 4].astype(int), v_lo=ep[ie, 5],
            k_hi=ep[ie, 6].astype(int), v_hi=ep[ie, 7], half=sky[isk, 1],
            lo=np.column_stack([np.zeros(n), np.zeros(n), sky[isk, 2], -np.ones(n)]),   # box (u, v, y, s)
            hi=np.column_stack([np.ones(n), np.ones(n), sky[isk, 3], np.ones(n)]),
        )
        c["volume0"] = np.prod(c["hi"] - c["lo"], axis=1)                # box volume of the initial cell (kept by children)
        c["bin"] = (c["em_bin"] * self.n_phi + c["phi_bin"]) * self.n_pix + c["q"]
        self.cells = c
        self.n_bins = self.n_em * self.n_phi * self.n_pix

    # -- cell table -> value, error and cut direction of every cell, in chunks of cells (memory)
    def _evaluate(self, c, chunk=None):
        chunk = self.points_per_chunk if chunk is None else chunk
        n = len(c["em0"])
        step = max(1, chunk // N_GM)                                     # cells per chunk
        val, err, dim = np.empty(n), np.empty(n), np.empty(n, dtype=int)
        for k in range(0, n, step):
            part = {key: values[k:k + step] for key, values in c.items()}
            val[k:k + step], err[k:k + step], dim[k:k + step] = self._evaluate_cells(part)
        return val, err, dim

    # -- one chunk of cells -> integrand at the 57 Genz-Malik points of every cell
    def _evaluate_cells(self, c):
        g = self.geometry
        centre = 0.5 * (c["lo"] + c["hi"])                               # (n, 4)
        halfw = 0.5 * (c["hi"] - c["lo"])
        pts = centre[:, None, :] + halfw[:, None, :] * GM_POINTS[None, :, :]   # (n, 57, 4)
        u, v, y, s = (pts[..., k] for k in range(4))

        em0, em1 = c["em0"][:, None], c["em1"][:, None]
        em = em0 + (em1 - em0) * u
        phi0 = phi_limit(c["k_lo"][:, None], c["v_lo"][:, None], em)
        phi1 = phi_limit(c["k_hi"][:, None], c["v_hi"][:, None], em)
        phi = phi0 + (phi1 - phi0) * v

        q = c["q"][:, None]
        yc, xc = g["yc"][q], g["xc"][q]
        w = g["a"] - np.abs(y - yc)                                      # diamond half-width at y
        x = xc + w * s
        psi, chi = inverse_projection(x, y, g["chi_facet"][q])
        seam = self.template.seam_delta_rad
        chi = np.clip(chi, seam, 2 * np.pi - seam)                       # as NFBinnedTemplate

        dens = self.template._evaluate_density(*[arr.ravel() for arr in (em, phi, chi, psi)])
        self.n_evaluations += dens.size

        jac = (em1 - em0) * (phi1 - phi0) * g["jacobian"] * w            # dEm dphi dOmega per du dv dy ds
        f = dens.reshape(em.shape) * jac
        volume = np.prod(halfw, axis=1)                                  # GM weights are for [-1, 1]^4
        r7 = volume * (f @ GM_W7)
        r5 = volume * (f @ GM_W5)
        # direction to cut: largest fourth difference (Genz-Malik)
        f0 = f[:, :1]
        d2 = f[:, GM_I2[:, 0]] + f[:, GM_I2[:, 1]] - 2 * f0
        d3 = f[:, GM_I3[:, 0]] + f[:, GM_I3[:, 1]] - 2 * f0
        split_dim = np.argmax(np.abs(d2 - d3 / 7.0), axis=1)
        return r7, np.abs(r7 - r5), split_dim

    def run(self, z_tol=0.1, rel_tol=None, max_iter=40, max_cells=20_000_000, max_cells_per_bin=2000,
            min_cells_per_bin=1, verbose=True):
        """
        Refine until every bin passes; returns the result dict (also stored as ``self.result``).

        A bin passes when its error in counts is below z_tol * sqrt(max(N, 1))
        (or, with rel_tol, below rel_tol * |P|) and it has at least
        min_cells_per_bin cells (the error estimate of one large cell can be
        wrong). A bin with more than max_cells_per_bin cells is not refined
        further (it stays "not done"). The run stops before the total number
        of cells would exceed max_cells (None = no limit).
        """
        t0 = time.time()
        c = self.cells
        val, err, dim = self._evaluate(c)
        evaluations = N_GM * np.bincount(c["bin"], minlength=self.n_bins)   # density evaluations per bin
        for it in range(max_iter + 1):
            P = np.bincount(c["bin"], val, self.n_bins)
            E = np.bincount(c["bin"], err, self.n_bins)
            ncell = np.bincount(c["bin"], minlength=self.n_bins)
            if rel_tol is None:
                tol = z_tol * np.sqrt(np.maximum(self.rt * np.abs(P), 1.0)) / self.rt
            else:
                tol = rel_tol * np.abs(P) + 1e-300
            few = ncell < min_cells_per_bin
            bad = (E > tol) | few
            refine = bad & (ncell < max_cells_per_bin)
            if verbose:
                print(f"  iteration {it:2d}: {len(val):>9,} cells, {bad.sum():>7,} bins not done "
                      f"({(bad & ~refine).sum()} at the cell limit), {self.n_evaluations:>12,} evaluations, "
                      f"{time.time() - t0:6.0f} s", flush=True)
            if not refine.any() or it == max_iter:
                break

            # cut the cells of unfinished bins whose error is above their share of the tolerance
            # (all cells of bins with too few cells)
            split = refine[c["bin"]] & ((err > tol[c["bin"]] / ncell[c["bin"]]) | few[c["bin"]])
            if max_cells is not None and len(val) + split.sum() > max_cells:   # each cut adds one cell
                if verbose:
                    print(f"  stopped: the next step would exceed max_cells = {max_cells:,}", flush=True)
                break
            keep = ~split
            children = self._split(c, split, dim)
            v_new, e_new, d_new = self._evaluate(children)
            evaluations += N_GM * np.bincount(children["bin"], minlength=self.n_bins)
            c = {k: np.concatenate([c[k][keep], children[k]]) for k in c}
            val = np.concatenate([val[keep], v_new])
            err = np.concatenate([err[keep], e_new])
            dim = np.concatenate([dim[keep], d_new])

        self.cells = c
        shape = (self.n_em, self.n_phi, self.n_pix)
        self.result = dict(probability=P.reshape(shape), error=E.reshape(shape), tolerance=tol.reshape(shape),
                           counts=self.rt * P.reshape(shape), counts_error=self.rt * E.reshape(shape),
                           done=~bad.reshape(shape), n_cells=ncell.reshape(shape),
                           bin_evaluations=evaluations.reshape(shape),
                           evaluations=self.n_evaluations, seconds=time.time() - t0)
        return self.result

    @staticmethod
    def _split(c, mask, dim):
        """Two children of every masked cell, cut in half along its dimension ``dim``."""
        parents = {k: c[k][mask] for k in c}
        d = dim[mask]
        rows = np.arange(len(d))
        mid = 0.5 * (parents["lo"][rows, d] + parents["hi"][rows, d])
        left = {k: v.copy() for k, v in parents.items()}
        right = {k: v.copy() for k, v in parents.items()}
        left["hi"][rows, d] = mid
        right["lo"][rows, d] = mid
        return {k: np.concatenate([left[k], right[k]]) for k in c}


# ---------------------------------------------------------------------------
# 5. The template: NFBinnedTemplate with the adaptive integral
# ---------------------------------------------------------------------------

class NFAdaptiveTemplate(NFBinnedTemplate):
    """Binned background template of an NF model, by adaptive integration of its density.

        P_i = integral over bin i of p(Em, phi, psi, chi) dEm dphi dOmega

    The same template as ``NFBinnedTemplate``: same density, chi = 0 seam clip,
    rate, expected counts, Galactic rotation and cosipy background for the fit.
    Only the integral differs: ``AdaptiveIntegrator`` (Genz-Malik cells, refined
    per bin until its error is below z_tol * sqrt(N)) instead of fixed
    Gauss-Legendre x HEALPix sub-pixel nodes. The polar, near-pole and equator
    options of NFBinnedTemplate are not used: known edges of the density are
    given as cuts (``psi_cuts_deg`` etc.) and the refinement does the rest.

    Parameters
    ----------
    model_path : str or Path
        NF model file (.fits), major version 3.
    batch_size : int, default 4096
        Points per flow call (speed and memory only; keep >= 2048).
    device : str, default "cpu"
        Torch device.
    seam_delta_deg : float, default 0.2
        chi = 0 seam: half-width [deg] of the strip where no density is evaluated (as NFBinnedTemplate).

    Attributes
    ----------
    probability : np.ndarray (n_em_bins, n_phi_bins, npix)
        P_i; NaN where not computed.
    error, tolerance : np.ndarray (n_em_bins, n_phi_bins, npix)
        Error estimate of P_i (sum of |degree 7 - degree 5| over the bin's cells) and the bin's tolerance; NaN where
        not computed.
    done : np.ndarray of bool (n_em_bins, n_phi_bins, npix)
        Bins whose error estimate is below the tolerance (False where not computed).
    n_cells, bin_evaluations : np.ndarray of int (n_em_bins, n_phi_bins, npix)
        Cells at the end and density evaluations of each bin.
    computed : np.ndarray of bool (npix,)
        Pixels computed with the current binning and settings.
    model_version, model_counts, model_livetime, rate
        As in NFBinnedTemplate.
    """

    def __init__(self,
                 model_path: str | Path,
                 batch_size: int = 4096,
                 device: str = "cpu",
                 seam_delta_deg: float = 0.2) -> None:
        super().__init__(model_path, batch_size=batch_size, device=device, seam_delta_deg=seam_delta_deg)

        # Results per bin besides probability (set by the first compute / get_binned_background call)
        self.error = None
        self.tolerance = None
        self.done = None
        self.n_cells = None
        self.bin_evaluations = None
        self.computed = None

    # -----------------------------------------------------------------------
    # 1. Binning and settings (set once per binning)
    # -----------------------------------------------------------------------

    def _set_binning(self,
                     axes: Axes,
                     counts_per_probability: float | None,
                     z_tol: float | None,
                     rel_tol: float | None,
                     em_breaks_kev: ArrayLike | None,
                     phi_breaks_deg: ArrayLike | None,
                     phi_e1_breaks_kev: ArrayLike | None,
                     phi_e2_breaks_kev: ArrayLike | None,
                     psi_cuts_deg: ArrayLike | None,
                     min_cells_per_bin: int,
                     max_cells_per_bin: int,
                     max_iter: int) -> None:
        """
        Store the binning, cuts and stopping rule; reset results if any of them changed.

        As in NFBinnedTemplate: the same settings as the last call keep the
        results, different ones discard them (with a warning).
        """
        em_edges_kev, phi_edges_deg, nside, scheme = _check_axes(axes)
        em_breaks_kev = np.unique(as_breaks(em_breaks_kev))
        phi_breaks_deg = np.unique(as_breaks(phi_breaks_deg))
        phi_e1_breaks_kev = _check_compton_breaks(phi_e1_breaks_kev, "phi_e1_breaks_kev")
        phi_e2_breaks_kev = _check_compton_breaks(phi_e2_breaks_kev, "phi_e2_breaks_kev")
        psi_cuts_deg = _check_psi_cuts(psi_cuts_deg)
        z_tol, rel_tol, counts_per_probability = _check_tolerance(z_tol, rel_tol, counts_per_probability)
        min_cells_per_bin = _check_int(min_cells_per_bin, "min_cells_per_bin")
        max_cells_per_bin = _check_int(max_cells_per_bin, "max_cells_per_bin")
        max_iter = _check_int(max_iter, "max_iter", minimum=0)

        # Same binning and settings as the last call: keep the results
        settings = (tuple(em_edges_kev), tuple(phi_edges_deg), nside, scheme,
                    tuple(em_breaks_kev), tuple(phi_breaks_deg),                        # cuts
                    tuple(phi_e1_breaks_kev), tuple(phi_e2_breaks_kev), tuple(psi_cuts_deg),
                    self.seam_delta_rad,                                                # chi = 0 strip
                    z_tol, rel_tol, counts_per_probability,                             # stopping rule
                    min_cells_per_bin, max_cells_per_bin, max_iter)
        if settings == self._settings:
            return

        # Something changed: stored results no longer apply
        if self.computed is not None and self.computed.any():
            logger.warning(f"Binning or settings changed: results of {int(self.computed.sum())} computed "
                           f"pixel(s) discarded.")

        # New binning: store it ...
        self.em_edges_kev, self.phi_edges_deg = em_edges_kev, phi_edges_deg
        self.nside, self.scheme, self.nest = nside, scheme, scheme == "nested"
        self.npix = hp.nside2npix(nside)
        self.n_em_bins, self.n_phi_bins = len(em_edges_kev) - 1, len(phi_edges_deg) - 1

        # ... with its cuts, stopping rule, and the Em x phi pieces (the same for every pixel)
        self._cuts = dict(em_breaks_kev=em_breaks_kev, phi_breaks_deg=phi_breaks_deg,
                          phi_e1_breaks_kev=phi_e1_breaks_kev, phi_e2_breaks_kev=phi_e2_breaks_kev,
                          psi_cuts_deg=psi_cuts_deg)
        self._stopping = dict(z_tol=z_tol, rel_tol=rel_tol, min_cells_per_bin=min_cells_per_bin,
                              max_cells_per_bin=max_cells_per_bin, max_iter=max_iter)
        self._counts_per_probability = counts_per_probability
        self._em_phi = em_phi_table(em_edges_kev, phi_edges_deg, em_breaks_kev, phi_breaks_deg,
                                    phi_e1_breaks_kev, phi_e2_breaks_kev)

        # Start over: nothing computed for this binning yet
        shape = (self.n_em_bins, self.n_phi_bins, self.npix)
        self.probability = np.full(shape, np.nan)
        self.error = np.full(shape, np.nan)
        self.tolerance = np.full(shape, np.nan)
        self.done = np.zeros(shape, dtype=bool)
        self.n_cells = np.zeros(shape, dtype=np.int64)
        self.bin_evaluations = np.zeros(shape, dtype=np.int64)
        self.computed = np.zeros(self.npix, dtype=bool)
        self._settings = settings

    # -----------------------------------------------------------------------
    # 2. The integral
    # -----------------------------------------------------------------------

    def compute(self,
                axes: Axes,
                counts_per_probability: float | None = None,
                pixels: ArrayLike | None = None,
                z_tol: float = 0.1,
                rel_tol: float | None = None,
                em_breaks_kev: ArrayLike | None = None,
                phi_breaks_deg: ArrayLike | None = None,
                phi_e1_breaks_kev: ArrayLike | None = None,
                phi_e2_breaks_kev: ArrayLike | None = None,
                psi_cuts_deg: ArrayLike | None = None,
                min_cells_per_bin: int = 1,
                max_cells_per_bin: int = 2000,
                max_iter: int = 40,
                pixels_per_run: int = 8,
                points_per_chunk: int = 400_000,
                verbose: bool = False) -> np.ndarray:
        """
        Integrate the NF density over every (Em, Phi, PsiChi) bin of the given pixels.

        Results are stored in ``probability`` (and ``error``, ``done``, ...)
        run by run. The given pixels are always recomputed.

        Parameters
        ----------
        axes : histpy.Axes
            Binning with "Em", "Phi" and "PsiChi"; other axes are ignored.
        counts_per_probability : float, optional
            R * T [counts per unit P] (``rate_times_livetime``), for the z_tol rule; not needed with rel_tol.
        pixels : array_like of int, optional
            PsiChi pixel indices; None = all pixels.
        z_tol : float, default 0.1
            A bin is done when its error estimate in counts is below z_tol * sqrt(max(N, 1)).
        rel_tol : float, optional
            Instead: done when the error estimate is below rel_tol * P.
        em_breaks_kev, phi_breaks_deg : array_like of float, optional
            Em [keV] and Phi [deg] values where cells are cut.
        phi_e1_breaks_kev, phi_e2_breaks_kev : array_like of float, optional
            Fixed E1 or E2 [keV] of Compton curves along which Phi is cut.
        psi_cuts_deg : array_like of float, optional
            Colatitudes [deg], in (0, 180), where the sky cells are cut.
        min_cells_per_bin : int, default 1
            A bin is done only with at least this many cells.
        max_cells_per_bin : int, default 2000
            A bin with this many cells is not refined further ("not done").
        max_iter : int, default 40
            Refinement steps.
        pixels_per_run : int, default 8
            Pixels integrated together (memory and speed only; ~0.4 kB per cell,
            at most pixels_per_run * n_bins_per_pixel * max_cells_per_bin cells).
        points_per_chunk : int, default 400_000
            Density evaluations per chunk (bounds memory).
        verbose : bool, default False
            Print progress.

        Returns
        -------
        np.ndarray (n_em_bins, n_phi_bins, n_pixels)
            P_i (dimensionless) of the given pixels.
        """
        # 1. Prepare: binning, cuts and stopping rule; check the inputs
        self._set_binning(axes, counts_per_probability, z_tol, rel_tol, em_breaks_kev, phi_breaks_deg,
                          phi_e1_breaks_kev, phi_e2_breaks_kev, psi_cuts_deg, min_cells_per_bin,
                          max_cells_per_bin, max_iter)
        assert self.probability is not None and self.computed is not None   # set by _set_binning
        pixels = self._check_pixels(pixels)
        pixels_per_run = _check_int(pixels_per_run, "pixels_per_run")
        points_per_chunk = _check_int(points_per_chunk, "points_per_chunk", minimum=N_GM)
        rt = np.nan if self._counts_per_probability is None else self._counts_per_probability   # NaN: rel_tol rule

        # 2. One AdaptiveIntegrator run per group of pixels (no global cell limit: a bin's result
        #    does not depend on the other pixels of its run)
        n_runs = -(-len(pixels) // pixels_per_run)                      # ceiling division
        start_time = time.perf_counter()
        n_evaluations = 0
        for i, start in enumerate(range(0, len(pixels), pixels_per_run)):
            group = pixels[start:start + pixels_per_run]
            integrator = AdaptiveIntegrator(self, self.em_edges_kev, self.phi_edges_deg, self.nside, group, rt,
                                            nest=self.nest, em_phi=self._em_phi,
                                            points_per_chunk=points_per_chunk, **self._cuts)
            result = integrator.run(max_cells=None, verbose=False, **self._stopping)

            # Store this run, so finished runs survive an interruption
            self.probability[:, :, group] = result["probability"]
            self.error[:, :, group] = result["error"]
            self.tolerance[:, :, group] = result["tolerance"]
            self.done[:, :, group] = result["done"]
            self.n_cells[:, :, group] = result["n_cells"]
            self.bin_evaluations[:, :, group] = result["bin_evaluations"]
            self.computed[group] = True

            if verbose:
                n_evaluations += result["evaluations"]
                elapsed = time.perf_counter() - start_time
                print(f"  run {i + 1}/{n_runs}: {start + len(group)}/{len(pixels)} pixels, "
                      f"{int(result['n_cells'].sum()):,} cells, {int((~result['done']).sum())} bins not done, "
                      f"{elapsed:.0f} s, {n_evaluations / elapsed:,.0f} evaluations/s", flush=True)

        # 3. Bins that stopped at max_cells_per_bin or max_iter
        n_not_done = int((~self.done[:, :, pixels]).sum())
        if n_not_done:
            logger.warning(f"{n_not_done} bin(s) did not reach the tolerance (max_cells_per_bin or max_iter); "
                           f"see the attribute done.")

        # 4. P_i of the requested pixels
        return self.probability[:, :, pixels].copy()

    # -----------------------------------------------------------------------
    # 3. Outputs (as NFBinnedTemplate)
    # -----------------------------------------------------------------------

    def get_binned_background(self,
                              axes: Axes,
                              frame: str,
                              sc_history: SpacecraftHistory | str | Path,
                              tmin: Time | float | None = None,
                              tmax: Time | float | None = None,
                              pixels: ArrayLike | None = None,
                              z_tol: float = 0.1,
                              rel_tol: float | None = None,
                              em_breaks_kev: ArrayLike | None = None,
                              phi_breaks_deg: ArrayLike | None = None,
                              phi_e1_breaks_kev: ArrayLike | None = None,
                              phi_e2_breaks_kev: ArrayLike | None = None,
                              psi_cuts_deg: ArrayLike | None = None,
                              min_cells_per_bin: int = 1,
                              max_cells_per_bin: int = 2000,
                              max_iter: int = 40,
                              scatt_nside: int = 32,
                              pixels_per_run: int = 8,
                              points_per_chunk: int = 400_000,
                              verbose: bool = False) -> Histogram:
        """
        Expected background counts, binned in Em x Phi x PsiChi.

        N_i = R * T * P_i, with R = ``rate`` [1/s] and T the live time [s] of
        the history; R * T also sets the z_tol rule. Missing pixels are computed first.

        Parameters
        ----------
        axes, pixels, z_tol, rel_tol, em_breaks_kev, phi_breaks_deg, phi_e1_breaks_kev, phi_e2_breaks_kev,
        psi_cuts_deg, min_cells_per_bin, max_cells_per_bin, max_iter, pixels_per_run, points_per_chunk, verbose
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
        counts_per_probability = self.rate * _total_livetime(history)  # R * T

        # 1. Integrate the requested pixels not yet computed with these settings
        integration = dict(z_tol=z_tol, rel_tol=rel_tol, em_breaks_kev=em_breaks_kev, phi_breaks_deg=phi_breaks_deg,
                           phi_e1_breaks_kev=phi_e1_breaks_kev, phi_e2_breaks_kev=phi_e2_breaks_kev,
                           psi_cuts_deg=psi_cuts_deg, min_cells_per_bin=min_cells_per_bin,
                           max_cells_per_bin=max_cells_per_bin, max_iter=max_iter)
        self._set_binning(axes, counts_per_probability, **integration)
        assert self.probability is not None                             # set by _set_binning
        missing = self._missing_pixels(pixels)
        if missing.size:
            self.compute(axes, counts_per_probability, missing, pixels_per_run=pixels_per_run,
                         points_per_chunk=points_per_chunk, verbose=verbose, **integration)

        # 2a. Local frame: counts = R * T * P
        if frame == "local":
            return Histogram(self._axes(SpacecraftFrame()), contents=counts_per_probability * self.probability)

        # 2b. Galactic frame: rotate with W (live time each Galactic pixel spends in each local pixel)
        W = galactic_conversion_matrix(history, self.nside, self.nest, scatt_nside, sparse=True)   # (Galactic, local) [s]
        P = self.probability.reshape(-1, self.npix)                     # (Em x Phi bins, local pixels)
        counts = self.rate * (W @ P.T).T                                # (Em x Phi bins, Galactic pixels)
        return Histogram(self._axes("galactic"), contents=counts.reshape(self.probability.shape))

    def get_free_norm_background(self,
                                 axes: Axes,
                                 frame: str,
                                 sc_history: SpacecraftHistory | str | Path,
                                 tmin: Time | float | None = None,
                                 tmax: Time | float | None = None,
                                 z_tol: float = 0.1,
                                 rel_tol: float | None = None,
                                 em_breaks_kev: ArrayLike | None = None,
                                 phi_breaks_deg: ArrayLike | None = None,
                                 phi_e1_breaks_kev: ArrayLike | None = None,
                                 phi_e2_breaks_kev: ArrayLike | None = None,
                                 psi_cuts_deg: ArrayLike | None = None,
                                 min_cells_per_bin: int = 1,
                                 max_cells_per_bin: int = 2000,
                                 max_iter: int = 40,
                                 scatt_nside: int = 32,
                                 pixels_per_run: int = 8,
                                 points_per_chunk: int = 400_000,
                                 verbose: bool = False) -> FreeNormBinnedBackground:
        """
        The template as cosipy's binned background model, for the fit (as NFBinnedTemplate).

        cosipy's ``FreeNormBinnedBackground`` normalizes the template to sum 1
        and predicts norm [Hz] * live time [s] * template. The norm starts at
        the model rate inside this binning (sum of N_i / T), so the starting
        prediction equals ``get_binned_background``. All pixels are needed.

        Parameters
        ----------
        All as in ``get_binned_background``.

        Returns
        -------
        cosipy.background_estimation.FreeNormBinnedBackground
            Background with label "bkg_norm" and the starting norm set.
        """
        history = _open_history(sc_history, tmin, tmax)
        counts = self.get_binned_background(axes, frame, history, pixels=None, z_tol=z_tol, rel_tol=rel_tol,
                                            em_breaks_kev=em_breaks_kev, phi_breaks_deg=phi_breaks_deg,
                                            phi_e1_breaks_kev=phi_e1_breaks_kev, phi_e2_breaks_kev=phi_e2_breaks_kev,
                                            psi_cuts_deg=psi_cuts_deg, min_cells_per_bin=min_cells_per_bin,
                                            max_cells_per_bin=max_cells_per_bin, max_iter=max_iter,
                                            scatt_nside=scatt_nside, pixels_per_run=pixels_per_run,
                                            points_per_chunk=points_per_chunk, verbose=verbose)

        contents = cast(np.ndarray, counts.contents)                     # dense, no units (cast: type checker only)
        if np.isnan(contents).any():
            raise RuntimeError("The template has NaN bins; cosipy's normalization would fail.")

        background = FreeNormBinnedBackground(counts, history)          # cosipy's free_norm_threeml_binned_bkg.py
        livetime = history.cumulative_livetime().to_value(u.s)          # the live time cosipy uses
        background.set_norm(u.Quantity(np.sum(contents) / livetime, u.Hz))
        return background

    def n_evaluations(self, *args, **kwargs) -> int:
        """Not available: with adaptive refinement the cost is known only after the run (``bin_evaluations``)."""
        raise NotImplementedError("Adaptive integration: the number of density evaluations is known only after "
                                  "the run (attribute bin_evaluations).")

    def _missing_pixels(self, pixels: ArrayLike | None) -> np.ndarray:
        """Requested pixels (None = all) not yet computed with the current settings."""
        assert self.computed is not None                                # set by _set_binning
        pixels = self._check_pixels(pixels)
        return pixels[~self.computed[pixels]]


# ---------------------------------------------------------------------------
# Input checks of NFAdaptiveTemplate
# ---------------------------------------------------------------------------

def _check_psi_cuts(cuts_deg: ArrayLike | None) -> np.ndarray:
    """Colatitudes [deg] where sky cells are cut: finite, in (0, 180); None = none."""
    cuts_deg = np.unique(as_breaks(cuts_deg))
    if np.any(cuts_deg <= 0) or np.any(cuts_deg >= 180) or not np.all(np.isfinite(cuts_deg)):
        raise ValueError(f"psi_cuts_deg must be in (0, 180) deg, got {cuts_deg}.")
    return cuts_deg


def _check_tolerance(z_tol: float | None, rel_tol: float | None,
                     counts_per_probability: float | None) -> tuple[float | None, float | None, float | None]:
    """
    Stopping rule: (z_tol, None, R * T) or, with rel_tol, (None, rel_tol, None).

    Only what the rule uses is kept, so that unused values do not count as a change of settings.
    """
    if rel_tol is not None:
        rel_tol = float(rel_tol)
        if not (np.isfinite(rel_tol) and rel_tol > 0):
            raise ValueError(f"rel_tol must be > 0, got {rel_tol}.")
        return None, rel_tol, None
    z_tol = float(np.nan if z_tol is None else z_tol)
    if not (np.isfinite(z_tol) and z_tol > 0):
        raise ValueError(f"z_tol must be > 0, got {z_tol}.")
    if counts_per_probability is None:
        raise ValueError("The z_tol rule needs counts_per_probability (R * T, e.g. rate_times_livetime); "
                         "or give rel_tol.")
    counts_per_probability = float(counts_per_probability)
    if not (np.isfinite(counts_per_probability) and counts_per_probability > 0):
        raise ValueError(f"counts_per_probability must be > 0, got {counts_per_probability}.")
    return z_tol, None, counts_per_probability
