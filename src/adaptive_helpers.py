"""Small helpers for the adaptive-integration notebooks (15, 16)."""

import inspect
import json
import warnings
from pathlib import Path

import numpy as np

from .nf_template import quadrature


def z_score(counts, counts_ref):
    """Integration error in Poisson units: |N - N_ref| / sqrt(max(N_ref, 1))."""
    return np.abs(counts - counts_ref) / np.sqrt(np.maximum(counts_ref, 1.0))


def load_result(path):
    """Saved result (npz) as a dict of arrays."""
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def run_settings(integrator, **run_kwargs):
    """
    Everything a result of ``integrator.run(**run_kwargs)`` depends on, as a JSON string.

    The integrator's settings (model file name, binning, pixels, R * T, cuts,
    seam) and the arguments of ``run`` with their defaults (``verbose`` excluded).
    """
    bound = inspect.signature(integrator.run).bind(**run_kwargs)
    bound.apply_defaults()
    run = {k: v for k, v in bound.arguments.items() if k != "verbose"}
    return json.dumps(dict(integrator.settings, run=run), sort_keys=True, default=lambda x: x.tolist())


def run_or_load(path, integrator, **run_kwargs):
    """
    Result of ``integrator.run(**run_kwargs)``, saved to ``path`` (npz) with its settings.

    If the file exists it is loaded instead (nothing is computed), after
    checking that it was computed with the same settings (``run_settings``);
    a file with other settings raises ValueError. Files saved before the
    settings were stored are loaded with a warning (not checked).
    """
    path = Path(path)
    settings = run_settings(integrator, **run_kwargs)
    if path.exists():
        result = load_result(path)
        if "settings" not in result:
            warnings.warn(f"{path.name} was saved without its settings: loaded, but not checked.")
        elif json.loads(str(result["settings"])) != json.loads(settings):
            raise ValueError(f"{path.name} was computed with other settings; use another file name "
                             f"(the saved settings are in its 'settings' entry).")
        print(f"loaded {path.name}")
        return result
    result = integrator.run(**run_kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, settings=np.array(settings), **result)
    print(f"saved {path.name}")
    return result


def ring_from_pole(nside, pixels):
    """HEALPix ring of each RING pixel counted from the nearest pole (1 = touches the pole; 2 * nside = equator)."""
    return quadrature.ring_from_pole(nside, pixels, nest=False)


def cell_centres(integrator):
    """
    Physical centre and size of every cell of an AdaptiveIntegrator (after ``run``).

    Returns a dict: em [keV], phi, psi, chi [deg], d_em [keV] (Em width), volume (fraction of the
    initial cell), bin (flat bin index).
    """
    from .nf_template.template_adaptive import phi_limit, inverse_projection

    c, g = integrator.cells, integrator.geometry
    centre = 0.5 * (c["lo"] + c["hi"])
    em = c["em0"] + (c["em1"] - c["em0"]) * centre[:, 0]
    phi0, phi1 = phi_limit(c["k_lo"], c["v_lo"], em), phi_limit(c["k_hi"], c["v_hi"], em)
    phi = phi0 + (phi1 - phi0) * centre[:, 1]
    q = c["q"]
    w = g["a"] - np.abs(centre[:, 2] - g["yc"][q])
    psi, chi = inverse_projection(g["xc"][q] + w * centre[:, 3], centre[:, 2], g["chi_facet"][q])
    width = c["hi"] - c["lo"]
    return dict(em=em, phi=np.degrees(phi), psi=np.degrees(psi), chi=np.degrees(chi),
                d_em=(c["em1"] - c["em0"]) * width[:, 0], volume=np.prod(width, axis=1) / c["volume0"],
                bin=c["bin"])
