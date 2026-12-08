"""Helpers for the DC4 511 keV imaging-fit notebooks (16 and 23).

Only bookkeeping lives here: file loading, binning checks, reading the per-iteration results,
colours. The cosipy steps of the fit itself (data interface, deconvolution, expectations) stay
in the notebooks, so that they can be read there.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
from histpy import Histogram
from matplotlib.colors import to_rgb


# ------------------------------------------------------------------ loading

def load_dc4_workflow(workflow_src):
    """
    Make the DC4 workflow code importable under the package name `dc4`.

    Both repositories call their code package `src`, so the DC4 one cannot be imported by its own name.
    After this call, use normal imports: `import dc4.path_to_files`, `from dc4.residuals import ...`.
    """
    workflow_src = Path(workflow_src)
    spec = importlib.util.spec_from_file_location("dc4", workflow_src / "__init__.py",
                                                  submodule_search_locations=[str(workflow_src)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["dc4"] = package
    spec.loader.exec_module(package)
    return package


def open_em_phi_psichi(path):
    """Open a binned histogram file and keep the axes (Em, Phi, PsiChi), summed over any other axis (e.g. Time)."""
    histogram = Histogram.open(path)
    return histogram.project("Em", "Phi", "PsiChi").to_dense(copy=False)


def same_em_phi_edges(histogram, reference):
    """True if the Em and Phi bin edges of `histogram` are those of `reference`."""
    same_em = np.allclose(histogram.axes["Em"].edges.value, reference.axes["Em"].edges.value)
    same_phi = np.allclose(histogram.axes["Phi"].edges.value, reference.axes["Phi"].edges.value)
    return same_em and same_phi


# ------------------------------------------------------------------ fit results per iteration
# deconv.results (cosipy ImageDeconvolution) is a list with one dictionary per iteration, with keys
# "iteration", "model" (sky image), "background_normalization" ({background key: normalization})
# and "log-likelihood" (one value per data interface).

def iteration_numbers(deconv):
    """Iteration number of each stored result."""
    return [result["iteration"] for result in deconv.results]


def loglike_per_iteration(deconv):
    """Total log-likelihood of each iteration (sum over the data interfaces; here there is one)."""
    return [float(np.sum(result["log-likelihood"])) for result in deconv.results]


def normalization_per_iteration(deconv, bkg_key):
    """Normalization of the background template `bkg_key` at each iteration."""
    return [result["background_normalization"][bkg_key] for result in deconv.results]


def sky_image(result):
    """Reconstructed sky image of one result (its single energy bin); pixels <= 0 set to 1e-12 for a log colour scale."""
    image = result["model"][:, 0].copy()
    image[image <= 0 * image.unit] = 1e-12 * image.unit
    return image


# ------------------------------------------------------------------ colours

def lighter(color, white_fraction=0.55):
    """The colour mixed with white; white_fraction = 0 keeps it, 1 gives white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * white_fraction, g + (1 - g) * white_fraction, b + (1 - b) * white_fraction)
