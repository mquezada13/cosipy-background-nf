"""Helpers for the DC4 511 keV imaging-fit notebooks (16 and 23).

Bookkeeping and repeated steps live here: file loading, binning checks, reading the per-iteration
results, the held-out half that picks the best iteration, the flux per latitude ring, and the
figures and tables the notebooks repeat. The cosipy steps of the main fits (data interface,
deconvolution) are written out in the notebooks, so that they can be read there; `run_fit`
repeats the same steps for the held-out fits.
"""

import importlib.util
import sys
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cosipy.image_deconvolution import DataIF_COSI_DC2, ImageDeconvolution
from histpy import Histogram
from matplotlib.colors import to_rgb

from .comparison_helpers import per_ring, psi_rings, tidy_legends
from .plot_style import apply_standard_formatting


# ------------------------------------------------------------------ component names

# Background component of each part: group names of config/nf_template_settings.yaml (components),
# except part 04 ("combined" there), named by the user
COMPONENT_NAMES = {1: "EGB photons",
                   2: "albedo photons",
                   3: "albedo + primary positrons",
                   4: "primary protons and alphas",
                   5: "SAA photons"}


def component_label(part, line_break=False):
    """
    Label of one part for prints, tables and plots, e.g. "albedo photons (02)".
    line_break=True puts the part number on a second line (titles of narrow panels).
    """
    separator = "\n" if line_break else " "
    return f"{COMPONENT_NAMES[part]}{separator}({part:02d})"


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


def result_at_iteration(deconv, iteration):
    """Stored result of one iteration (results[0] is iteration 1); fails if the fit stopped before it."""
    n_stored = len(deconv.results)
    assert iteration <= n_stored, f"the fit stopped at iteration {n_stored}, before iteration {iteration}"
    result = deconv.results[iteration - 1]
    assert result["iteration"] == iteration
    return result


def sky_image(result):
    """Reconstructed sky image of one result (its single energy bin); pixels <= 0 set to 1e-12 for a log colour scale."""
    image = result["model"][:, 0].copy()
    image[image <= 0 * image.unit] = 1e-12 * image.unit
    return image


# ------------------------------------------------------------------ best iteration from a held-out half
# Early stopping with a validation set (notebook 23, Section 6.5): the counts of each CDS bin are split at
# random into halves A and B (binomial, p = 1/2): same sky, independent Poisson noise. The fit runs on half A;
# at each iteration the half-A model predicts half B. Best iteration = maximum log-likelihood of half B.

def run_fit(name, observed, backgrounds, response, deconv_yaml, overrides=()):
    """
    cosipy imaging fit with the same steps as the main fits of notebook 23 (Section 5).

    observed: Histogram (Em, Phi, PsiChi) of counts; backgrounds: {key: Histogram}, with the keys of the yaml
    normalization ranges ("part01" ... "part05"); response: extended-source response; deconv_yaml: fit settings.
    overrides: settings that replace those of the yaml, as strings for cosipy's override_parameter,
    e.g. "deconvolution:parameter:iteration_max = 74".
    Returns the data interface and the deconvolution (its `results` hold every iteration).
    """
    data_if = DataIF_COSI_DC2.load(name=name, event_binned_data=observed, dict_bkg_binned_data=backgrounds,
                                   rsp=response, coordsys_conv_matrix=None)
    deconv = ImageDeconvolution()
    deconv.set_dataset([data_if])
    deconv.read_parameterfile(deconv_yaml)
    for override in overrides:
        deconv.override_parameter(override)
    deconv.initialize()
    deconv.run_deconvolution()
    return data_if, deconv


def as_whole_counts(values):
    """Counts per bin as integers; fails if a count is not a whole number."""
    values = np.asarray(values, dtype=float)
    assert np.all(values == np.round(values)), "counts must be whole numbers"
    return values.astype(np.int64)


def poisson_loglike(counts, expected):
    """Poisson log-likelihood of `counts` given the `expected` counts per bin, without the constant -log(n!)."""
    return float(np.sum(counts * np.log(expected) - expected))


def held_out_loglike_nf(seed, observed, nf_templates, response, deconv_yaml):
    """
    Held-out half of the NF fit, for one random seed.

    The observed counts are split into halves A and B; half A is fitted with each NF template x 0.5
    (nf_templates = {part: Histogram}); at each iteration, the half-A model (image + five normalized
    half templates) predicts half B.
    Returns the iteration numbers and the log-likelihood of half B at each iteration (numpy arrays).
    """
    # Each event goes to half A with probability 1/2; the rest go to half B
    counts = as_whole_counts(observed.contents)
    rng = np.random.default_rng(seed)
    counts_a = rng.binomial(counts, 0.5)
    counts_b = counts - counts_a

    # NF templates for one half of the data (keys "part01" ... "part05", as the yaml)
    backgrounds_half = {}
    for part in nf_templates:
        backgrounds_half[f"part{part:02d}"] = nf_templates[part] * 0.5

    # Fit on half A
    observed_a = Histogram(observed.axes, contents=counts_a)
    data_if_a, deconv_a = run_fit(f"511keV_nf_5parts_half_a_seed{seed}", observed_a, backgrounds_half,
                                  response, deconv_yaml)

    # Log-likelihood of half B at each iteration
    loglike_b = []
    for result in deconv_a.results:
        expected = data_if_a.calc_expectation(result["model"], result["background_normalization"])
        loglike_b.append(poisson_loglike(counts_b, np.asarray(expected.contents, dtype=float)))
    return np.array(iteration_numbers(deconv_a)), np.array(loglike_b)


def held_out_loglike_simulation(seed, sources, sim_components, observed, response, deconv_yaml):
    """
    Held-out half of the simulation fit, for one random seed.

    The simulated templates contain the events of the data, so they are split together with it: the sources
    (counts per CDS bin) and each part (sim_components = {part: Histogram}) are split separately, first the
    sources, then the parts in order. Half A = sources A + parts A is fitted with the A parts as templates.
    Half B = sources B + parts B is predicted with the half-A image and normalizations and the B parts,
    so only the sky image is tested on new data.
    Returns the iteration numbers and the log-likelihood of half B at each iteration (numpy arrays).
    """
    rng = np.random.default_rng(seed)

    # Sources: each event goes to half A with probability 1/2; the rest go to half B
    sources_counts = as_whole_counts(sources)
    counts_a = rng.binomial(sources_counts, 0.5)
    counts_b = sources_counts - counts_a

    # Each simulated part: split the same way; each half of the part is added to the data of its half
    parts_a = {}
    parts_b = {}
    for part in sim_components:
        part_counts = as_whole_counts(sim_components[part].contents)
        parts_a[part] = rng.binomial(part_counts, 0.5)
        parts_b[part] = part_counts - parts_a[part]
        counts_a = counts_a + parts_a[part]
        counts_b = counts_b + parts_b[part]

    # A + B must give back the observation of both fits
    assert np.array_equal(counts_a + counts_b, as_whole_counts(observed.contents))

    # Templates of half A: the half-A events of each part (keys "part01" ... "part05", as the yaml)
    backgrounds_a = {}
    for part in sim_components:
        backgrounds_a[f"part{part:02d}"] = Histogram(sim_components[part].axes, contents=parts_a[part].astype(float))

    # Fit on half A
    observed_a = Histogram(observed.axes, contents=counts_a)
    data_if_a, deconv_a = run_fit(f"511keV_sim_5parts_half_a_seed{seed}", observed_a, backgrounds_a,
                                  response, deconv_yaml)

    # Log-likelihood of half B at each iteration: half-A image + half-A normalizations x half-B parts
    loglike_b = []
    for result in deconv_a.results:
        sky = np.asarray(data_if_a.calc_source_expectation(result["model"]).contents, dtype=float)
        background = np.zeros(sky.shape)
        for part in sim_components:
            background = background + result["background_normalization"][f"part{part:02d}"] * parts_b[part]
        loglike_b.append(poisson_loglike(counts_b, sky + background))
    return np.array(iteration_numbers(deconv_a)), np.array(loglike_b)


# ------------------------------------------------------------------ Poisson bootstrap

def poisson_resample_data(sources, sim_components, rng):
    """
    One Poisson bootstrap replicate of the observation of notebook 23 (sources + simulated parts 01-05).

    Each bin of the sources (counts per CDS bin) and of each simulated part (sim_components = {part: Histogram})
    gets a Poisson count with the observed count as mean. Returns the replicate counts per CDS bin
    (sources + parts) and the resampled parts {part: counts}, the simulated templates of the replicate.
    """
    counts = rng.poisson(np.asarray(sources, dtype=float))
    parts = {}
    for part in sim_components:
        parts[part] = rng.poisson(np.asarray(sim_components[part].contents, dtype=float))
        counts = counts + parts[part]
    return counts, parts


# ------------------------------------------------------------------ flux of the sky image

def flux_per_latitude_ring(result):
    """
    Flux (cm-2 s-1, in the energy bin of the image) per HEALPix ring of equal Galactic latitude.

    Flux of a pixel = intensity (cm-2 s-1 sr-1) x pixel solid angle (sr), as cosipy does in
    calc_source_expectation; summed over the pixels of each ring (psi_rings, per_ring; RING ordering).
    Returns the latitude of each ring (deg) and the flux per ring.
    """
    model = result["model"]
    pixel_flux = (model[:, 0] * model.axes["lb"].pixarea()).to("cm-2 s-1").value
    ring_colatitude, ring_index, n_pix_ring, colatitude_edges = psi_rings(model.axes["lb"].nside)
    return 90.0 - ring_colatitude, per_ring(pixel_flux, ring_index)


# ------------------------------------------------------------------ figures and tables

def show_two_images(result_left, result_right, title_left, title_right):
    """Two reconstructed sky images side by side (Mollweide, log colour scale from 1e-5), same colour scale."""
    image_left = sky_image(result_left)
    image_right = sky_image(result_right)
    vmax = max(image_left.value.max(), image_right.value.max())
    fig = plt.figure(figsize=(14, 4.5))
    hp.mollview(image_left.value, fig=fig.number, sub=(1, 2, 1), min=1e-5, max=vmax, norm="log", cmap="magma",
                unit=str(image_left.unit), title=title_left)
    hp.mollview(image_right.value, fig=fig.number, sub=(1, 2, 2), min=1e-5, max=vmax, norm="log", cmap="magma",
                unit=str(image_right.unit), title=title_right)
    plt.show()


def band_limits(rows, band_percentiles=None):
    """Lower and upper edge of a band over the rows (axis 0): minimum and maximum, or the given (low, high) percentiles."""
    if band_percentiles is None:
        return rows.min(axis=0), rows.max(axis=0)
    low, high = band_percentiles
    return np.percentile(rows, low, axis=0), np.percentile(rows, high, axis=0)


def plot_flux_per_ring(ring_latitude, flux_nf, flux_sim, label_nf, label_sim, color_nf, color_sim,
                       flux_nf_seeds=None, flux_sim_seeds=None, band_percentiles=None):
    """
    Flux per latitude ring (top) and NF / simulation (bottom, rings where the simulation flux is > 0).

    flux_nf, flux_sim: flux per ring, drawn as lines. Optional flux_nf_seeds, flux_sim_seeds (one row per seed,
    or per bootstrap replicate): bands for the flux and for NF / simulation (row by row). band_percentiles = None:
    bands from the minimum to the maximum over the rows; (low, high), e.g. (16, 84): between these percentiles.
    """
    fig, (ax_flux, ax_ratio) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    with_seeds = flux_nf_seeds is not None

    # Top: flux per ring, both fits
    ax_flux.plot(ring_latitude, flux_nf, color=color_nf, ls="-", label=label_nf)
    ax_flux.plot(ring_latitude, flux_sim, color=color_sim, ls="--", label=label_sim)
    if with_seeds:
        low_nf, high_nf = band_limits(flux_nf_seeds, band_percentiles)
        low_sim, high_sim = band_limits(flux_sim_seeds, band_percentiles)
        ax_flux.fill_between(ring_latitude, low_nf, high_nf, color=color_nf, alpha=0.4)
        ax_flux.fill_between(ring_latitude, low_sim, high_sim, color=color_sim, alpha=0.4)
    apply_standard_formatting(ax_flux, ylog=True, ylabel=r"flux per ring [cm$^{-2}$ s$^{-1}$]")
    ax_flux.legend()

    # Bottom: NF / simulation per ring
    has_sim_flux = flux_sim > 0
    if with_seeds:
        has_sim_flux = has_sim_flux & np.all(flux_sim_seeds > 0, axis=0)
    latitude = ring_latitude[has_sim_flux]
    ax_ratio.plot(latitude, flux_nf[has_sim_flux] / flux_sim[has_sim_flux], color=color_nf, marker="o", ms=1.5)
    if with_seeds:
        ratio_seeds = flux_nf_seeds[:, has_sim_flux] / flux_sim_seeds[:, has_sim_flux]
        low_ratio, high_ratio = band_limits(ratio_seeds, band_percentiles)
        ax_ratio.fill_between(latitude, low_ratio, high_ratio, color=color_nf, alpha=0.4)
    ax_ratio.axhline(1.0, color="black", ls=":")
    apply_standard_formatting(ax_ratio, ylog=True, xlabel="Galactic latitude b [deg]", ylabel="NF / simulation")
    plt.show()


def normalization_table(result_nf, result_sim, nf_templates, sim_components):
    """
    Per part, both fits: template counts, fitted normalization and fitted counts (= normalization x template counts).

    nf_templates, sim_components = {part: Histogram}. Returns a pandas Styler (counts as whole numbers,
    normalizations with 4 decimals); the normalization columns name the iteration of each result.
    """
    column_nf = f"NF normalization (iteration {result_nf['iteration']})"
    column_sim = f"simulation normalization (iteration {result_sim['iteration']})"
    rows = []
    for part in nf_templates:
        key = f"part{part:02d}"
        nf_counts = float(nf_templates[part].contents.sum())
        sim_counts = float(sim_components[part].contents.sum())
        normalization_nf = result_nf["background_normalization"][key]
        normalization_sim = result_sim["background_normalization"][key]
        rows.append({"component": component_label(part),
                     "NF template counts": nf_counts,
                     column_nf: normalization_nf,
                     "NF fitted counts": normalization_nf * nf_counts,
                     "simulation template counts": sim_counts,
                     column_sim: normalization_sim,
                     "simulation fitted counts": normalization_sim * sim_counts})
    table = pd.DataFrame(rows).set_index("component")
    return table.style.format("{:,.0f}").format("{:.4f}", subset=[column_nf, column_sim])


def residual_figure(residuals, projection, color, label, legend_names=None):
    """
    Figure of your PlottingResiduals class (DC4 workflow) for one projection ("Phi_projection",
    "PsiChi_projection"): Pearson residuals with the N(0, 1) reference; not shown yet.
    legend_names = {old legend label: new label}. Needs load_dc4_workflow(...) first (DC4 code imported as `dc4`).
    """
    from dc4.plot_residuals import PlottingResiduals
    plotting = PlottingResiduals(residuals, color=color)
    fig = plotting.plot(projection, residual_type="pearson", show_gaussian_reference=True, label=label, show=False)
    tidy_legends(fig, rename=legend_names)
    return fig


# ------------------------------------------------------------------ colours

def lighter(color, white_fraction=0.55):
    """The colour mixed with white; white_fraction = 0 keeps it, 1 gives white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * white_fraction, g + (1 - g) * white_fraction, b + (1 - b) * white_fraction)
