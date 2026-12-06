# cosipy-background-nf

Development repo for binned COSI background models using Pascal Janowski's normalizing-flow (NF) background PDF.

## Goal

Build time-independent binned background templates from the NF densities (version 3.00 components, and the time-averaged version 2) and test whether they describe the simulated COSI DC4 background well enough for binned analysis. The first application is the DC4 511 keV imaging analysis.

## Approach

For each bin B_i of the Compton data space (E_m, φ, ψ, χ), the template is obtained by integrating the NF density, with no event sampling:

P_i = ∫_{B_i} p(E_m, φ, ψ, χ) d⁴x,  N_i = rate × livetime × P_i

Templates are compared with the simulated background, per component and in total.

## Repository layout

- `model/`: NF models (version 3.00 FITS components 01–05, version 2 `.pt`).
- `src/`: library code (binned and adaptive templates, time-averaged v2 density, comparison helpers, plot style).
- `scripts/`: runners executed as external processes (template computation, NF sampling, convergence checks).
- `notebooks/`: `01_exploration`, `02_511_template`, `03_crab_template`, `04_fitting`.
- `config/`: template settings and DC4 imaging configuration.
- `tests/`: unit tests.
- `data/`: simulated background, components, NF samples and templates (not tracked in full).

Project state and verified facts are kept in `STATUS.md`.

## Requirements

- Python 3.12 with `cosipy` installed from Pascal's branch `scipascal_area-renormalization`.
- Heavy jobs (template integration, NF sampling) run as external processes, not inside Jupyter; long ones on the server kiwi.
