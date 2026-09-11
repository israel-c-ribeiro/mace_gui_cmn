# Changelog

## 0.2.0 — 2026-09-11

A full redesign focused on being practical for a research group: configure once, then **run in the browser or export the exact same setup as an HPC bundle**.

### Interface
- New dark-first design (CMN crimson → violet → electric-cyan gradient), light theme one click away.
- Trilingual interface: **English · Français · Português**, kept in the URL.
- Multi-page navigation: Home · Structure · Run · Batch · Script Studio · Help.
- Home dashboard with workspace status, how-it-works, one-click recipes and recent runs.
- Theme-aware charts and 3D viewer, with fixed atoms highlighted.

### Workflow
- **Script Studio**: live preview of `run_mace.py`, `submit.slurm` and `README.md`, plus a zip bundle that includes the structure file.
- The Run page and Script Studio share the same parameters, so what you run is what you export.
- Nine built-in example structures and loading from pasted text.
- Structure tools: supercell, freeze bottom layers, add vacuum, clear constraints, reset.
- New **equation of state** task: volume scan with Birch–Murnaghan, Murnaghan, Vinet or SJ fit, giving V₀, E₀ and B₀.
- Single point now reports stress and a force-magnitude histogram; MD tracks kinetic and total energy.
- The Batch page exports a standalone `run_batch.py` for screening on a cluster.
- SLURM generator: GPU count, conda / venv / module environments, extra modules, e-mail notifications, CPU and GPU presets.

### Models
- Model catalogue: MACE-MP-0 (small / medium / large), MACE-MPA-0, MACE-OMAT-0 and custom `.model`.
- Optional D3 dispersion.

### Installation
- `environment.yml` now uses conda for Python and pip for MACE. `mace-torch` is not on conda-forge for Windows, so the previous `conda install -c conda-forge mace-torch` advice failed there.
- `requirements.txt` requires `mace-torch >= 0.3.10`.
- `run.bat` finds conda in the usual Miniforge / Anaconda locations; `run.sh` for Linux and macOS.

### Project
- pytest suite in `tests/` (EMT stands in for MACE) and a GitHub Actions workflow for Linux and Windows.
- `.streamlit/config.toml` is now versioned, so the theme ships with the repository.
- Screenshots in `docs/`.

## 1.1.0 (legacy numbering) — initial public prototype
- Single-page Streamlit app: structure upload, 3D viewer, single point / relaxation / MD, batch relax & rank, HPC export.
