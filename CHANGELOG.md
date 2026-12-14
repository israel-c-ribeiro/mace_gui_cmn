# Changelog

## 0.3.1 — 2026-12-14

- Parameters set on the Run page are now shown correctly in Script Studio (and vice versa). Widgets bound through `views/bind.py` are re-seeded from the parameter store on every run, because a widget rendered on another page gets a new identity in Streamlit and the stale value under the shared key was being dropped (fmax and max steps fell back to their minimum, the task showed no selection).
- Jobs page: the status counters are rendered inside the live fragment, so they update when a job finishes instead of waiting for a manual reload.
- New screenshots (layered perovskite relaxation) and `docs/wiki.md`, the source of the CMN wiki page.

## 0.3.0 — 2026-12-14

Inspired by agentic desktop tools for computational chemistry, this release makes the app a workspace rather than a form: calculations become saved jobs that run in the background, structures and trajectories get a real 3D viewer, and an assistant can read and operate the workspace.

### Workspace and jobs
- Every run from the Run and Batch pages is a **background job** stored under `~/CMN-MACE-Studio/jobs/<id>/` (or `$CMN_MACE_WORKSPACE`) with `job.json`, `input.extxyz`, `log.txt`, `result.json`, `final.extxyz` and a subsampled `trajectory.extxyz`.
- Jobs run one at a time on a worker thread: the interface never blocks, the page can be reloaded, and a job can be **cancelled** (partial trajectory kept).
- New **Jobs** page: status cards with live progress, open results, reuse the final structure, read the log, inspect settings, zip the folder, delete.
- Home lists recent jobs from the workspace instead of the session.
- Jobs left running by a server restart are reported as *interrupted*.

### 3D viewer
- Plotly scatter replaced by a WebGL viewer built on **3Dmol.js**: ball-and-stick, space-filling, sticks or wireframe; bonds; unit cell; fixed atoms in red; hover coordinates; click two atoms for a distance and three for an angle; atom labels; PNG export.
- **Trajectory playback** (play, step, slider, speed) for relaxation and MD results, with energy and ΔE per frame.
- View-only supercell selector on the Structure page.

### Assistant
- New **Assistant** page: chat with Claude (Opus 5.5 by default, Sonnet or Haiku selectable, effort control) with a snapshot of the workspace in context.
- Tools, each rendered as an action card: set parameters, set model, load example, modify structure, inspect structure, submit job, list jobs, get job, generate script (with SLURM).
- Credentials from the page (session only), `secrets.toml`, the environment or `ant auth login`; never written by the app. Server-side refusal fallback enabled for Opus / Sonnet.

### Models and fixes
- Model catalogue gains a `loader` and **MACE-OFF23** (organic molecules); custom `.model` files load through `MACECalculator` with an optional D3 wrapper; generated scripts follow the loader.
- `torch-dftd` added to the requirements (D3 toggle).
- Script Studio bundle: the structure file is saved under the name the script reads.
- Extension-less `POSCAR` / `CONTCAR` uploads accepted.
- MD log interval exposed in the parameter form.
- Removed a stray duplicate copy of the repository from the project root.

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
