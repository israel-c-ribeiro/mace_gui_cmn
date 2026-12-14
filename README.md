<h1 align="center">CMN-MACE Studio <sub><code>v0.3.1</code></sub></h1>
<p align="center">
  <b>Machine-learning potentials, ready in minutes.</b><br>
  Load a structure · pick a MACE model · run in the browser <i>or</i> export a ready-to-submit HPC bundle.<br>
  <a href="http://cmn.umons.ac.be">CMN · UMONS</a> — Chimie des Matériaux Nouveaux, University of Mons
</p>

<p align="center">
  <a href="https://github.com/israel-c-ribeiro/mace_gui_cmn/actions/workflows/tests.yml"><img src="https://github.com/israel-c-ribeiro/mace_gui_cmn/actions/workflows/tests.yml/badge.svg" alt="tests"/></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.49%2B-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/MACE-0.3.10%2B-8B7CFF" />
  <img src="https://img.shields.io/badge/ASE-3.23%2B-38E1FF" />
  <img src="https://img.shields.io/badge/UI-EN%20%C2%B7%20FR%20%C2%B7%20PT-FF3D5A" />
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" />
</p>

---

## Why

Running a [MACE](https://github.com/ACEsuit/mace) foundation model through [ASE](https://wiki.fysik.dtu.dk/ase/) takes a few lines of Python, yet every group member ends up rewriting them with slightly different defaults. **CMN-MACE Studio** is the shared front door: configure a calculation once, then **run it immediately** or **download the exact same setup as a reproducible script and SLURM job**.

## Screenshots

A (cz-C4)2PbI4 layered perovskite (158 atoms) relaxed with MACE-MP-0 medium on a laptop CPU, 31 FIRE steps in about 90 s.

| Home | Structure · 3D viewer |
|---|---|
| ![Home](docs/home-dark.png) | ![Structure](docs/structure-dark.png) |

| Run · results and trajectory playback | Jobs |
|---|---|
| ![Run results](docs/run-results-dark.png) | ![Jobs](docs/jobs-dark.png) |

| Script Studio | Assistant |
|---|---|
| ![Script Studio](docs/script-studio-dark.png) | ![Assistant](docs/assistant-dark.png) |

| Light theme · Portuguese |
|---|
| ![Home light PT](docs/home-light-pt.png) |

## Features

| | |
|---|---|
| **Structure** | Upload POSCAR/CONTCAR (with or without extension), CIF, XYZ, Extended XYZ, `.traj` · paste text · 9 built-in examples (Si, Cu, Fe, NaCl, graphene, MoS₂, Pt(111), H₂O, benzene) · supercell, freeze bottom layers, add vacuum |
| **3D viewer** | WebGL viewer (3Dmol.js): ball-and-stick / space-filling / sticks, bonds, unit cell, fixed atoms highlighted, hover coordinates, click two atoms for a distance or three for an angle, view-only supercells, PNG export, and **playback of relaxation and MD trajectories** |
| **Models** | MACE-MP-0 (small / medium / large), MACE-MPA-0, MACE-OMAT-0, MACE-OFF23 (organic molecules) or your own `.model` · optional D3 dispersion (`torch-dftd`) · CPU / GPU · float32 / float64 |
| **Run** | Single point (energy, forces, stress) · relaxation (FIRE / BFGS / LBFGS, optional cell and pressure) · molecular dynamics (NVT Langevin / NVE) · **equation of state** (V₀, E₀, B₀) · live progress, interactive charts, CSV and structure downloads |
| **Jobs** | Every run is a **background job saved in a workspace folder** (inputs, parameters, log, results, final structure, trajectory). Follow it live, cancel it, reload the page meanwhile, reopen results later, reuse the final structure, download the folder as a zip |
| **Batch** | Two-step relax & rank of many candidates or a multi-frame `.traj`, also as a background job · export a standalone `run_batch.py` |
| **Assistant** | Chat with **Claude** about the loaded structure, parameters, jobs and results. It can act through tools (change parameters or model, load examples, edit the structure, submit jobs, read jobs, generate scripts) and every action is shown as a card. Needs your own Claude API credentials |
| **Script Studio** | Live preview of `run_mace.py`, `submit.slurm` and `README.md` · SLURM presets, conda / venv / module environments · **one-click zip bundle** with the structure included |
| **Interface** | Dark by default, light on one click · English · Français · Português · one-click recipes · workspace status · recent runs |

## Installation

You need [Miniforge](https://conda-forge.org/download/) (or any conda) and git. The same commands work on **Windows, Linux and macOS**.

```bash
git clone https://github.com/israel-c-ribeiro/mace_gui_cmn.git
cd mace_gui_cmn

conda env create -f environment.yml     # Python 3.11 + MACE + app, ~5 min
conda activate mace
```

conda provides Python and pip installs MACE, because `mace-torch` is not available on conda-forge for every platform.

<details>
<summary><b>Without conda</b> (plain Python 3.10–3.12)</summary>

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
</details>

<details>
<summary><b>NVIDIA GPU</b></summary>

On Linux, PyPI's `torch` already includes CUDA. On Windows it is CPU-only, so replace it with a CUDA build from <https://pytorch.org/get-started/locally/>, for example:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

The sidebar shows the detected device; choose `float32` for speed on GPU.
</details>

## Workspace and jobs

Calculations started from the Run and Batch pages run on a background worker inside the Streamlit process and are written to

```
~/CMN-MACE-Studio/jobs/<timestamp>_<mode>_<formula>/
    job.json  input.extxyz  log.txt  result.json  final.extxyz  trajectory.extxyz
```

Set `CMN_MACE_WORKSPACE=/some/path` to use another location (for example a shared group folder). Jobs survive page reloads; a job that was running when the server stopped is shown as *interrupted*.

## Assistant (Claude API)

The Assistant page needs the `anthropic` package (in `requirements.txt`) and credentials, resolved in this order: a key pasted in the page (kept in the browser session only), `ANTHROPIC_API_KEY` in `.streamlit/secrets.toml` (git-ignored), the `ANTHROPIC_API_KEY` environment variable, or a sign-in made with `ant auth login`. The app never writes the key to disk. With each message the assistant receives a short summary of the loaded structure, the model settings, the parameters and recent jobs; it does not receive your files. Requests to Claude Opus / Sonnet use the server-side refusal fallback, so a declined request is retried on a fallback model inside the same call.

## Launch

```bash
conda activate mace
streamlit run app.py
```

Or double-click `run.bat` on Windows, or run `./run.sh` on Linux/macOS. The app opens at <http://localhost:8501>.

1. **Sidebar**: pick a model and click **⚡ Load calculator**. The first load downloads the weights, 50 MB to 1 GB, into `~/.cache/mace/`.
2. **Structure**: upload a file or click an example.
3. **Run**: choose a task and run it, or press **Export as script**.
4. **Script Studio**: download the bundle, copy it to your cluster and `sbatch submit.slurm`.

Without MACE installed the interface still opens and Script Studio works; only in-browser runs are disabled.

## Updating

```bash
cd mace_gui_cmn
git pull
conda activate mace
pip install -r requirements.txt --upgrade
```

## Project layout

```
mace_gui_cmn/
├── app.py                 # entry point: theme, language, navigation
├── config.py              # constants, model catalogue, recipes, defaults
├── environment.yml        # conda environment (Python + pip requirements)
├── requirements.txt       # runtime dependencies
├── requirements-dev.txt   # test dependencies (no MACE needed)
├── run.bat / run.sh       # launchers
├── .streamlit/config.toml # default dark theme
├── modules/               # science and logic
│   ├── i18n.py            # EN · FR · PT strings
│   ├── ui.py              # palettes, CSS, components, chart theme
│   ├── state.py           # session state shared by all pages
│   ├── structure.py       # load / classify / edit / export / examples
│   ├── calculator.py      # cached MACE calculator (MP, OFF, custom), device detection
│   ├── simulation.py      # single point · relaxation · MD · EOS
│   ├── batch.py           # relax & rank
│   ├── jobs.py            # persistent workspace + background job worker
│   ├── viewer3d.py        # 3Dmol.js viewer with trajectory playback
│   ├── assistant.py       # Claude-powered assistant: tools, context, chat loop
│   ├── codegen.py         # run_mace.py · run_batch.py · submit.slurm · README · zip
│   └── visualization.py   # Plotly charts
├── views/                 # one module per page, sidebar, shared widgets
├── tests/                 # pytest suite (EMT stands in for MACE)
└── docs/                  # screenshots · wiki page source
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite runs every simulation mode with ASE's EMT calculator in place of MACE, executes the generated scripts, runs real background jobs in a temporary workspace (including cancellation), exercises the assistant's tools without calling the API, and renders every page in all languages and both themes. GitHub Actions runs it on Linux and Windows.

## Notes

- Theme and language are stored in the URL (`?lang=fr&theme=light`), so bookmarks keep them.
- The 3D viewer loads 3Dmol.js from its CDN and the theme loads fonts from Google Fonts, so the browser needs internet access for those; calculations themselves run locally.
- Jobs run one at a time on a single worker thread, which keeps a shared calculator safe. Queue several and they run in order.
- The theme switch uses Streamlit's process-wide setting. That suits the intended use, where each researcher runs the app on their own machine. On a single shared server, everyone sees the theme chosen last.

## Citation

If CMN-MACE Studio helps your research, please cite MACE and the foundation model you used:

```bibtex
@inproceedings{batatia2022mace,
  title     = {MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields},
  author    = {Batatia, Ilyes and Kov{\'a}cs, D{\'a}vid P{\'e}ter and Simm, Gregor N. C. and Ortner, Christoph and Cs{\'a}nyi, G{\'a}bor},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2022}
}

@article{batatia2024foundation,
  title   = {A foundation model for atomistic materials chemistry},
  author  = {Batatia, Ilyes and Benner, Philipp and Chiang, Yuan and others},
  journal = {arXiv preprint arXiv:2401.00096},
  year    = {2024}
}
```

## License

MIT, see [LICENSE](LICENSE). Release notes are in [CHANGELOG.md](CHANGELOG.md).

<p align="center">Developed by Dr. Israel C. Ribeiro (israelcristian.DACUNHARIBEIRO@umons.ac.be) at <b>CMN · UMONS</b> — Chimie des Matériaux Nouveaux, University of Mons, Belgium.</p>
