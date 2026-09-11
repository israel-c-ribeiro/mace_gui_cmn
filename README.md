<p align="center">
  <img src="logo.png" alt="CMN-MACE Studio" width="560"/>
</p>

<h1 align="center">CMN-MACE Studio <sub><code>v0.2</code></sub></h1>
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

| Home (dark) | Home (light · PT) |
|---|---|
| ![Home dark](docs/home-dark.png) | ![Home light PT](docs/home-light-pt.png) |

| Structure | Script Studio |
|---|---|
| ![Structure](docs/structure-dark.png) | ![Script Studio](docs/script-studio-dark.png) |

## Features

| | |
|---|---|
| **Structure** | Upload POSCAR/CONTCAR, CIF, XYZ, Extended XYZ, `.traj` · paste text · 9 built-in examples (Si, Cu, Fe, NaCl, graphene, MoS₂, Pt(111), H₂O, benzene) · supercell, freeze bottom layers, add vacuum · 3D viewer with bonds, cell and fixed atoms |
| **Models** | MACE-MP-0 (small / medium / large), MACE-MPA-0, MACE-OMAT-0 or your own `.model` · optional D3 dispersion · CPU / GPU · float32 / float64 |
| **Run** | Single point (energy, forces, stress) · relaxation (FIRE / BFGS / LBFGS, optional cell and pressure) · molecular dynamics (NVT Langevin / NVE) · **equation of state** (V₀, E₀, B₀) · live progress, interactive charts, CSV and structure downloads |
| **Batch** | Two-step relax & rank of many candidates or a multi-frame `.traj` · export a standalone `run_batch.py` |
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
│   ├── calculator.py      # cached MACE calculator, device detection
│   ├── simulation.py      # single point · relaxation · MD · EOS
│   ├── batch.py           # relax & rank
│   ├── codegen.py         # run_mace.py · run_batch.py · submit.slurm · README · zip
│   └── visualization.py   # charts and 3D viewer
├── views/                 # one module per page, sidebar, shared widgets
├── tests/                 # pytest suite (EMT stands in for MACE)
└── docs/                  # screenshots
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite runs every simulation mode with ASE's EMT calculator in place of MACE, executes the generated scripts, and renders every page in all languages and both themes. GitHub Actions runs it on Linux and Windows.

## Notes

- Theme and language are stored in the URL (`?lang=fr&theme=light`), so bookmarks keep them.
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
