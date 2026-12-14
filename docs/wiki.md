# CMN-MACE Studio

**A browser front end for MACE machine-learning potentials.** Load a structure, pick a foundation model, run a calculation on your own machine, or export the same setup as a reproducible Python + SLURM bundle for the cluster.

- Repository: https://github.com/israel-c-ribeiro/mace_gui_cmn
- Maintainer: Israel C. Ribeiro (postdoc, CMN)
- License: MIT. Built on [ASE](https://wiki.fysik.dtu.dk/ase/), [MACE](https://github.com/ACEsuit/mace) and [Streamlit](https://streamlit.io).
- Version at the time of writing: 0.3.1 (December 2026)

![Home page](home-dark.png)

## What it does

| Page | Purpose |
|---|---|
| **Structure** | Upload POSCAR / CONTCAR, CIF, XYZ, extended XYZ or ASE `.traj`, or paste text. Built-in examples. Supercells, fixed layers, slab detection. Interactive 3D viewer (bonds, unit cell, distances and angles by clicking atoms, PNG export). |
| **Run** | Single point, geometry relaxation (FIRE, BFGS, LBFGS, cell relaxation with optional pressure), molecular dynamics (NVT Langevin, NVE velocity Verlet) and equation of state (Birch–Murnaghan). Convergence plots, trajectory playback, download of the relaxed structure. |
| **Batch** | Relax many candidate structures with a coarse-then-fine protocol and rank them by energy. |
| **Jobs** | Every calculation is a background job saved on disk. Follow progress live, cancel, reopen results, reuse the final structure, read the log, zip the folder. |
| **Script Studio** | The exact setup from the Run page as `run_mace.py` + `submit.slurm` + `README.md`, with the structure file, zipped and ready for `sbatch`. CPU and GPU presets, conda / venv / module environments. |
| **Assistant** | Optional chat with Claude. It sees your structure, parameters and jobs and can act (set parameters, submit a job, write a script), one card per action. Needs an Anthropic API key. |

Models: MACE-MP-0 (small / medium / large), MACE-MPA-0, MACE-OMAT-0, MACE-OFF23 (organic molecules) and your own `.model` file. Optional D3 dispersion. CPU or CUDA GPU, float32 or float64. Interface in English, French and Portuguese.

## Installation (5 minutes)

Works on Windows, Linux and macOS. You need git and [Miniforge](https://conda-forge.org/download/) (any conda works).

```bash
git clone https://github.com/israel-c-ribeiro/mace_gui_cmn.git
cd mace_gui_cmn
conda env create -f environment.yml     # Python 3.11 + MACE + the app
conda activate mace
streamlit run app.py
```

On Windows you can also double-click `run.bat` after the environment exists. The app opens at http://localhost:8501.

For an NVIDIA GPU, install the CUDA build of PyTorch afterwards:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

To update later: `git pull`, then `pip install -r requirements.txt --upgrade` inside the `mace` environment.

## First calculation

1. **Sidebar**: keep MACE-MP-0 medium and press **Load calculator**. The first time, the weights (about 350 MB) are downloaded to `~/.cache/mace/`.
2. **Structure**: drop a POSCAR / CONTCAR / CIF, or pick an example.
3. **Run**: choose *Relaxation*, press **Run relaxation**. The job runs in the background; the progress bar shows the energy and maximum force at each step.
4. When it finishes, the results panel shows the convergence plot, the trajectory viewer and a download button for the relaxed structure.

![Run results](run-results-dark.png)

As a reference, a 158-atom (cz-C4)2PbI4 layered perovskite relaxes in 31 FIRE steps (fmax 0.05 eV/Å) in about 90 s on a laptop CPU with MACE-MP-0 medium.

## Where things are saved

Every job is a folder:

```
~/CMN-MACE-Studio/jobs/<timestamp>_<mode>_<formula>/
    job.json          settings, status, headline result
    input.extxyz      the structure as submitted
    log.txt           step-by-step log
    result.json       energies, forces summary, convergence data
    final.extxyz      final structure
    trajectory.extxyz recorded frames
```

Set the environment variable `CMN_MACE_WORKSPACE` to use another folder (for example a shared group directory). Jobs survive page reloads and are listed on the Jobs page and on Home.

![Jobs page](jobs-dark.png)

## Running on the cluster instead

Configure the task on the Run page, open **Script Studio**, adjust the SLURM resources, and download the bundle. On the cluster:

```bash
unzip mace_job_mace_bundle.zip
sbatch submit.slurm
```

The generated `run_mace.py` is plain ASE + MACE, readable and editable. It is the same code path the app uses in the browser, so results agree.

![Script Studio](script-studio-dark.png)

## Assistant (optional)

The Assistant page talks to the Claude API. Credentials are resolved from a key pasted in the page (kept in the browser session only), from `.streamlit/secrets.toml`, from the `ANTHROPIC_API_KEY` environment variable, or from an `ant auth login` sign-in. The app never writes the key to disk. Each message sends a short summary of the loaded structure, the settings and recent jobs, not your files.

![Assistant](assistant-dark.png)

## Tips and limits

- Jobs run one at a time, in the order submitted. Queue several and walk away.
- The 3D viewer and the fonts are loaded from the internet (3Dmol.js CDN, Google Fonts); the calculations run locally.
- Foundation models are a good starting point for screening and pre-relaxation. Validate against DFT for the property you care about before drawing conclusions.
- Extension-less `POSCAR` and `CONTCAR` files are accepted as VASP format.
- Without MACE installed, the interface still opens and Script Studio works; only in-browser runs are disabled.

## Reporting problems and asking for features

Open an issue on GitHub or write to Israel. The test suite (`pytest`) runs on every push on Linux and Windows.
