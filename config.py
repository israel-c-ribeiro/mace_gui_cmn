"""
App-wide constants for CMN-MACE Studio.
"""

from __future__ import annotations

APP_NAME = "CMN-MACE Studio"
APP_TAGLINE = "Machine Learning Potentials for Materials Discovery"
APP_VERSION = "0.3.1"
APP_REPO = "https://github.com/israel-c-ribeiro/mace_gui_cmn"
LAB_NAME = "CMN · UMONS"
LAB_URL = "http://cmn.umons.ac.be"

# ── Files ──────────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = ["vasp", "cif", "xyz", "traj", "extxyz", "poscar", "contcar"]

EXPORT_FORMATS: dict[str, tuple[str, str]] = {
    # label key → (ase format, filename)
    "vasp": ("vasp", "structure.vasp"),
    "cif": ("cif", "structure.cif"),
    "extxyz": ("extxyz", "structure.extxyz"),
    "xyz": ("xyz", "structure.xyz"),
}

# ── MACE model catalogue ───────────────────────────────────────────────────
# key → metadata. ``mace_id`` is the string accepted by the loader; ``loader``
# is ``mace_mp`` (Materials Project foundation models), ``mace_off`` (MACE-OFF
# organic models) or ``path`` (any ``.model`` file, loaded with MACECalculator).
MACE_MODELS: dict[str, dict[str, str]] = {
    "medium": {
        "mace_id": "medium",
        "loader": "mace_mp",
        "family": "MACE-MP-0",
        "size": "~350 MB",
        "tag": "recommended",
        "train": "MPtrj",
    },
    "small": {
        "mace_id": "small",
        "loader": "mace_mp",
        "family": "MACE-MP-0",
        "size": "~50 MB",
        "tag": "fast",
        "train": "MPtrj",
    },
    "large": {
        "mace_id": "large",
        "loader": "mace_mp",
        "family": "MACE-MP-0",
        "size": "~1 GB",
        "tag": "accurate",
        "train": "MPtrj",
    },
    "medium-mpa-0": {
        "mace_id": "medium-mpa-0",
        "loader": "mace_mp",
        "family": "MACE-MPA-0",
        "size": "~500 MB",
        "tag": "improved",
        "train": "MPtrj + sAlex",
    },
    "medium-omat-0": {
        "mace_id": "medium-omat-0",
        "loader": "mace_mp",
        "family": "MACE-OMAT-0",
        "size": "~500 MB",
        "tag": "omat",
        "train": "OMat24",
    },
    "mace-off-medium": {
        "mace_id": "medium",
        "loader": "mace_off",
        "family": "MACE-OFF23",
        "size": "~150 MB",
        "tag": "organic",
        "train": "SPICE (organic molecules)",
    },
    "custom": {
        "mace_id": "",
        "loader": "path",
        "family": "Custom",
        "size": "—",
        "tag": "custom",
        "train": "your own",
    },
}
DEFAULT_MODEL = "medium"

# ── Simulation options ─────────────────────────────────────────────────────
OPTIMIZERS: list[str] = ["FIRE", "BFGS", "LBFGS"]
MD_ENSEMBLES: list[str] = ["NVT-Langevin", "NVE-VelocityVerlet"]
DTYPES: list[str] = ["float64", "float32"]
DEVICES: list[str] = ["auto", "cpu", "cuda"]
EOS_TYPES: list[str] = ["birchmurnaghan", "murnaghan", "vinet", "sj"]

SIM_MODES: list[str] = ["single_point", "optimization", "md", "eos"]

# Default simulation parameters (shared by Run and Script Studio)
DEFAULT_SIM_PARAMS: dict = {
    "mode": "optimization",
    # optimisation
    "optimizer": "FIRE",
    "fmax": 0.05,
    "max_steps": 500,
    "relax_cell": False,
    "pressure_gpa": 0.0,
    # MD
    "ensemble": "NVT-Langevin",
    "temperature_k": 300.0,
    "timestep_fs": 1.0,
    "n_steps": 500,
    "friction": 0.01,
    "md_log_interval": 1,
    # EOS
    "eos_strain": 0.06,
    "eos_points": 7,
    "eos_type": "birchmurnaghan",
}

# Recipes shown on the Home page — one-click parameter presets.
RECIPES: list[dict] = [
    {
        "id": "relax_bulk",
        "icon": "🧊",
        "params": {"mode": "optimization", "optimizer": "FIRE", "fmax": 0.02,
                   "max_steps": 800, "relax_cell": True, "pressure_gpa": 0.0},
    },
    {
        "id": "relax_slab",
        "icon": "🪨",
        "params": {"mode": "optimization", "optimizer": "FIRE", "fmax": 0.03,
                   "max_steps": 800, "relax_cell": False, "pressure_gpa": 0.0},
    },
    {
        "id": "md_room",
        "icon": "🔥",
        "params": {"mode": "md", "ensemble": "NVT-Langevin", "temperature_k": 300.0,
                   "timestep_fs": 1.0, "n_steps": 1000, "friction": 0.01},
    },
    {
        "id": "eos_bulk",
        "icon": "📐",
        "params": {"mode": "eos", "eos_strain": 0.06, "eos_points": 9,
                   "eos_type": "birchmurnaghan"},
    },
]

# ── SLURM defaults ─────────────────────────────────────────────────────────
DEFAULT_SLURM: dict = {
    "job_name": "mace_job",
    "nodes": 1,
    "ntasks": 1,
    "cpus_per_task": 8,
    "mem_gb": 32,
    "time_hours": 24,
    "partition": "gpu",
    "use_gpu": True,
    "n_gpus": 1,
    "env_kind": "conda",     # conda | venv | module
    "env_name": "mace",
    "extra_modules": "",
    "email": "",
}

# ── Workspace (persistent jobs) ────────────────────────────────────────────
# Overridden by the CMN_MACE_WORKSPACE environment variable.
DEFAULT_WORKSPACE: str = "~/CMN-MACE-Studio"
MAX_TRAJECTORY_FRAMES: int = 300       # frames kept per job for the 3D player

# ── Structure heuristics ───────────────────────────────────────────────────
VACUUM_THRESHOLD: float = 8.0          # Å — slab detection
MAX_ATOMS_VIEWER: int = 20000          # soft limit for the 3D viewer
MAX_ATOMS_LIVE_RUN: int = 2000         # soft warning for in-browser runs

# ── UI ─────────────────────────────────────────────────────────────────────
LANGUAGES: dict[str, str] = {"en": "English", "fr": "Français", "pt": "Português"}
DEFAULT_LANGUAGE = "en"
DEFAULT_THEME = "dark"
