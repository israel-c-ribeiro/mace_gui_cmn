"""
Structure loading, classification, editing, analysis, and export utilities.
"""

from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
import ase.io

import config

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_EXT_MAP: dict[str, str] = {
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".contcar": "vasp",
    ".cif": "cif",
    ".xyz": "xyz",
    ".extxyz": "extxyz",
    ".traj": "traj",
}
_STEM_MAP: dict[str, str] = {"POSCAR": "vasp", "CONTCAR": "vasp"}


def infer_format(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower()
    stem = Path(filename).stem.upper()
    return _STEM_MAP.get(stem) or _EXT_MAP.get(suffix)


def _read_from_bytes(file_bytes: bytes, filename: str, index: Any):
    suffix = Path(filename).suffix.lower() or ".tmp"
    fmt = infer_format(filename)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        if fmt:
            return ase.io.read(tmp_path, index=index, format=fmt)
        return ase.io.read(tmp_path, index=index)
    finally:
        os.unlink(tmp_path)


def load_structure(file_bytes: bytes, filename: str) -> Atoms:
    """Load the last (or only) frame of a structure file from raw bytes."""
    atoms = _read_from_bytes(file_bytes, filename, index=-1)
    if isinstance(atoms, list):
        atoms = atoms[-1]
    return atoms  # type: ignore[return-value]


def load_all_frames(file_bytes: bytes, filename: str) -> list[Atoms]:
    """Load all frames from a trajectory or multi-frame file."""
    frames = _read_from_bytes(file_bytes, filename, index=":")
    if isinstance(frames, Atoms):
        frames = [frames]
    return list(frames)


def parse_structure_text(text: str, fmt: str) -> Atoms:
    """Parse pasted structure text. *fmt* is an ASE format ('vasp', 'xyz', 'cif', 'extxyz')."""
    suffix = {"vasp": ".vasp", "xyz": ".xyz", "cif": ".cif", "extxyz": ".extxyz"}.get(fmt, ".txt")
    return load_structure(text.encode("utf-8"), f"pasted{suffix}")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_structure(atoms: Atoms, fmt: str) -> bytes:
    """Serialise an Atoms object to bytes in a given ASE format."""
    with tempfile.NamedTemporaryFile(suffix=".tmp", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        if fmt == "vasp":
            ase.io.write(tmp_path, atoms, format=fmt, direct=True, sort=True)
        else:
            ase.io.write(tmp_path, atoms, format=fmt)
        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Classification & suggestions
# ---------------------------------------------------------------------------


def classify_structure(
    atoms: Atoms,
    vacuum_threshold: float = config.VACUUM_THRESHOLD,
) -> str:
    """Classify a structure as ``'bulk'``, ``'slab'`` or ``'molecule'``."""
    cell = np.asarray(atoms.get_cell())
    pbc = atoms.get_pbc()
    if np.allclose(cell, 0.0) or not any(pbc):
        return "molecule"

    positions = atoms.get_positions()
    lengths = np.linalg.norm(cell, axis=1)
    extents = positions.max(axis=0) - positions.min(axis=0)
    vacuum = lengths - extents
    n_vac = int(np.sum(vacuum >= vacuum_threshold))
    if n_vac >= 2:
        return "molecule"
    if n_vac == 1:
        return "slab"
    return "bulk"


def suggest_parameters(structure_type: str) -> dict[str, Any]:
    """Return sensible defaults for a given structure type."""
    if structure_type == "slab":
        return {"pressure_gpa": 0.0, "relax_cell": False, "fmax_coarse": 0.1, "fmax_fine": 0.02}
    if structure_type == "molecule":
        return {"pressure_gpa": 0.0, "relax_cell": False, "fmax_coarse": 0.1, "fmax_fine": 0.01}
    return {"pressure_gpa": 0.0, "relax_cell": True, "fmax_coarse": 0.1, "fmax_fine": 0.01}


# ---------------------------------------------------------------------------
# Constraints & editing tools
# ---------------------------------------------------------------------------


def apply_constraints(atoms: Atoms) -> Atoms:
    """Apply FixAtoms constraints from POSCAR Selective Dynamics flags (in-place)."""
    if "selective_dynamics" in atoms.arrays:
        sd = atoms.arrays["selective_dynamics"]
        fixed = [i for i, flags in enumerate(sd) if not any(flags)]
        if fixed:
            atoms.set_constraint(FixAtoms(indices=fixed))
    return atoms


def n_fixed_atoms(atoms: Atoms) -> int:
    n = 0
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            n += len(c.index)
    return n


def make_supercell(atoms: Atoms, repeat: tuple[int, int, int]) -> Atoms:
    """Return a repeated copy of *atoms* (constraints are dropped by ASE)."""
    new = atoms.repeat(repeat)
    return new


def fix_atoms_below(atoms: Atoms, z_threshold: float) -> Atoms:
    """Return a copy with atoms whose z < *z_threshold* frozen (FixAtoms)."""
    new = copy.deepcopy(atoms)
    z = new.get_positions()[:, 2]
    indices = [int(i) for i in np.where(z < z_threshold)[0]]
    new.set_constraint(FixAtoms(indices=indices) if indices else [])
    return new


def clear_constraints(atoms: Atoms) -> Atoms:
    new = copy.deepcopy(atoms)
    new.set_constraint([])
    return new


def add_vacuum(atoms: Atoms, vacuum: float) -> Atoms:
    """Return a copy centred along z with *vacuum* Å padding on each side."""
    new = copy.deepcopy(atoms)
    new.center(vacuum=vacuum, axis=2)
    return new


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def get_structure_summary(atoms: Atoms) -> dict[str, Any]:
    """Key structural information for display."""
    cell = atoms.get_cell()
    lengths, angles = cell.lengths(), cell.angles()
    volume = float(atoms.get_volume()) if cell.rank == 3 else 0.0
    mass_amu = float(atoms.get_masses().sum())
    # g/cm³ = amu/Å³ × 1.66054
    density = mass_amu / volume * 1.66053906660 if volume > 0 else 0.0
    return {
        "formula": atoms.get_chemical_formula(),
        "n_atoms": len(atoms),
        "cell": cell.array.tolist(),
        "lengths": [float(x) for x in lengths],
        "angles": [float(x) for x in angles],
        "volume": volume,
        "density": density,
        "species": sorted(set(atoms.get_chemical_symbols())),
        "n_fixed": n_fixed_atoms(atoms),
        "has_constraints": len(atoms.constraints) > 0,
        "pbc": [bool(x) for x in atoms.get_pbc()],
    }


# ---------------------------------------------------------------------------
# Built-in examples (ASE builders)
# ---------------------------------------------------------------------------


def _molecule(name: str, box: float = 15.0) -> Atoms:
    from ase.build import molecule

    m = molecule(name)
    m.set_cell([box, box, box])
    m.center()
    m.set_pbc(True)
    return m


EXAMPLES: dict[str, dict[str, Any]] = {
    "si_diamond": {"icon": "💎", "kind": "bulk",
                   "build": lambda: __import__("ase.build", fromlist=["bulk"]).bulk("Si", "diamond", a=5.431, cubic=True)},
    "cu_fcc": {"icon": "🟠", "kind": "bulk",
               "build": lambda: __import__("ase.build", fromlist=["bulk"]).bulk("Cu", "fcc", a=3.615, cubic=True)},
    "fe_bcc": {"icon": "⚙️", "kind": "bulk",
               "build": lambda: __import__("ase.build", fromlist=["bulk"]).bulk("Fe", "bcc", a=2.866, cubic=True)},
    "nacl": {"icon": "🧂", "kind": "bulk",
             "build": lambda: __import__("ase.build", fromlist=["bulk"]).bulk("NaCl", "rocksalt", a=5.64, cubic=True)},
    "graphene": {"icon": "⬡", "kind": "slab",
                 "build": lambda: __import__("ase.build", fromlist=["graphene"]).graphene(size=(3, 3, 1), vacuum=10.0)},
    "mos2": {"icon": "🔷", "kind": "slab",
             "build": lambda: __import__("ase.build", fromlist=["mx2"]).mx2("MoS2", size=(3, 3, 1), vacuum=10.0)},
    "pt111": {"icon": "🪙", "kind": "slab",
              "build": lambda: __import__("ase.build", fromlist=["fcc111"]).fcc111("Pt", size=(3, 3, 4), vacuum=10.0)},
    "h2o": {"icon": "💧", "kind": "molecule", "build": lambda: _molecule("H2O")},
    "benzene": {"icon": "⚗️", "kind": "molecule", "build": lambda: _molecule("C6H6")},
}


def build_example(key: str) -> Atoms:
    """Build one of the built-in example structures."""
    builder: Callable[[], Atoms] = EXAMPLES[key]["build"]
    atoms = builder()
    atoms.set_pbc(True)
    return atoms
