"""
Single-point, geometry optimisation, molecular dynamics and equation-of-state
runners. All functions deep-copy the input ``Atoms`` and never modify it.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Literal

import numpy as np
from ase import Atoms

# Cell filter: prefer the modern FrechetCellFilter (ASE >= 3.23)
try:
    from ase.filters import FrechetCellFilter as _CellFilter
except ImportError:  # ASE < 3.23
    try:
        from ase.filters import ExpCellFilter as _CellFilter
    except ImportError:
        from ase.constraints import ExpCellFilter as _CellFilter

from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS, FIRE, LBFGS
from ase.units import GPa as _GPA
from ase.units import fs as _FS

OptimizerName = Literal["FIRE", "BFGS", "LBFGS"]
MDEnsemble = Literal["NVT-Langevin", "NVE-VelocityVerlet"]

_OPTIMIZERS: dict[str, type] = {"FIRE": FIRE, "BFGS": BFGS, "LBFGS": LBFGS}


def _snapshot(atoms: Atoms) -> Atoms:
    """Calculator-free copy of *atoms* (positions, cell, constraints) for trajectories."""
    snap = atoms.copy()
    snap.info = {}
    return snap


# ---------------------------------------------------------------------------
# Single point
# ---------------------------------------------------------------------------


def run_single_point(atoms: Atoms, calculator: Any) -> dict[str, Any]:
    """Energy, forces (and stress when periodic) for a fixed geometry."""
    atoms = copy.deepcopy(atoms)
    atoms.calc = calculator

    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    max_force = float(np.max(np.linalg.norm(forces, axis=1)))
    n_atoms = len(atoms)

    stress_gpa: list[float] | None = None
    if all(atoms.get_pbc()):
        try:
            stress_gpa = (atoms.get_stress(voigt=True) / _GPA).tolist()
        except Exception:
            stress_gpa = None

    return {
        "energy": energy,
        "energy_per_atom": energy / n_atoms,
        "n_atoms": n_atoms,
        "forces": forces.tolist(),
        "max_force": max_force,
        "stress_gpa": stress_gpa,
    }


# ---------------------------------------------------------------------------
# Geometry optimisation
# ---------------------------------------------------------------------------


def run_optimization(
    atoms: Atoms,
    calculator: Any,
    optimizer: OptimizerName = "FIRE",
    fmax: float = 0.05,
    max_steps: int = 500,
    relax_cell: bool = False,
    pressure_gpa: float = 0.0,
    step_callback: Callable[[dict[str, Any]], None] | None = None,
    frame_callback: Callable[[Atoms, dict[str, Any]], None] | None = None,
) -> tuple[Atoms, list[dict[str, Any]]]:
    """Relax *atoms*; return (relaxed Atoms, per-step history).

    *step_callback* receives the scalar history entry of every step;
    *frame_callback* additionally receives a copy of the current geometry
    (used to build trajectories). Either may raise to abort the run.
    """
    atoms = copy.deepcopy(atoms)
    atoms.calc = calculator

    history: list[dict[str, Any]] = []

    system: Any = atoms
    if relax_cell:
        system = _CellFilter(atoms, scalar_pressure=pressure_gpa * _GPA)

    opt = _OPTIMIZERS[optimizer](system, logfile=None)

    def _record() -> None:
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        entry: dict[str, Any] = {
            "step": len(history),
            "energy": energy,
            "max_force": float(np.max(np.linalg.norm(forces, axis=1))),
            "volume": float(atoms.get_volume()) if all(atoms.get_pbc()) else float("nan"),
        }
        history.append(entry)
        if frame_callback is not None:
            frame_callback(_snapshot(atoms), entry)
        if step_callback is not None:
            step_callback(entry)

    opt.attach(_record)
    opt.run(fmax=fmax, steps=max_steps)
    if not history:  # safety net for very old ASE versions
        _record()

    return atoms, history


# ---------------------------------------------------------------------------
# Molecular dynamics
# ---------------------------------------------------------------------------


def run_md(
    atoms: Atoms,
    calculator: Any,
    ensemble: MDEnsemble = "NVT-Langevin",
    temperature_k: float = 300.0,
    timestep_fs: float = 1.0,
    n_steps: int = 1000,
    friction: float = 0.01,
    log_interval: int = 1,
    step_callback: Callable[[dict[str, Any]], None] | None = None,
    frame_callback: Callable[[Atoms, dict[str, Any]], None] | None = None,
) -> tuple[Atoms, list[dict[str, Any]]]:
    """Run MD; return (final Atoms, per-frame history).

    Callbacks are invoked every *log_interval* steps (see :func:`run_optimization`).
    """
    atoms = copy.deepcopy(atoms)
    atoms.calc = calculator

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_k)
    Stationary(atoms)

    history: list[dict[str, Any]] = []
    dt = timestep_fs * _FS

    if ensemble == "NVT-Langevin":
        dyn: Any = Langevin(
            atoms,
            timestep=dt,
            temperature_K=temperature_k,
            friction=friction / _FS,
            fixcm=False,  # fixcm=True is deprecated in ASE >= 3.28 (biased NVT sampling)
            logfile=None,
        )
    else:
        dyn = VelocityVerlet(atoms, timestep=dt, logfile=None)

    def _record() -> None:
        step = dyn.nsteps
        epot = float(atoms.get_potential_energy())
        ekin = float(atoms.get_kinetic_energy())
        entry: dict[str, Any] = {
            "step": step,
            "time_fs": step * timestep_fs,
            "energy": epot,
            "kinetic_energy": ekin,
            "total_energy": epot + ekin,
            "temperature_k": float(atoms.get_temperature()),
        }
        history.append(entry)
        if frame_callback is not None:
            frame_callback(_snapshot(atoms), entry)
        if step_callback is not None:
            step_callback(entry)

    dyn.attach(_record, interval=max(1, int(log_interval)))
    dyn.run(n_steps)
    if not history:
        _record()

    return atoms, history


# ---------------------------------------------------------------------------
# Equation of state
# ---------------------------------------------------------------------------


def run_eos(
    atoms: Atoms,
    calculator: Any,
    strain: float = 0.06,
    n_points: int = 7,
    eos: str = "birchmurnaghan",
    point_callback: Callable[[int, int, float], None] | None = None,
) -> dict[str, Any]:
    """Volume scan + EOS fit. Returns volumes, energies, V0, E0, B0 (GPa)."""
    from ase.eos import EquationOfState

    base = copy.deepcopy(atoms)
    cell0 = base.get_cell()
    volumes: list[float] = []
    energies: list[float] = []

    factors = np.linspace(1.0 - strain, 1.0 + strain, int(n_points))
    for i, f in enumerate(factors):
        a = copy.deepcopy(base)
        a.set_cell(cell0 * f ** (1.0 / 3.0), scale_atoms=True)
        a.calc = calculator
        v = float(a.get_volume())
        e = float(a.get_potential_energy())
        volumes.append(v)
        energies.append(e)
        if point_callback is not None:
            point_callback(i + 1, int(n_points), v)

    result: dict[str, Any] = {
        "volumes": volumes,
        "energies": energies,
        "n_atoms": len(base),
        "eos": eos,
        "v0": None,
        "e0": None,
        "b0_gpa": None,
        "fit_volumes": None,
        "fit_energies": None,
    }
    try:
        fit = EquationOfState(volumes, energies, eos=eos)
        v0, e0, b = fit.fit()
        result["v0"] = float(v0)
        result["e0"] = float(e0)
        result["b0_gpa"] = float(b / _GPA)
        vv = np.linspace(min(volumes), max(volumes), 120)
        result["fit_volumes"] = vv.tolist()
        result["fit_energies"] = [float(x) for x in fit.func(vv, *fit.eos_parameters)]
    except Exception:
        pass
    return result
