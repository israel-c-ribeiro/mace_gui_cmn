"""
Core tests — no MACE required.

ASE's EMT calculator stands in for MACE so every code path (structure tools,
simulations, batch, code generation) can run in CI in a few seconds.

    pytest -q
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ase.calculators.emt import EMT

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from modules import codegen as C  # noqa: E402
from modules import i18n  # noqa: E402
from modules import simulation as sim  # noqa: E402
from modules import structure as S  # noqa: E402
from modules.batch import batch_relax_and_rank  # noqa: E402


@pytest.fixture(scope="module")
def calc():
    return EMT()


# ── i18n ───────────────────────────────────────────────────────────────────


def test_i18n_keys_match_english():
    assert all(not v for v in i18n.missing_keys().values()), i18n.missing_keys()
    for lang, table in i18n.TRANSLATIONS.items():
        assert not set(table) - set(i18n._EN), f"{lang} has keys unknown to EN"


def test_i18n_placeholders_match_english():
    for lang, table in i18n.TRANSLATIONS.items():
        for key, text in table.items():
            ref = set(re.findall(r"\{(\w+)", i18n._EN[key]))
            assert set(re.findall(r"\{(\w+)", text)) == ref, f"{lang}:{key}"


# ── Structures ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", list(S.EXAMPLES))
def test_examples_build_and_classify(key):
    atoms = S.build_example(key)
    assert S.classify_structure(atoms) == S.EXAMPLES[key]["kind"]
    assert S.get_structure_summary(atoms)["n_atoms"] == len(atoms)


@pytest.mark.parametrize("fmt", ["vasp", "cif", "extxyz", "xyz"])
def test_export_import_roundtrip(fmt):
    atoms = S.build_example("cu_fcc")
    data = S.export_structure(atoms, fmt)
    back = S.load_structure(data, f"structure.{fmt}")
    assert len(back) == len(atoms)


def test_parse_pasted_poscar():
    atoms = S.build_example("nacl")
    text = S.export_structure(atoms, "vasp").decode()
    assert len(S.parse_structure_text(text, "vasp")) == len(atoms)


def test_structure_tools():
    slab = S.build_example("pt111")
    assert len(S.make_supercell(slab, (2, 2, 1))) == 4 * len(slab)
    z_layers = np.unique(np.round(slab.get_positions()[:, 2], 3))
    fixed = S.fix_atoms_below(slab, float(z_layers[2]) - 0.01)
    assert S.n_fixed_atoms(fixed) == 18  # two bottom 3×3 layers
    assert S.n_fixed_atoms(S.clear_constraints(fixed)) == 0
    assert S.add_vacuum(slab, 15.0).get_cell()[2, 2] > slab.get_cell()[2, 2]


# ── Simulations ────────────────────────────────────────────────────────────


def test_single_point(calc):
    atoms = S.build_example("cu_fcc")
    res = sim.run_single_point(atoms, calc)
    assert len(res["forces"]) == len(atoms)
    assert res["stress_gpa"] is not None


@pytest.mark.parametrize("optimizer,relax_cell", [("FIRE", True), ("BFGS", False), ("LBFGS", False)])
def test_optimization(calc, optimizer, relax_cell):
    atoms = S.build_example("cu_fcc")
    atoms.rattle(0.05, seed=1)
    _, history = sim.run_optimization(atoms, calc, optimizer, fmax=0.05, max_steps=200, relax_cell=relax_cell)
    assert history[0]["step"] == 0
    assert history[-1]["max_force"] <= 0.05


@pytest.mark.parametrize("ensemble", config.MD_ENSEMBLES)
def test_md(calc, ensemble):
    atoms = S.build_example("cu_fcc")
    _, history = sim.run_md(atoms, calc, ensemble=ensemble, temperature_k=300, timestep_fs=2.0,
                            n_steps=20, log_interval=5)
    assert history[-1]["step"] == 20
    assert "total_energy" in history[-1]


def test_eos(calc):
    res = sim.run_eos(S.build_example("cu_fcc"), calc, strain=0.05, n_points=7)
    assert res["b0_gpa"] is not None and 50 < res["b0_gpa"] < 250


def test_batch(calc):
    a = S.build_example("cu_fcc")
    b = a.copy()
    b.rattle(0.1, seed=2)
    df = batch_relax_and_rank([a, b], ["a", "b"], calc, fmax_coarse=0.2, fmax_fine=0.05,
                              max_steps_coarse=50, max_steps_fine=100, relax_cell=False)
    assert isinstance(df, pd.DataFrame) and len(df) == 2
    assert df.index.name == "rank" and df["e_rel_ev"].min() == 0.0


# ── Code generation ────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", config.SIM_MODES)
@pytest.mark.parametrize("relax_cell", [True, False])
@pytest.mark.parametrize("ensemble", config.MD_ENSEMBLES)
def test_generated_script_compiles(mode, relax_cell, ensemble):
    params = dict(config.DEFAULT_SIM_PARAMS, relax_cell=relax_cell, ensemble=ensemble)
    code = C.generate_script("s.vasp", "medium", "auto", "float64", mode, dispersion=True, params=params)
    compile(code, f"run_{mode}.py", "exec")


@pytest.mark.parametrize("relax_cell", [True, False])
def test_batch_script_compiles(relax_cell):
    compile(C.generate_batch_script("structures/*.vasp", "medium", "auto", "float32", relax_cell=relax_cell),
            "run_batch.py", "exec")


@pytest.mark.parametrize("env_kind", ["conda", "venv", "module"])
def test_slurm(env_kind):
    text = C.generate_slurm(env_kind=env_kind, use_gpu=env_kind == "conda", email="a@b.c",
                            extra_modules="gcc/12\nmodule load foo")
    assert text.startswith("#!/bin/bash") and "python run_mace.py" in text
    assert ("--gres=gpu:1" in text) == (env_kind == "conda")


def test_bundle_zip():
    data = C.make_bundle({"a.py": "print(1)", "b.bin": b"\x00\x01"})
    assert set(zipfile.ZipFile(io.BytesIO(data)).namelist()) == {"a.py", "b.bin"}


@pytest.mark.parametrize("mode", config.SIM_MODES)
def test_generated_script_runs(tmp_path, mode):
    """Execute the generated script with EMT swapped in for MACE."""
    atoms = S.build_example("cu_fcc")
    atoms.rattle(0.05, seed=3)
    (tmp_path / "s.vasp").write_bytes(S.export_structure(atoms, "vasp"))
    params = dict(config.DEFAULT_SIM_PARAMS, n_steps=10, max_steps=30, eos_points=5)
    code = C.generate_script("s.vasp", "medium", "cpu", "float64", mode, params=params)
    code = code.replace(
        "import torch\n",
        "class torch:\n    class cuda:\n        @staticmethod\n        def is_available():\n            return False\n",
    )
    code = code.replace("from mace.calculators import mace_mp",
                        "from ase.calculators.emt import EMT\nmace_mp = lambda **kw: EMT()")
    script = tmp_path / f"run_{mode}.py"
    script.write_text(code, encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, script.name], cwd=tmp_path, capture_output=True, text=True,
                          timeout=300, env=env, encoding="utf-8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Done in" in proc.stdout


# ── Model loaders (cleanup round) ──────────────────────────────────────────


@pytest.mark.parametrize("loader,needle", [
    ("mace_mp", "mace_mp("),
    ("mace_off", "mace_off(model='medium'"),
    ("path", "MACECalculator(model_paths="),
])
def test_generated_script_loaders(loader, needle):
    model = r"C:\models\my.model" if loader == "path" else "medium"
    code = C.generate_script("s.vasp", model, "auto", "float32", "optimization", dispersion=True, loader=loader)
    compile(code, "run.py", "exec")
    assert needle in code
    assert ("TorchDFTD3Calculator" in code) == (loader == "path")  # mace_mp handles D3 itself
    batch = C.generate_batch_script("*.vasp", model, "cpu", "float64", loader=loader)
    compile(batch, "run_batch.py", "exec")
    assert needle in batch


def test_model_catalogue_has_loaders():
    assert {m["loader"] for m in config.MACE_MODELS.values()} == {"mace_mp", "mace_off", "path"}
    assert config.MACE_MODELS["custom"]["loader"] == "path"
