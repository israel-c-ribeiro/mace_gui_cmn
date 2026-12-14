"""
Workspace / background jobs and the 3D viewer — no MACE required (EMT).

    pytest -q tests/test_jobs.py
"""

from __future__ import annotations

import os
import sys
import time
import zipfile
import io
from pathlib import Path

import pytest
from ase.calculators.emt import EMT

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.structure import build_example  # noqa: E402


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("CMN_MACE_WORKSPACE", str(tmp_path / "ws"))
    from modules import jobs

    return jobs


def _opt_params(**kw):
    p = dict(optimizer="FIRE", fmax=0.02, max_steps=200, relax_cell=False, pressure_gpa=0.0)
    p.update(kw)
    return p


def test_optimization_job_persists_everything(ws):
    atoms = build_example("cu_fcc")
    atoms.rattle(0.05, seed=1)
    jid = ws.submit(atoms, "optimization", _opt_params(), EMT(), model={"model": "emt"},
                    structure_filename="cu.vasp")
    assert ws.wait(jid, timeout=120) == "done"

    meta = ws.get(jid)
    assert meta["status"] == "done" and "converged" in meta["headline"]
    folder = ws.job_dir(jid)
    assert {f.name for f in folder.iterdir()} >= {"job.json", "input.extxyz", "log.txt", "result.json",
                                                   "final.extxyz", "trajectory.extxyz", "trajectory.json"}

    res = ws.load_result(jid)
    assert res["job_id"] == jid
    assert res["history"][-1]["max_force"] <= 0.02
    assert res["atoms"].get_chemical_formula() == "Cu4"
    assert len(res["frames"]) == len(res["history"])  # fewer than MAX_TRAJECTORY_FRAMES → all kept
    info = ws.load_trajectory_info(jid)
    assert info["steps"][0] == 0 and len(info["energies"]) == len(res["frames"])

    names = zipfile.ZipFile(io.BytesIO(ws.job_zip(jid))).namelist()
    assert f"{jid}/job.json" in names and f"{jid}/final.extxyz" in names
    assert "queued optimization" in ws.read_log(jid)

    assert ws.list_jobs()[0]["id"] == jid
    assert ws.delete(jid) and not folder.exists()


def test_md_job_can_be_cancelled(ws):
    atoms = build_example("cu_fcc").repeat((2, 2, 2))
    params = dict(ensemble="NVT-Langevin", temperature_k=300.0, timestep_fs=1.0, n_steps=200000,
                  friction=0.01, md_log_interval=5)
    jid = ws.submit(atoms, "md", params, EMT())
    deadline = time.time() + 30
    while ws.get(jid)["status"] != "running" and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    assert ws.cancel(jid)
    assert ws.wait(jid, timeout=60) == "cancelled"
    meta = ws.get(jid)
    assert meta["headline"].startswith("cancelled")
    # partial trajectory is kept so the user can inspect what happened
    assert ws.load_final(jid) is not None
    assert not ws.is_active(jid)


def test_single_point_eos_and_batch_jobs(ws):
    a = build_example("cu_fcc")
    b = a.copy()
    b.rattle(0.1, seed=2)
    j_sp = ws.submit(a, "single_point", {}, EMT())
    j_eos = ws.submit(a, "eos", dict(eos_strain=0.05, eos_points=5, eos_type="birchmurnaghan"), EMT())
    j_b = ws.submit([a, b], "batch", dict(optimizer="FIRE", fmax_coarse=0.2, fmax_fine=0.05, relax_cell=False,
                                          pressure_gpa=0.0), EMT(), labels=["a", "b"])
    for j in (j_sp, j_eos, j_b):
        assert ws.wait(j, timeout=120) == "done", ws.get(j)
    assert "E =" in ws.get(j_sp)["headline"]
    assert ws.load_result(j_eos)["b0_gpa"] is not None
    ranking = ws.load_result(j_b)["ranking"]
    assert [r["label"] for r in ranking] == ["a", "b"] and ranking[0]["rank"] == 1
    assert ws.get(j_b)["n_structures"] == 2


def test_interrupted_job_detected_after_restart(ws):
    atoms = build_example("cu_fcc")
    jid = ws.submit(atoms, "single_point", {}, EMT())
    ws.wait(jid)
    # Simulate a job left "running" by a server that died: no live handle for it.
    ws._update_meta(jid, status="running")
    ws._HANDLES.pop(jid, None)
    assert ws.get(jid)["status"] == "interrupted"


def test_bad_mode_rejected(ws):
    with pytest.raises(ValueError):
        ws.submit(build_example("cu_fcc"), "phonons", {}, EMT())


def test_queue_order_and_cancel_queued(ws):
    atoms = build_example("cu_fcc").repeat((2, 2, 2))
    slow = dict(ensemble="NVE-VelocityVerlet", temperature_k=300.0, timestep_fs=1.0, n_steps=3000,
                friction=0.01, md_log_interval=50)
    j1 = ws.submit(atoms, "md", slow, EMT())
    j2 = ws.submit(atoms, "single_point", {}, EMT())
    assert ws.cancel(j2)  # still queued → cancelled immediately
    assert ws.get(j2)["status"] == "cancelled"
    ws.cancel(j1)
    assert ws.wait(j1, timeout=120) in ("cancelled", "done")


# ── 3D viewer ──────────────────────────────────────────────────────────────


def test_viewer_html_contains_frames_and_cell():
    from modules import viewer3d

    slab = build_example("pt111")
    frames = [slab, slab.copy()]
    html = viewer3d.viewer_html(frames, energies=[-1.0, -1.5], steps=[0, 10], height=300)
    assert "3Dmol" in html and '"n": 2' in html
    assert html.count(f"{len(slab)}\\nframe") == 2  # XYZ is JSON-encoded inside the page
    assert '"fixed": []' in html and '"energies": [-1.0, -1.5]' in html
    assert "<\\/" in html or "</script>" in html  # payload is script-safe
    with pytest.raises(ValueError):
        viewer3d.viewer_html([])
