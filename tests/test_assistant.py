"""
AI assistant: tool execution and prompt context, without calling the Claude API.

    pytest -q tests/test_assistant.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from modules import assistant as A  # noqa: E402

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
HARNESS = str(Path(__file__).with_name("_assistant_harness.py"))
os.environ.setdefault("CMN_MACE_WORKSPACE", tempfile.mkdtemp(prefix="cmn_ws_assist_"))


def run_tools(calls):
    os.environ["CMN_TOOL_CALLS"] = json.dumps(calls)
    at = AppTest.from_file(HARNESS, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at.session_state["_out"]


def test_tool_schemas_are_well_formed():
    names = [tool["name"] for tool in A.TOOLS]
    assert len(names) == len(set(names))
    assert set(names) == set(A._EXECUTORS)
    for tool in A.TOOLS:
        assert tool["input_schema"]["type"] == "object"
        assert tool["description"]
    assert A.DEFAULT_MODEL in A.MODELS and A.DEFAULT_EFFORT in A.EFFORTS


def test_parameters_structure_and_script_tools():
    out = run_tools([
        ["load_example", {"key": "pt111"}],
        ["set_parameters", {"params": {"mode": "optimization", "fmax": 0.02, "relax_cell": False}}],
        ["modify_structure", {"operation": "supercell", "nx": 2, "ny": 1, "nz": 1}],
        ["inspect_structure", {}],
        ["generate_script", {"include_slurm": True}],
        ["set_model", {"model_key": "mace-off-medium", "dispersion": True}],
    ])
    assert out["0:load_example"]["result"]["type"] == "slab" and not out["0:load_example"]["is_error"]
    assert out["sim"]["fmax"] == pytest.approx(0.02) and out["sim"]["mode"] == "optimization"
    assert out["2:modify_structure"]["result"]["n_atoms"] == 72
    assert out["formula"] == "Pt72"
    inspect = out["3:inspect_structure"]["result"]
    assert inspect["type"] == "slab" and inspect["suggested"]["relax_cell"] is False
    card = out["4:generate_script"]["card"]
    assert "fmax=0.02" in card["code"] and "#SBATCH" in card["code"]
    assert out["model_cfg"]["model_key"] == "mace-off-medium"
    assert out["model_cfg"]["dispersion"] is False  # MACE-OFF: dispersion forced off
    assert "Pt72" in out["context"] and "Simulation parameters" in out["context"]


def test_tool_errors_are_reported_not_raised():
    out = run_tools([
        ["set_parameters", {"params": {"bogus": 1}}],
        ["set_parameters", {"params": {"optimizer": "ADAM"}}],
        ["modify_structure", {"operation": "vacuum", "vacuum": 10}],   # no structure loaded
        ["submit_job", {}],                                             # no structure / calculator
        ["get_job", {"job_id": "does-not-exist"}],
        ["nonexistent_tool", {}],
    ])
    for key, entry in out.items():
        if ":" in key:
            assert entry["is_error"], key
            assert "error" in entry["result"]
            assert entry["card"]["ok"] is False
    assert "unknown parameter" in out["0:set_parameters"]["result"]["error"]
    assert "no calculator" in out["3:submit_job"]["result"]["error"] or "no structure" in out["3:submit_job"]["result"]["error"]


def test_list_jobs_tool_reads_workspace():
    out = run_tools([["list_jobs", {"limit": 5}]])
    assert isinstance(out["0:list_jobs"]["result"], list)
    assert "Recent jobs" in out["context"]


def test_i18n_has_a_title_for_every_tool():
    from modules import i18n

    for tool in A.TOOLS:
        assert f"assistant.tool.{tool['name']}" in i18n._EN
