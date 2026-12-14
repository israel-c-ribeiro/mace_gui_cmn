"""
Headless UI tests with Streamlit's AppTest — every page, language and theme.

    pytest -q tests/test_ui.py
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from modules.structure import build_example  # noqa: E402

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
HARNESS = str(Path(__file__).with_name("_page_harness.py"))
PAGES = ["home", "structure", "run", "batch", "jobs", "scripts", "assistant", "about"]

# Pages read the workspace; keep the tests away from the user's real one.
os.environ["CMN_MACE_WORKSPACE"] = tempfile.mkdtemp(prefix="cmn_ws_ui_")


def make(page: str, lang: str = "en", theme: str = "dark", **session):
    os.environ["CMN_PAGE"] = page
    at = AppTest.from_file(HARNESS, default_timeout=120)
    at.session_state["lang"] = lang
    at.session_state["theme"] = theme
    for k, v in session.items():
        at.session_state[k] = v
    return at


def assert_clean(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("lang", list(config.LANGUAGES))
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, lang, theme):
    assert_clean(make(page, lang, theme).run())


def test_load_example_structure():
    at = make("structure").run()
    next(b for b in at.button if b.key == "ex_pt111").click().run()
    assert_clean(at)
    assert at.session_state["structure_type"] == "slab"
    assert any("Pt36" in m.value for m in at.markdown)


def test_run_page_script_preview_follows_structure():
    at = make("run", atoms=build_example("si_diamond"), structure_filename="si.vasp",
              structure_type="bulk").run()
    assert_clean(at)
    assert any('read("si.vasp")' in c.value for c in at.code)


def test_task_switch_and_param_sync():
    at = make("run", atoms=build_example("si_diamond"), structure_filename="si.vasp",
              structure_type="bulk").run()
    for mode in ["md", "eos", "single_point", "optimization"]:
        seg = next(s for s in at.get("button_group") if s.key == "sim_mode")
        seg.set_value(mode).run()
        assert_clean(at)
        assert at.session_state["sim"]["mode"] == mode
    next(n for n in at.number_input if n.key == "sim_fmax").set_value(0.0123).run()
    assert at.session_state["sim"]["fmax"] == pytest.approx(0.0123)


def test_script_studio_reflects_parameters():
    sim = copy.deepcopy(config.DEFAULT_SIM_PARAMS)
    sim.update(mode="md", n_steps=123)
    at = make("scripts", atoms=build_example("nacl"), structure_filename="nacl.cif",
              structure_type="bulk", sim=sim).run()
    assert_clean(at)
    assert any("dyn.run(123)" in c.value for c in at.code)


def test_recipe_applies_parameters():
    at = make("home").run()
    next(b for b in at.button if b.key == "recipe_md_room").click().run()
    assert_clean(at)
    assert at.session_state["sim"]["mode"] == "md"
    assert at.session_state["sim"]["n_steps"] == 1000


def test_language_switch():
    at = make("home").run()
    next(s for s in at.get("button_group") if s.key == "_lang_control").set_value("pt").run()
    assert_clean(at)
    assert at.session_state["lang"] == "pt"
    assert any("Como funciona" in m.value for m in at.markdown)


def test_theme_toggle():
    at = make("home").run()
    next(b for b in at.button if b.label in ("☀️", "🌙")).click().run()
    assert_clean(at)
    assert at.session_state["theme"] == "light"


def test_script_bundle_filename_matches_script():
    """A structure name with an unknown extension is bundled as .extxyz and read as such."""
    at = make("scripts", atoms=build_example("cu_fcc"), structure_filename="cu.dat", structure_type="bulk").run()
    assert_clean(at)
    assert any('read("cu.extxyz")' in c.value for c in at.code)
    assert any("cu.extxyz" in c.value for c in at.caption)
