"""Exercises the assistant's tools inside a Streamlit session (AppTest), without any API call."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import streamlit as st  # noqa: E402

from modules import assistant as A  # noqa: E402
from modules import state  # noqa: E402

state.init()
out = {}
calls = json.loads(os.environ.get("CMN_TOOL_CALLS", "[]"))
for i, (name, inp) in enumerate(calls):
    result, card, is_error = A.execute_tool(name, inp)
    out[f"{i}:{name}"] = {"result": json.loads(result), "card": card, "is_error": is_error}
out["context"] = A.context_summary()
out["sim"] = dict(state.sim())
out["model_cfg"] = dict(state.model_cfg())
out["formula"] = state.atoms().get_chemical_formula() if state.atoms() is not None else None
st.session_state["_out"] = out
