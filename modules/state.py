"""
Session-state bootstrap and small helpers shared by all pages.

All cross-page data lives in ``st.session_state`` under a handful of keys:

``atoms`` / ``atoms_original`` / ``structure_filename`` / ``structure_type``
    The active structure (and the pristine copy for *Reset*).
``sim``
    Dict of simulation parameters — the single source of truth used by both
    the *Run* page and *Script Studio*.
``model_cfg``
    Dict describing the MACE calculator selection (model, device, dtype…).
``calc_signature``
    Tuple identifying the currently *loaded* calculator, or ``None``.
``slurm``
    Dict of SLURM resource settings.
``runs``
    List of dicts summarising completed runs in this session.
``results``
    Dict keyed by mode with the latest results payload.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any

import streamlit as st

import config

_DEFAULTS: dict[str, Any] = {
    "atoms": None,
    "atoms_original": None,
    "structure_filename": None,
    "structure_type": None,
    "sim": None,
    "model_cfg": None,
    "calc_signature": None,
    "slurm": None,
    "runs": [],
    "results": {},
    "batch_results": None,
    "theme": None,
}


def init() -> None:
    """Populate ``st.session_state`` with defaults (idempotent)."""
    for k, v in _DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = copy.deepcopy(v)
    if st.session_state["sim"] is None:
        st.session_state["sim"] = copy.deepcopy(config.DEFAULT_SIM_PARAMS)
    if st.session_state["slurm"] is None:
        st.session_state["slurm"] = copy.deepcopy(config.DEFAULT_SLURM)
    if st.session_state["model_cfg"] is None:
        st.session_state["model_cfg"] = {
            "model_key": config.DEFAULT_MODEL,
            "custom_path": "",
            "device": "auto",
            "dtype": "float64",
            "dispersion": False,
        }


# ── Accessors ──────────────────────────────────────────────────────────────


def sim() -> dict[str, Any]:
    return st.session_state["sim"]


def model_cfg() -> dict[str, Any]:
    return st.session_state["model_cfg"]


def slurm() -> dict[str, Any]:
    return st.session_state["slurm"]


def atoms():
    return st.session_state["atoms"]


def has_structure() -> bool:
    return st.session_state["atoms"] is not None


def structure_type() -> str | None:
    return st.session_state["structure_type"]


def set_structure(atoms, filename: str, kind: str, *, keep_original: bool = True) -> None:
    """Store a new active structure (and its pristine copy)."""
    st.session_state["atoms"] = atoms
    st.session_state["structure_filename"] = filename
    st.session_state["structure_type"] = kind
    if keep_original:
        st.session_state["atoms_original"] = copy.deepcopy(atoms)
    # A new structure invalidates previous results
    st.session_state["results"] = {}


def update_structure(atoms, kind: str) -> None:
    """Replace the active structure after a tool operation (keeps original)."""
    st.session_state["atoms"] = atoms
    st.session_state["structure_type"] = kind
    st.session_state["results"] = {}


def reset_structure() -> None:
    orig = st.session_state["atoms_original"]
    if orig is not None:
        st.session_state["atoms"] = copy.deepcopy(orig)
        st.session_state["results"] = {}


def apply_sim_params(params: dict[str, Any]) -> None:
    """Merge a preset/recipe into the shared simulation parameters."""
    st.session_state["sim"].update(params)


def resolved_model_id() -> str:
    """Return the string passed to ``mace_mp(model=…)``."""
    cfg = model_cfg()
    if cfg["model_key"] == "custom":
        return cfg["custom_path"].strip()
    return config.MACE_MODELS[cfg["model_key"]]["mace_id"]


def model_loader() -> str:
    """Return the loader kind for the selected model: mace_mp, mace_off or path."""
    cfg = model_cfg()
    return config.MACE_MODELS.get(cfg["model_key"], {}).get("loader", "mace_mp")


def calc_signature() -> tuple:
    """Signature of the calculator described by the current settings."""
    from modules.calculator import detect_device

    cfg = model_cfg()
    device = detect_device() if cfg["device"] == "auto" else cfg["device"]
    return (resolved_model_id(), model_loader(), device, cfg["dtype"], bool(cfg["dispersion"]))


def calc_ready() -> bool:
    return st.session_state["calc_signature"] is not None


# ── Results & run history ──────────────────────────────────────────────────


def set_result(mode: str, payload: dict[str, Any]) -> None:
    st.session_state["results"][mode] = payload


def get_result(mode: str) -> dict[str, Any] | None:
    return st.session_state["results"].get(mode)


def log_run(mode: str, formula: str, n_atoms: int, headline: str) -> None:
    """Append a run summary to the session history (most recent first)."""
    st.session_state["runs"].insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "mode": mode,
            "formula": formula,
            "n_atoms": n_atoms,
            "headline": headline,
        },
    )
    del st.session_state["runs"][12:]
