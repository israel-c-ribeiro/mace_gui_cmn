"""
AI assistant: a Claude-powered chat that knows the current workspace and can
act on it through tools, one card per action (parameters changed, structure
edited, job submitted, script generated …).

Design
------
* The API key is never written to disk by the app. It is resolved from, in
  order: the key typed in the Assistant page (session only), Streamlit
  secrets (``.streamlit/secrets.toml``, git-ignored), the ``ANTHROPIC_API_KEY``
  environment variable, or an ``ant auth login`` profile picked up by the SDK.
* A manual tool loop (``while stop_reason == "tool_use"``) so that every tool
  call can be shown to the user as an action card and executed inside the
  Streamlit script thread, where the session state lives.
* The stable part of the system prompt is cached; the volatile workspace
  snapshot comes after it.
"""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st

import config
from modules import jobs, state
from modules.codegen import generate_script, generate_slurm
from modules.i18n import t
from modules.structure import (
    EXAMPLES,
    add_vacuum,
    build_example,
    classify_structure,
    clear_constraints,
    fix_atoms_below,
    get_structure_summary,
    make_supercell,
    suggest_parameters,
)

try:
    import anthropic as _anthropic

    SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    _anthropic = None
    SDK_AVAILABLE = False

MODELS: dict[str, str] = {
    "claude-opus-5-5": "Claude Opus 5.5 (recommended)",
    "claude-sonnet-5-5": "Claude Sonnet 5.5 (faster)",
    "claude-haiku-5-5": "Claude Haiku 5.5 (cheapest)",
}
DEFAULT_MODEL = "claude-opus-5-5"
EFFORTS = ["low", "medium", "high"]
DEFAULT_EFFORT = "medium"
MAX_TOOL_ROUNDS = 8

_KEY_SESSION = "_anthropic_api_key"
CHAT_KEY = "chat_display"       # what the page renders
API_KEY_HISTORY = "chat_api"    # what is sent back to the API


# ── Credentials ────────────────────────────────────────────────────────────


def api_key_source() -> tuple[str | None, str]:
    """Return ``(key_or_None, source)``; source ∈ session/secrets/env/profile/none."""
    key = st.session_state.get(_KEY_SESSION)
    if key:
        return key, "session"
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")  # type: ignore[attr-defined]
    except Exception:
        key = None
    if key:
        return str(key), "secrets"
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key, "env"
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or _has_cli_profile():
        return None, "profile"
    return None, "none"


def _has_cli_profile() -> bool:
    cfg = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.isdir(os.path.join(cfg, "anthropic"))


def set_session_key(key: str) -> None:
    st.session_state[_KEY_SESSION] = key.strip() or None


def make_client():
    """Anthropic client from the resolved credentials (None if nothing is configured)."""
    if not SDK_AVAILABLE:
        return None
    key, source = api_key_source()
    if source == "none":
        return None
    return _anthropic.Anthropic(api_key=key) if key else _anthropic.Anthropic()


# ── Workspace snapshot for the system prompt ───────────────────────────────


def context_summary() -> str:
    lines: list[str] = []
    atoms = state.atoms()
    if atoms is None:
        lines.append("Structure: none loaded.")
    else:
        s = get_structure_summary(atoms)
        kind = state.structure_type() or classify_structure(atoms)
        lines.append(
            f"Structure: {s['formula']} ({s['n_atoms']} atoms, {kind}), file {st.session_state.get('structure_filename')}; "
            f"cell lengths {[round(x, 3) for x in s['lengths']]} Å, angles {[round(x, 2) for x in s['angles']]}°, "
            f"volume {s['volume']:.2f} Å³, species {s['species']}, fixed atoms {s['n_fixed']}, pbc {s['pbc']}."
        )
    cfg = state.model_cfg()
    lines.append(
        f"Model: {cfg['model_key']} ({state.resolved_model_id() or 'no path'}, loader {state.model_loader()}), "
        f"device {cfg['device']}, dtype {cfg['dtype']}, D3 {cfg['dispersion']}; "
        f"calculator loaded: {state.calc_ready()}."
    )
    p = state.sim()
    lines.append("Simulation parameters: " + json.dumps(p, sort_keys=True))
    recent = jobs.list_jobs()[:8]
    if recent:
        lines.append("Recent jobs (newest first):")
        for m in recent:
            lines.append(f"  - {m['id']} | {m['mode']} | {m['status']} | {m['formula']} | {m.get('headline') or m.get('error') or ''}")
    else:
        lines.append("Recent jobs: none.")
    res = st.session_state.get("results") or {}
    for mode, payload in res.items():
        lines.append(f"Open result ({mode}): " + _result_digest(mode, payload))
    return "\n".join(lines)


def _result_digest(mode: str, res: dict[str, Any]) -> str:
    try:
        if mode == "single_point":
            return (f"E = {res['energy']:.6f} eV, {res['energy_per_atom']:.6f} eV/atom, Fmax = {res['max_force']:.4f} eV/Å"
                    + (f", stress GPa {[round(x, 3) for x in res['stress_gpa']]}" if res.get("stress_gpa") else ""))
        if mode == "optimization":
            h = res["history"]
            return (f"{len(h) - 1} steps, E {h[0]['energy']:.6f} → {h[-1]['energy']:.6f} eV, "
                    f"Fmax {h[0]['max_force']:.4f} → {h[-1]['max_force']:.4f} eV/Å (target {res['fmax']}), "
                    f"converged {h[-1]['max_force'] <= res['fmax']}")
        if mode == "md":
            h = res["history"]
            temps = [e["temperature_k"] for e in h]
            return (f"{len(h)} frames to {h[-1]['time_fs']:.0f} fs, T final {temps[-1]:.1f} K, "
                    f"T mean(2nd half) {sum(temps[len(temps) // 2:]) / max(1, len(temps) - len(temps) // 2):.1f} K, "
                    f"Epot final {h[-1]['energy']:.4f} eV")
        if mode == "eos":
            return f"V0 {res['v0']}, E0 {res['e0']}, B0 {res['b0_gpa']} GPa, {len(res['volumes'])} points, fit {res['eos']}"
        if mode == "batch":
            rows = res["ranking"]
            return f"{len(rows)} structures; best {rows[0]['label']} ({rows[0]['energy_ev']:.6f} eV); " + \
                ", ".join(f"{r['label']} ΔE={r['e_rel_ev']:.4f}" for r in rows[:8])
    except Exception:  # noqa: BLE001 — a digest must never break the chat
        pass
    return json.dumps({k: v for k, v in res.items() if k not in ("atoms", "frames", "forces")}, default=str)[:1500]


SYSTEM_STABLE = f"""You are the assistant built into {config.APP_NAME}, a Streamlit app from the CMN group (UMONS) \
that runs MACE machine-learning interatomic potentials through ASE. You help computational chemists and materials \
scientists: explain results, suggest sensible parameters, diagnose convergence problems, and operate the app for them.

The app has these pages: Structure (load / edit), Run (single point, relaxation, MD, equation of state; every run is a \
background job saved in the workspace), Batch (relax & rank many candidates), Jobs (all saved jobs), Script Studio \
(export run_mace.py + submit.slurm bundle). Models: MACE-MP-0 small/medium/large (MPtrj, PBE), MACE-MPA-0, MACE-OMAT-0 \
(OMat24, PBE), MACE-OFF23 (organic molecules), or a custom .model. Optional D3 dispersion.

Tools let you change parameters, change the model, load example structures, edit the structure (supercell, vacuum, \
freeze layers), submit a job with the current settings, read jobs and results, inspect the structure and generate \
scripts. Use them when the user asks you to do something; prefer explaining when they ask a question. Before \
submitting a job, make sure the parameters match what the user asked. Never claim an action happened unless the tool \
result confirms it. Report numbers with units; say what is a rough estimate.

Domain reminders: MACE-MP energies are PBE-like and not comparable across models; fmax 0.05 eV/Å is routine, \
0.01–0.02 for careful work; slabs and molecules should not relax the cell; MD timestep 0.5 fs with hydrogen, 1–2 fs \
otherwise; equation-of-state scans need a relaxed bulk cell first. Be concise and concrete.

Write in the language the user writes in."""


def build_system() -> list[dict[str, Any]]:
    return [
        {"type": "text", "text": SYSTEM_STABLE, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Current workspace snapshot:\n" + context_summary()},
    ]


# ── Tools ──────────────────────────────────────────────────────────────────

_PARAM_KEYS = sorted(config.DEFAULT_SIM_PARAMS)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "set_parameters",
        "description": "Change simulation parameters shared by the Run page and Script Studio. Keys: "
                       + ", ".join(_PARAM_KEYS) + ". mode ∈ single_point/optimization/md/eos; optimizer ∈ FIRE/BFGS/LBFGS;"
                       " ensemble ∈ NVT-Langevin/NVE-VelocityVerlet; eos_type ∈ birchmurnaghan/murnaghan/vinet/sj.",
        "input_schema": {
            "type": "object",
            "properties": {"params": {"type": "object", "description": "Subset of parameters to change."}},
            "required": ["params"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_model",
        "description": "Select the MACE model and compute options in the sidebar. The user must still click "
                       "'Load calculator' (or reload) before running; say so.",
        "input_schema": {
            "type": "object",
            "properties": {
                "model_key": {"type": "string", "enum": list(config.MACE_MODELS)},
                "custom_path": {"type": "string", "description": "Path to a .model file when model_key is 'custom'."},
                "dispersion": {"type": "boolean"},
                "dtype": {"type": "string", "enum": config.DTYPES},
                "device": {"type": "string", "enum": config.DEVICES},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "load_example",
        "description": "Load one of the built-in example structures as the active structure.",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string", "enum": list(EXAMPLES)}},
            "required": ["key"],
            "additionalProperties": False,
        },
    },
    {
        "name": "modify_structure",
        "description": "Edit the active structure: supercell (nx, ny, nz), add vacuum along z (vacuum Å), "
                       "fix_below (freeze atoms with z < z_cut Å), clear_constraints, or reset to the loaded file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {"type": "string", "enum": ["supercell", "vacuum", "fix_below", "clear_constraints", "reset"]},
                "nx": {"type": "integer", "minimum": 1}, "ny": {"type": "integer", "minimum": 1},
                "nz": {"type": "integer", "minimum": 1},
                "vacuum": {"type": "number"}, "z_cut": {"type": "number"},
            },
            "required": ["operation"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_structure",
        "description": "Full summary of the active structure plus suggested relaxation settings for its type.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "submit_job",
        "description": "Submit a background job with the current structure, model and parameters. Requires a loaded "
                       "calculator. Optionally set the mode first via 'mode'. Returns the job id.",
        "input_schema": {
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": config.SIM_MODES},
                           "name": {"type": "string", "description": "Short label for the job."}},
            "additionalProperties": False,
        },
    },
    {
        "name": "list_jobs",
        "description": "List saved jobs (newest first) with status and headline.",
        "input_schema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 50}},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_job",
        "description": "Metadata, parameters, log tail and result digest of one job.",
        "input_schema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "generate_script",
        "description": "Generate the standalone run_mace.py (and submit.slurm) for the current settings, optionally "
                       "for another mode. The code is shown to the user in a card; summarise it, do not repeat it.",
        "input_schema": {
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": config.SIM_MODES},
                           "include_slurm": {"type": "boolean"}},
            "additionalProperties": False,
        },
    },
]


class ToolError(Exception):
    """A tool could not do what was asked; the message goes back to the model."""


def _card(title: str, body: str, code: str | None = None, language: str = "python", ok: bool = True) -> dict:
    return {"title": title, "body": body, "code": code, "language": language, "ok": ok}


def _push_widgets(prefix: str, updates: dict[str, Any]) -> None:
    """Keep bound widgets in step with a store changed outside their callbacks."""
    for field, value in updates.items():
        key = f"{prefix}{field}"
        if key in st.session_state:
            st.session_state[key] = value


def _tool_set_parameters(inp: dict) -> tuple[Any, dict]:
    params = inp.get("params") or {}
    unknown = sorted(set(params) - set(config.DEFAULT_SIM_PARAMS))
    if unknown:
        raise ToolError(f"unknown parameter(s): {unknown}; allowed: {_PARAM_KEYS}")
    checks = {"mode": config.SIM_MODES, "optimizer": config.OPTIMIZERS, "ensemble": config.MD_ENSEMBLES,
              "eos_type": config.EOS_TYPES}
    clean: dict[str, Any] = {}
    for k, v in params.items():
        ref = config.DEFAULT_SIM_PARAMS[k]
        if k in checks and v not in checks[k]:
            raise ToolError(f"{k} must be one of {checks[k]}")
        try:
            clean[k] = type(ref)(v) if not isinstance(ref, bool) else bool(v)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"{k}: {exc}") from exc
    before = {k: state.sim()[k] for k in clean}
    state.apply_sim_params(clean)
    _push_widgets("sim_", clean)
    changes = "\n".join(f"- `{k}`: {before[k]} → **{v}**" for k, v in clean.items()) or "- (nothing changed)"
    return {"updated": clean, "all_params": state.sim()}, _card(t("assistant.tool.set_parameters"), changes)


def _tool_set_model(inp: dict) -> tuple[Any, dict]:
    cfg = state.model_cfg()
    allowed = {"model_key", "custom_path", "dispersion", "dtype", "device"}
    updates = {k: v for k, v in inp.items() if k in allowed}
    if "model_key" in updates and updates["model_key"] not in config.MACE_MODELS:
        raise ToolError(f"model_key must be one of {list(config.MACE_MODELS)}")
    if config.MACE_MODELS.get(updates.get("model_key", cfg["model_key"]), {}).get("loader") == "mace_off":
        updates["dispersion"] = False
    before = {k: cfg[k] for k in updates}
    cfg.update(updates)
    _push_widgets("cfg_", updates)
    changes = "\n".join(f"- `{k}`: {before[k]} → **{v}**" for k, v in updates.items()) or "- (nothing changed)"
    body = changes + "\n\n" + t("assistant.tool.set_model.reload")
    return {"model_cfg": cfg, "note": "The user must click Load calculator in the sidebar."}, \
        _card(t("assistant.tool.set_model"), body)


def _tool_load_example(inp: dict) -> tuple[Any, dict]:
    key = inp["key"]
    if key not in EXAMPLES:
        raise ToolError(f"unknown example {key!r}")
    atoms = build_example(key)
    kind = classify_structure(atoms)
    state.set_structure(atoms, f"{key}.vasp", kind)
    s = get_structure_summary(atoms)
    return {"loaded": key, "formula": s["formula"], "n_atoms": s["n_atoms"], "type": kind}, \
        _card(t("assistant.tool.load_example"), f"**{s['formula']}** · {s['n_atoms']} {t('common.atoms')} · {kind}")


def _tool_modify_structure(inp: dict) -> tuple[Any, dict]:
    atoms = state.atoms()
    if atoms is None:
        raise ToolError("no structure is loaded")
    op = inp["operation"]
    if op == "supercell":
        rep = (int(inp.get("nx", 1)), int(inp.get("ny", 1)), int(inp.get("nz", 1)))
        new = make_supercell(atoms, rep)
        desc = f"supercell {rep[0]}×{rep[1]}×{rep[2]}"
    elif op == "vacuum":
        vac = float(inp.get("vacuum", 10.0))
        new = add_vacuum(atoms, vac)
        desc = f"vacuum {vac:g} Å along z"
    elif op == "fix_below":
        if "z_cut" not in inp:
            raise ToolError("z_cut (Å) is required for fix_below")
        new = fix_atoms_below(atoms, float(inp["z_cut"]))
        desc = f"atoms with z < {float(inp['z_cut']):g} Å frozen"
    elif op == "clear_constraints":
        new = clear_constraints(atoms)
        desc = "constraints cleared"
    elif op == "reset":
        state.reset_structure()
        new = state.atoms()
        desc = "reset to the loaded structure"
    else:
        raise ToolError(f"unknown operation {op!r}")
    if op != "reset":
        state.update_structure(new, classify_structure(new))
    s = get_structure_summary(new)
    return {"operation": op, "formula": s["formula"], "n_atoms": s["n_atoms"], "n_fixed": s["n_fixed"]}, \
        _card(t("assistant.tool.modify_structure"), f"{desc} → **{s['formula']}** · {s['n_atoms']} {t('common.atoms')}"
              + (f" · {s['n_fixed']} fixed" if s["n_fixed"] else ""))


def _tool_inspect_structure(_: dict) -> tuple[Any, dict]:
    atoms = state.atoms()
    if atoms is None:
        raise ToolError("no structure is loaded")
    s = get_structure_summary(atoms)
    kind = state.structure_type() or classify_structure(atoms)
    s["type"] = kind
    s["suggested"] = suggest_parameters(kind)
    s["filename"] = st.session_state.get("structure_filename")
    body = (f"**{s['formula']}** · {s['n_atoms']} {t('common.atoms')} · {kind}\n\n"
            f"|a| {s['lengths'][0]:.3f}, |b| {s['lengths'][1]:.3f}, |c| {s['lengths'][2]:.3f} Å · "
            f"α {s['angles'][0]:.1f}°, β {s['angles'][1]:.1f}°, γ {s['angles'][2]:.1f}° · V {s['volume']:.2f} Å³")
    return s, _card(t("assistant.tool.inspect_structure"), body)


def _tool_submit_job(inp: dict) -> tuple[Any, dict]:
    atoms = state.atoms()
    if atoms is None:
        raise ToolError("no structure is loaded")
    sig = st.session_state.get("calc_signature")
    if sig is None:
        raise ToolError("no calculator is loaded; ask the user to click 'Load calculator' in the sidebar")
    from modules.calculator import get_calculator
    from views.jobmon import model_description

    if inp.get("mode"):
        state.apply_sim_params({"mode": inp["mode"]})
        _push_widgets("sim_", {"mode": inp["mode"]})
    p = state.sim()
    calc = get_calculator(*sig)
    jid = jobs.submit(atoms, p["mode"], p, calc, model=model_description(),
                      structure_filename=st.session_state.get("structure_filename"), name=inp.get("name"))
    st.session_state["active_job"] = jid
    mode_label = t("common.mode." + p["mode"])
    return {"job_id": jid, "mode": p["mode"], "status": "queued"}, \
        _card(t("assistant.tool.submit_job"), f"`{jid}` · {mode_label}")


def _tool_list_jobs(inp: dict) -> tuple[Any, dict]:
    limit = int(inp.get("limit") or 10)
    rows = [{k: m.get(k) for k in ("id", "mode", "status", "formula", "n_atoms", "created", "headline", "error")}
            for m in jobs.list_jobs()[:limit]]
    body = "\n".join(f"- `{r['id']}` · {r['status']} · {r['headline'] or r['error'] or ''}" for r in rows) or "—"
    return rows, _card(t("assistant.tool.list_jobs"), body)


def _tool_get_job(inp: dict) -> tuple[Any, dict]:
    meta = jobs.get(inp["job_id"])
    if meta is None:
        raise ToolError(f"job {inp['job_id']!r} not found")
    out: dict[str, Any] = dict(meta)
    res = jobs.load_result(meta["id"])
    if res is not None:
        out["result_digest"] = _result_digest(meta["mode"], res)
        if meta["mode"] in ("optimization", "md"):
            h = res["history"]
            out["history_tail"] = h[-5:]
    out["log_tail"] = jobs.read_log(meta["id"])[-2000:]
    out.pop("labels", None)
    body = f"`{meta['id']}` · {meta['status']} · {meta.get('headline') or meta.get('error') or ''}"
    if "result_digest" in out:
        body += f"\n\n{out['result_digest']}"
    return out, _card(t("assistant.tool.get_job"), body)


def _tool_generate_script(inp: dict) -> tuple[Any, dict]:
    p = dict(state.sim())
    if inp.get("mode"):
        p["mode"] = inp["mode"]
    cfg = state.model_cfg()
    code = generate_script(
        structure_filename=st.session_state.get("structure_filename") or "structure.vasp",
        model=state.resolved_model_id() or "medium", device=cfg["device"], dtype=cfg["dtype"], mode=p["mode"],
        dispersion=bool(cfg["dispersion"]), params=p, loader=state.model_loader(),
    )
    out: dict[str, Any] = {"run_mace.py": code}
    if inp.get("include_slurm"):
        s = state.slurm()
        out["submit.slurm"] = generate_slurm(**{k: s[k] for k in config.DEFAULT_SLURM}, script_name="run_mace.py")
        code = code + "\n\n# ── submit.slurm ──\n" + out["submit.slurm"]
    mode_label = t("common.mode." + p["mode"])
    return {"files": list(out), "mode": p["mode"], "note": "shown to the user in a card"}, \
        _card(t("assistant.tool.generate_script"), f"`run_mace.py` · {mode_label}", code=code)


_EXECUTORS = {
    "set_parameters": _tool_set_parameters,
    "set_model": _tool_set_model,
    "load_example": _tool_load_example,
    "modify_structure": _tool_modify_structure,
    "inspect_structure": _tool_inspect_structure,
    "submit_job": _tool_submit_job,
    "list_jobs": _tool_list_jobs,
    "get_job": _tool_get_job,
    "generate_script": _tool_generate_script,
}


def execute_tool(name: str, inp: dict[str, Any]) -> tuple[str, dict, bool]:
    """Run a tool. Returns ``(result_json_for_model, card_for_ui, is_error)``."""
    fn = _EXECUTORS.get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool {name}"}), _card(name, f"unknown tool `{name}`", ok=False), True
    try:
        result, card = fn(inp or {})
        return json.dumps(result, default=str), card, False
    except ToolError as exc:
        return json.dumps({"error": str(exc)}), _card(t(f"assistant.tool.{name}"), f"⚠️ {exc}", ok=False), True
    except Exception as exc:  # noqa: BLE001 — report to the model, never crash the page
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), \
            _card(t(f"assistant.tool.{name}"), f"⚠️ {type(exc).__name__}: {exc}", ok=False), True


# ── Chat turn ──────────────────────────────────────────────────────────────


def _serializable(content) -> list[dict[str, Any]]:
    return [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b for b in content]


def chat_turn(client, model: str, effort: str, user_text: str) -> list[dict[str, Any]]:
    """Send *user_text*, run the tool loop, return UI events; history kept in session state."""
    history: list[dict[str, Any]] = st.session_state.setdefault(API_KEY_HISTORY, [])
    history.append({"role": "user", "content": user_text})
    events: list[dict[str, Any]] = []

    kwargs: dict[str, Any] = dict(model=model, max_tokens=16000, system=build_system(), tools=TOOLS,
                                  output_config={"effort": effort})
    if model.startswith(("claude-opus", "claude-sonnet")):
        # Server-side refusal fallback (routes a declined request to a fallback model inside the same call).
        kwargs["extra_headers"] = {"anthropic-beta": "server-side-fallback-2026-07-01"}
        kwargs["extra_body"] = {"fallbacks": "default"}

    for _ in range(MAX_TOOL_ROUNDS + 1):
        with client.messages.stream(messages=history, **kwargs) as stream:
            response = stream.get_final_message()
        history.append({"role": "assistant", "content": _serializable(response.content)})

        for block in response.content:
            if block.type == "text" and block.text.strip():
                events.append({"type": "text", "text": block.text})

        if response.stop_reason == "refusal":
            cat = getattr(getattr(response, "stop_details", None), "category", None)
            events.append({"type": "notice", "text": t("assistant.refused", category=cat or "—")})
            break
        if response.stop_reason == "max_tokens":
            events.append({"type": "notice", "text": t("assistant.truncated")})
            break
        if response.stop_reason != "tool_use":
            break

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            raw_input = block.input if isinstance(block.input, dict) else json.loads(block.input or "{}")
            result, card, is_error = execute_tool(block.name, raw_input)
            events.append({"type": "action", "tool": block.name, "input": raw_input, "card": card})
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result,
                                 "is_error": is_error})
        history.append({"role": "user", "content": tool_results})
    else:
        events.append({"type": "notice", "text": t("assistant.too_many_tools", n=MAX_TOOL_ROUNDS)})

    return events


def reset_chat() -> None:
    st.session_state[CHAT_KEY] = []
    st.session_state[API_KEY_HISTORY] = []
