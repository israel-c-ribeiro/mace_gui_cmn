"""
Persistent workspace and background job runner.

Every calculation becomes a folder under the workspace directory::

    <workspace>/jobs/<job_id>/
        job.json           metadata, parameters, status, headline
        input.extxyz       structure(s) as submitted
        log.txt            human-readable progress log
        result.json        scalar results (histories, EOS fit, forces, ranking …)
        final.extxyz       final structure (optimisation / MD)
        trajectory.extxyz  frames recorded during the run (optimisation / MD)

Jobs run one at a time on a daemon worker thread that lives as long as the
Streamlit server process, so the browser never blocks and pages can be
reloaded while a calculation is running. The UI talks to the worker through
:class:`JobHandle` objects (progress, cancel flag) and through the files on
disk, so finished jobs survive a server restart.

The workspace location is ``$CMN_MACE_WORKSPACE`` or ``~/CMN-MACE-Studio``.
"""

from __future__ import annotations

import copy
import io
import json
import os
import queue
import shutil
import threading
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import ase.io
from ase import Atoms

import config
from modules.batch import batch_relax_and_rank
from modules.simulation import run_eos, run_md, run_optimization, run_single_point

ACTIVE = ("queued", "running")
FINAL = ("done", "failed", "cancelled", "interrupted")
MODES = ("single_point", "optimization", "md", "eos", "batch")

_JOB_FILE = "job.json"
_RESULT_FILE = "result.json"
_INPUT_FILE = "input.extxyz"
_FINAL_FILE = "final.extxyz"
_TRAJ_FILE = "trajectory.extxyz"
_LOG_FILE = "log.txt"


class JobCancelled(Exception):
    """Raised inside a step callback to abort the running calculation."""


@dataclass
class JobHandle:
    """Live state of a queued or running job (not persisted)."""

    job_id: str
    cancel: threading.Event = field(default_factory=threading.Event)
    status: str = "queued"
    progress: float = 0.0
    message: str = ""
    started: float | None = None


@dataclass
class _Work:
    job_id: str
    mode: str
    atoms: Atoms | list[Atoms]
    labels: list[str]
    params: dict[str, Any]
    calculator: Any


_QUEUE: "queue.Queue[_Work]" = queue.Queue()
_HANDLES: dict[str, JobHandle] = {}
_LOCK = threading.Lock()
_WORKER: threading.Thread | None = None


# ── Workspace paths ────────────────────────────────────────────────────────


def workspace_dir() -> Path:
    """Root of the persistent workspace (created on demand)."""
    root = os.environ.get("CMN_MACE_WORKSPACE") or config.DEFAULT_WORKSPACE
    path = Path(root).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_dir() -> Path:
    path = workspace_dir() / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_dir(job_id: str) -> Path:
    return jobs_dir() / job_id


# ── Helpers ────────────────────────────────────────────────────────────────


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _safe(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)[:40] or "job"


def _new_id(mode: str, formula: str) -> str:
    base = f"{datetime.now():%Y%m%d-%H%M%S}_{mode}_{_safe(formula)}"
    jid, n = base, 1
    while job_dir(jid).exists():
        n += 1
        jid = f"{base}-{n}"
    return jid


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _update_meta(job_id: str, **changes: Any) -> dict[str, Any]:
    meta_path = job_dir(job_id) / _JOB_FILE
    meta = _read_json(meta_path) or {"id": job_id}
    meta.update(changes)
    _write_json(meta_path, meta)
    return meta


def _log(job_id: str, text: str) -> None:
    with open(job_dir(job_id) / _LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(f"[{datetime.now():%H:%M:%S}] {text}\n")


def _clean(atoms: Atoms) -> Atoms:
    a = atoms.copy()
    a.info = {}
    return a


def _write_frames(path: Path, frames: list[Atoms]) -> None:
    ase.io.write(str(path), [_clean(f) for f in frames], format="extxyz")


def _read_frames(path: Path) -> list[Atoms]:
    if not path.exists():
        return []
    frames = ase.io.read(str(path), index=":", format="extxyz")
    return list(frames) if isinstance(frames, list) else [frames]


def _subsample(n: int, limit: int) -> list[int]:
    """Indices keeping at most *limit* frames, always including first and last."""
    if n <= limit:
        return list(range(n))
    step = (n - 1) / (limit - 1)
    idx = sorted({int(round(i * step)) for i in range(limit)})
    if idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


# ── Public API: submission ─────────────────────────────────────────────────


def submit(
    atoms: Atoms | list[Atoms],
    mode: str,
    params: dict[str, Any],
    calculator: Any,
    *,
    model: dict[str, Any] | None = None,
    structure_filename: str | None = None,
    labels: list[str] | None = None,
    name: str | None = None,
) -> str:
    """Create the job folder, enqueue the work and return the job id.

    *atoms* is one structure, or a list of structures for ``mode='batch'``
    (with matching *labels*). *model* is a free-form description of the
    calculator (model id, loader, device, dtype, dispersion) kept for the
    record.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    structures = list(atoms) if isinstance(atoms, (list, tuple)) else [atoms]
    if not structures:
        raise ValueError("no structures to run")
    labels = list(labels or [f"structure_{i:03d}" for i in range(len(structures))])
    first = structures[0]
    formula = first.get_chemical_formula() if len(structures) == 1 else f"batch_x{len(structures)}"
    job_id = _new_id(mode, formula)
    folder = job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=False)

    _write_frames(folder / _INPUT_FILE, structures)
    meta: dict[str, Any] = {
        "id": job_id,
        "name": name or f"{mode} · {formula}",
        "mode": mode,
        "status": "queued",
        "created": _now(),
        "started": None,
        "finished": None,
        "formula": formula,
        "n_atoms": int(sum(len(a) for a in structures)),
        "n_structures": len(structures),
        "labels": labels,
        "structure_filename": structure_filename,
        "params": copy.deepcopy(params),
        "model": copy.deepcopy(model or {}),
        "headline": "",
        "error": None,
        "progress": 0.0,
        "message": "",
    }
    _write_json(folder / _JOB_FILE, meta)
    _log(job_id, f"queued {mode} for {formula}")

    handle = JobHandle(job_id=job_id)
    with _LOCK:
        _HANDLES[job_id] = handle
    _QUEUE.put(_Work(job_id, mode, copy.deepcopy(structures if mode == "batch" else first), labels,
                     copy.deepcopy(params), calculator))
    _ensure_worker()
    return job_id


def cancel(job_id: str) -> bool:
    """Request cancellation; queued jobs are cancelled immediately."""
    with _LOCK:
        handle = _HANDLES.get(job_id)
    if handle is None:
        return False
    handle.cancel.set()
    if handle.status == "queued":
        _finish(handle, "cancelled", headline="cancelled before start")
    return True


def delete(job_id: str) -> bool:
    """Remove a finished job folder."""
    if is_active(job_id):
        return False
    folder = job_dir(job_id)
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    with _LOCK:
        _HANDLES.pop(job_id, None)
    return True


# ── Public API: inspection ─────────────────────────────────────────────────


def handle(job_id: str) -> JobHandle | None:
    with _LOCK:
        return _HANDLES.get(job_id)


def is_active(job_id: str) -> bool:
    h = handle(job_id)
    return h is not None and h.status in ACTIVE


def active_jobs() -> list[str]:
    with _LOCK:
        return [jid for jid, h in _HANDLES.items() if h.status in ACTIVE]


def get(job_id: str) -> dict[str, Any] | None:
    """Metadata of one job, merged with live progress when it is active."""
    meta = _read_json(job_dir(job_id) / _JOB_FILE)
    if meta is None:
        return None
    h = handle(job_id)
    if h is not None:
        if h.status in ACTIVE:
            meta.update(status=h.status, progress=h.progress, message=h.message)
        elif meta.get("status") in ACTIVE:  # finished a moment ago; the file write may lag
            meta["status"] = h.status
    elif meta.get("status") in ACTIVE:
        # No live handle: the server was restarted while this job was active.
        meta = _update_meta(job_id, status="interrupted", finished=meta.get("finished") or _now(),
                            error="The server stopped while this job was active.")
    return meta


def list_jobs(status: str | None = None) -> list[dict[str, Any]]:
    """All jobs, most recent first, optionally filtered by status."""
    out: list[dict[str, Any]] = []
    for folder in jobs_dir().iterdir():
        if not folder.is_dir():
            continue
        meta = get(folder.name)
        if meta is not None and (status is None or meta.get("status") == status):
            out.append(meta)
    out.sort(key=lambda m: m.get("created", ""), reverse=True)
    return out


def read_log(job_id: str) -> str:
    path = job_dir(job_id) / _LOG_FILE
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_input(job_id: str) -> list[Atoms]:
    return _read_frames(job_dir(job_id) / _INPUT_FILE)


def load_final(job_id: str) -> Atoms | None:
    frames = _read_frames(job_dir(job_id) / _FINAL_FILE)
    return frames[-1] if frames else None


def load_frames(job_id: str) -> list[Atoms]:
    """Trajectory frames (optimisation / MD), subsampled at save time."""
    return _read_frames(job_dir(job_id) / _TRAJ_FILE)


def load_result(job_id: str) -> dict[str, Any] | None:
    """Result payload as consumed by the Run / Batch result panels, or None."""
    folder = job_dir(job_id)
    res = _read_json(folder / _RESULT_FILE)
    meta = get(job_id)
    if res is None or meta is None:
        return None
    res["job_id"] = job_id
    if meta["mode"] in ("optimization", "md"):
        res["atoms"] = load_final(job_id)
        res["frames"] = load_frames(job_id)
    return res


def job_zip(job_id: str) -> bytes:
    """The whole job folder as an in-memory zip archive."""
    buf = io.BytesIO()
    folder = job_dir(job_id)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, f"{job_id}/{path.relative_to(folder).as_posix()}")
    return buf.getvalue()


def wait(job_id: str, timeout: float = 60.0, poll: float = 0.05) -> str:
    """Block until the job reaches a final status (tests and scripts)."""
    end = time.time() + timeout
    while time.time() < end:
        meta = get(job_id)
        if meta is not None and meta["status"] in FINAL:
            return meta["status"]
        time.sleep(poll)
    raise TimeoutError(f"job {job_id} still active after {timeout}s")


# ── Worker ─────────────────────────────────────────────────────────────────


def _ensure_worker() -> None:
    global _WORKER
    with _LOCK:
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(target=_worker, name="cmn-mace-jobs", daemon=True)
            _WORKER.start()


def _worker() -> None:
    while True:
        work = _QUEUE.get()
        try:
            h = handle(work.job_id)
            if h is None or h.cancel.is_set():
                continue  # cancelled while queued
            _execute(work, h)
        except Exception:  # pragma: no cover — _execute reports its own errors
            traceback.print_exc()
        finally:
            _QUEUE.task_done()


def _finish(h: JobHandle, status: str, *, headline: str = "", error: str | None = None) -> None:
    progress = 1.0 if status == "done" else h.progress
    # Persist first, then flip the live status: readers that see a final
    # handle status can then trust the file.
    _update_meta(h.job_id, status=status, finished=_now(), headline=headline, error=error,
                 progress=progress, message="")
    _log(h.job_id, f"{status}: {headline or error or ''}".strip())
    h.progress, h.message = progress, ""
    h.status = status


def _execute(work: _Work, h: JobHandle) -> None:
    jid, mode, p = work.job_id, work.mode, work.params
    h.status, h.started = "running", time.time()
    _update_meta(jid, status="running", started=_now())
    _log(jid, f"running on thread {threading.current_thread().name}")
    folder = job_dir(jid)

    def check() -> None:
        if h.cancel.is_set():
            raise JobCancelled()

    def set_progress(frac: float, msg: str) -> None:
        h.progress, h.message = max(0.0, min(1.0, frac)), msg

    frames: list[Atoms] = []
    frame_entries: list[dict[str, Any]] = []

    def on_frame(a: Atoms, entry: dict[str, Any]) -> None:
        frames.append(a)
        frame_entries.append(entry)

    try:
        if mode == "single_point":
            set_progress(0.1, "evaluating energy and forces")
            res = run_single_point(work.atoms, work.calculator)
            _write_json(folder / _RESULT_FILE, res)
            headline = f"E = {res['energy']:.4f} eV"

        elif mode == "optimization":
            def cb(e: dict[str, Any]) -> None:
                check()
                set_progress(e["step"] / max(1, p["max_steps"]),
                             f"step {e['step']} · E = {e['energy']:.4f} eV · Fmax = {e['max_force']:.4f} eV/Å")
                if e["step"] % 10 == 0:
                    _log(jid, h.message)

            relaxed, history = run_optimization(
                work.atoms, work.calculator, optimizer=p["optimizer"], fmax=p["fmax"],
                max_steps=p["max_steps"], relax_cell=p["relax_cell"], pressure_gpa=p["pressure_gpa"],
                step_callback=cb, frame_callback=on_frame,
            )
            _save_trajectory(folder, frames, frame_entries)
            _write_json(folder / _RESULT_FILE, {"history": history, "fmax": p["fmax"]})
            ase.io.write(str(folder / _FINAL_FILE), _clean(relaxed), format="extxyz")
            final = history[-1]
            conv = "converged" if final["max_force"] <= p["fmax"] else "not converged"
            headline = f"E = {final['energy']:.4f} eV · {len(history) - 1} steps · {conv}"

        elif mode == "md":
            def cb(e: dict[str, Any]) -> None:
                check()
                set_progress(e["step"] / max(1, p["n_steps"]),
                             f"step {e['step']}/{p['n_steps']} · T = {e['temperature_k']:.0f} K")
                if e["step"] % (10 * max(1, int(p.get("md_log_interval", 1)))) == 0:
                    _log(jid, h.message)

            final_atoms, history = run_md(
                work.atoms, work.calculator, ensemble=p["ensemble"], temperature_k=p["temperature_k"],
                timestep_fs=p["timestep_fs"], n_steps=p["n_steps"], friction=p["friction"],
                log_interval=p.get("md_log_interval", 1), step_callback=cb, frame_callback=on_frame,
            )
            _save_trajectory(folder, frames, frame_entries)
            _write_json(folder / _RESULT_FILE, {"history": history})
            ase.io.write(str(folder / _FINAL_FILE), _clean(final_atoms), format="extxyz")
            last = history[-1]
            headline = f"T = {last['temperature_k']:.0f} K · {last['time_fs']:.0f} fs"

        elif mode == "eos":
            def cb_eos(i: int, n: int, vol: float) -> None:
                check()
                set_progress(i / n, f"point {i}/{n} · V = {vol:.2f} Å³")
                _log(jid, h.message)

            res = run_eos(work.atoms, work.calculator, strain=p["eos_strain"], n_points=p["eos_points"],
                          eos=p["eos_type"], point_callback=cb_eos)
            _write_json(folder / _RESULT_FILE, res)
            headline = f"B₀ = {res['b0_gpa']:.1f} GPa" if res["b0_gpa"] is not None else "EOS fit failed"

        else:  # batch
            def cb_batch(i: int, n: int, label: str, stage: str) -> None:
                check()
                set_progress((i + (0.5 if stage == "fine" else 0.0)) / max(1, n), f"{label} · {stage}")
                _log(jid, h.message)

            df = batch_relax_and_rank(
                work.atoms, work.labels, work.calculator, optimizer=p["optimizer"],
                fmax_coarse=p["fmax_coarse"], fmax_fine=p["fmax_fine"], relax_cell=p["relax_cell"],
                pressure_gpa=p["pressure_gpa"], progress_callback=cb_batch,
            )
            _write_json(folder / _RESULT_FILE, {"ranking": df.reset_index().to_dict(orient="records")})
            headline = f"best: {df.iloc[0]['label']} · {int(df['converged'].sum())}/{len(df)} converged"

        _finish(h, "done", headline=headline)

    except JobCancelled:
        if frames:
            _save_trajectory(folder, frames, frame_entries)
            ase.io.write(str(folder / _FINAL_FILE), _clean(frames[-1]), format="extxyz")
        _finish(h, "cancelled", headline=f"cancelled at {h.message}" if h.message else "cancelled")
    except Exception as exc:  # noqa: BLE001 — anything from ASE / MACE must be reported
        _log(jid, traceback.format_exc())
        _finish(h, "failed", error=f"{type(exc).__name__}: {exc}")


def _save_trajectory(folder: Path, frames: list[Atoms], entries: list[dict[str, Any]]) -> None:
    if not frames:
        return
    keep = _subsample(len(frames), config.MAX_TRAJECTORY_FRAMES)
    _write_frames(folder / _TRAJ_FILE, [frames[i] for i in keep])
    _write_json(folder / "trajectory.json", {
        "steps": [entries[i].get("step") for i in keep],
        "energies": [entries[i].get("energy") for i in keep],
        "n_recorded": len(frames),
    })


def load_trajectory_info(job_id: str) -> dict[str, Any]:
    return _read_json(job_dir(job_id) / "trajectory.json") or {"steps": [], "energies": [], "n_recorded": 0}
