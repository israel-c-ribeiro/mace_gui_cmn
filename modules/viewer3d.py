"""
Interactive 3D structure viewer built on 3Dmol.js (WebGL), rendered through
``st.components.v1.html``.

Features: ball-and-stick / space-filling / sticks styles with Jmol colours,
automatic bonds, unit-cell edges, fixed atoms highlighted, hover labels,
click-to-measure distances and angles, PNG export, and frame-by-frame
playback of optimisation or MD trajectories (frames shown as a multi-model
XYZ, so a 300-frame trajectory of a few hundred atoms stays light).

The library is loaded from the 3Dmol.org CDN, like the Google Fonts already
used by the theme, so the browser needs internet access.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np
import streamlit as st
from ase import Atoms
from ase.constraints import FixAtoms

import config
from modules import ui

_CDN = "https://3Dmol.org/build/3Dmol-min.js"

_EDGES = [("000", "100"), ("000", "010"), ("000", "001"), ("100", "110"), ("100", "101"),
          ("010", "110"), ("010", "011"), ("001", "101"), ("001", "011"),
          ("110", "111"), ("101", "111"), ("011", "111")]


def _cell_edges(cell: np.ndarray) -> list[list[list[float]]] | None:
    if np.allclose(cell, 0.0):
        return None
    a, b, c = cell
    o = np.zeros(3)
    corners = {"000": o, "100": a, "010": b, "001": c, "110": a + b, "101": a + c, "011": b + c,
               "111": a + b + c}
    return [[corners[p].tolist(), corners[q].tolist()] for p, q in _EDGES]


def _fixed_indices(atoms: Atoms) -> list[int]:
    out: set[int] = set()
    for con in atoms.constraints:
        if isinstance(con, FixAtoms):
            out.update(int(i) for i in con.index)
    return sorted(out)


def _xyz_frames(frames: Sequence[Atoms]) -> str:
    chunks: list[str] = []
    for k, atoms in enumerate(frames):
        pos = atoms.get_positions()
        lines = [f"{len(atoms)}", f"frame {k}"]
        lines += [f"{s} {x:.5f} {y:.5f} {z:.5f}" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), pos)]
        chunks.append("\n".join(lines))
    return "\n".join(chunks) + "\n"


def viewer_html(
    frames: Sequence[Atoms],
    *,
    height: int = 480,
    energies: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
    show_cell: bool = True,
    style: str = "ballstick",
    controls: bool = True,
    autoplay: bool = False,
) -> str:
    """Return a self-contained HTML document for the viewer."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames to show")
    p = ui.palette()
    dark = ui.is_dark()
    first = frames[0]
    data: dict[str, Any] = {
        "xyz": _xyz_frames(frames),
        "n": len(frames),
        "cells": [_cell_edges(np.asarray(a.get_cell())) for a in frames],
        "fixed": _fixed_indices(first),
        "energies": [None if e is None else float(e) for e in (energies or [])],
        "steps": [None if s is None else int(s) for s in (steps or [])],
        "formula": first.get_chemical_formula(),
        "showCell": bool(show_cell),
        "style": style,
        "autoplay": bool(autoplay) and len(frames) > 1,
        "controls": bool(controls),
        "colors": {
            "bg": p["surface"], "text": p["text"], "muted": p["muted"], "border": p["border"],
            "primary": p["primary"], "accent": p["accent"], "violet": p["violet"],
            "cell": "#C8D0E0" if dark else "#1B2A4A", "label_bg": "#0D1322" if dark else "#FFFFFF",
            "surface2": p["surface2"],
        },
    }
    payload = json.dumps(data).replace("</", "<\\/")
    return _TEMPLATE.replace("__DATA__", payload).replace("__HEIGHT__", str(int(height))).replace("__CDN__", _CDN)


def show(
    frames: Atoms | Sequence[Atoms],
    *,
    height: int = 480,
    energies: Sequence[float] | None = None,
    steps: Sequence[int] | None = None,
    show_cell: bool = True,
    style: str = "ballstick",
    controls: bool = True,
    autoplay: bool = False,
) -> None:
    """Render the viewer in the current Streamlit container."""
    seq = [frames] if isinstance(frames, Atoms) else list(frames)
    if seq and len(seq[0]) > config.MAX_ATOMS_VIEWER:
        st.warning(f"{len(seq[0])} atoms — the 3D viewer may be slow above {config.MAX_ATOMS_VIEWER}.", icon="🐢")
    html = viewer_html(seq, height=height, energies=energies, steps=steps, show_cell=show_cell, style=style,
                       controls=controls, autoplay=autoplay)
    total = height + (62 if controls else 0)
    if hasattr(st, "iframe"):  # Streamlit ≥ 1.68
        st.iframe(html, height=total)
    else:  # pragma: no cover
        import streamlit.components.v1 as components

        components.html(html, height=total, scrolling=False)


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="__CDN__"></script>
<style>
  html, body { margin:0; padding:0; background:transparent; overflow:hidden; }
  * { box-sizing:border-box; font-family: Inter, -apple-system, 'Segoe UI', sans-serif; }
  #wrap { position:relative; width:100%; height:__HEIGHT__px; border-radius:14px; overflow:hidden;
          background: var(--bg); border:1px solid var(--border); }
  #viewer { position:absolute; inset:0; }
  .hud { position:absolute; left:12px; top:10px; display:flex; gap:.4rem; flex-wrap:wrap; pointer-events:none; }
  .pill { font: 500 .72rem/1 'JetBrains Mono', ui-monospace, monospace; letter-spacing:.02em; color:var(--text);
          background: color-mix(in srgb, var(--bg) 70%, transparent); border:1px solid var(--border);
          border-radius:999px; padding:.35rem .6rem; backdrop-filter: blur(6px); }
  .pill.accent { color: var(--accent); }
  .pill.violet { color: var(--violet); }
  .hint { position:absolute; right:12px; bottom:10px; font-size:.68rem; color:var(--muted); pointer-events:none; }
  #bar { display:flex; align-items:center; gap:.45rem; padding:.55rem .2rem 0; flex-wrap:nowrap; color:var(--text); }
  #bar button, #bar select { height:30px; border-radius:8px; border:1px solid var(--border); background:var(--surface2);
          color:var(--text); font-size:.78rem; padding:0 .55rem; cursor:pointer; }
  #bar button:hover { border-color: var(--accent); color: var(--accent); }
  #bar button.on { border-color: var(--primary); color: var(--primary); }
  #bar input[type=range] { flex:1; min-width:80px; accent-color: var(--primary); }
  #bar .grp { display:flex; gap:.25rem; align-items:center; }
  #bar .lbl { font: 500 .72rem/1 'JetBrains Mono', ui-monospace, monospace; color:var(--muted); white-space:nowrap; min-width:4.5rem; text-align:center; }
  .sep { width:1px; height:22px; background:var(--border); margin:0 .15rem; }
</style></head>
<body>
<div id="wrap">
  <div id="viewer"></div>
  <div class="hud">
    <span class="pill" id="hud-formula"></span>
    <span class="pill accent" id="hud-frame" style="display:none"></span>
    <span class="pill violet" id="hud-energy" style="display:none"></span>
    <span class="pill" id="hud-measure" style="display:none"></span>
  </div>
  <div class="hint" id="hint"></div>
</div>
<div id="bar"></div>
<script>
const D = __DATA__;
const root = document.documentElement.style;
for (const [k, v] of Object.entries(D.colors)) root.setProperty('--' + k, v);
root.setProperty('--surface2', D.colors.surface2);

const viewer = $3Dmol.createViewer("viewer", { backgroundColor: D.colors.bg, antialias: true });
const model = viewer.addModelsAsFrames(D.xyz, "xyz");
let frame = 0, playing = false, timer = null, speed = 80, showCell = D.showCell, showLabels = false;
let style = D.style, picked = [], measureShapes = [], cellShapes = [], labelObjs = [];

const STYLES = {
  ballstick: { stick: { radius: 0.13, colorscheme: "Jmol" }, sphere: { scale: 0.27, colorscheme: "Jmol" } },
  spacefill: { sphere: { scale: 0.9, colorscheme: "Jmol" } },
  sticks:    { stick: { radius: 0.18, colorscheme: "Jmol" } },
  wire:      { line: { linewidth: 2, colorscheme: "Jmol" } },
};

function applyStyle() {
  viewer.setStyle({}, STYLES[style]);
  if (D.fixed.length) {
    const fx = JSON.parse(JSON.stringify(STYLES[style]));
    for (const k of Object.keys(fx)) { fx[k].color = D.colors.primary; delete fx[k].colorscheme; fx[k].opacity = 0.9; }
    viewer.setStyle({ index: D.fixed }, fx);
  }
  drawLabels();
}

function drawCell() {
  for (const s of cellShapes) viewer.removeShape(s);
  cellShapes = [];
  const edges = D.cells[Math.min(frame, D.cells.length - 1)];
  if (!showCell || !edges) return;
  for (const [a, b] of edges) {
    cellShapes.push(viewer.addLine({ start: { x: a[0], y: a[1], z: a[2] }, end: { x: b[0], y: b[1], z: b[2] },
                                     color: D.colors.cell, linewidth: 1.5 }));
  }
}

function drawLabels() {
  for (const l of labelObjs) viewer.removeLabel(l);
  labelObjs = [];
  if (!showLabels) return;
  const atoms = model.selectedAtoms({});
  if (atoms.length > 400) return;
  for (const a of atoms) {
    labelObjs.push(viewer.addLabel(a.elem + a.index, { position: a, fontSize: 11, fontColor: D.colors.text,
      backgroundColor: D.colors.label_bg, backgroundOpacity: 0.7, borderThickness: 0, inFront: true }));
  }
}

function fmt(x) { return (Math.round(x * 1000) / 1000).toFixed(3); }

function updateHud() {
  document.getElementById("hud-formula").textContent = D.formula;
  const hf = document.getElementById("hud-frame"), he = document.getElementById("hud-energy");
  if (D.n > 1) {
    hf.style.display = "";
    const step = D.steps[frame];
    hf.textContent = "frame " + (frame + 1) + "/" + D.n + (step !== undefined && step !== null ? " · step " + step : "");
  }
  const e = D.energies[frame];
  if (e !== undefined && e !== null) {
    he.style.display = "";
    const e0 = D.energies[0];
    he.textContent = "E = " + e.toFixed(4) + " eV" + (D.n > 1 && e0 !== null ? "  ΔE = " + (e - e0 >= 0 ? "+" : "") + (e - e0).toFixed(4) : "");
  }
  const sl = document.getElementById("slider"); if (sl) sl.value = frame;
  const fl = document.getElementById("frame-lbl"); if (fl) fl.textContent = (frame + 1) + " / " + D.n;
}

function setFrame(i, render = true) {
  frame = Math.max(0, Math.min(D.n - 1, i));
  viewer.setFrame(frame);
  drawCell();
  clearMeasure(false);
  updateHud();
  if (render) viewer.render();
}

function tick() { setFrame(frame + 1 >= D.n ? 0 : frame + 1); }
function play(on) {
  playing = on;
  const b = document.getElementById("play");
  if (b) { b.textContent = on ? "❚❚" : "▶"; b.classList.toggle("on", on); }
  if (timer) { clearInterval(timer); timer = null; }
  if (on) timer = setInterval(tick, speed);
}

// ── Measurement: click 2 atoms → distance, 3 atoms → angle ─────────────────
function clearMeasure(render = true) {
  for (const s of measureShapes) viewer.removeShape(s);
  measureShapes = []; picked = [];
  const hm = document.getElementById("hud-measure"); hm.style.display = "none";
  if (render) viewer.render();
}
function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z); }
function onPick(atom) {
  if (picked.length >= 3) clearMeasure(false);
  picked.push(atom);
  measureShapes.push(viewer.addSphere({ center: atom, radius: 0.45, color: D.colors.accent, wireframe: true }));
  const hm = document.getElementById("hud-measure"); hm.style.display = "";
  if (picked.length === 1) {
    hm.textContent = atom.elem + atom.index + "  (" + fmt(atom.x) + ", " + fmt(atom.y) + ", " + fmt(atom.z) + ") Å";
  } else if (picked.length === 2) {
    const [a, b] = picked;
    measureShapes.push(viewer.addCylinder({ start: a, end: b, radius: 0.06, color: D.colors.accent, dashed: true }));
    hm.textContent = a.elem + a.index + "–" + b.elem + b.index + "  d = " + fmt(dist(a, b)) + " Å";
  } else {
    const [a, b, c] = picked;
    const v1 = { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z }, v2 = { x: c.x - b.x, y: c.y - b.y, z: c.z - b.z };
    const cos = (v1.x * v2.x + v1.y * v2.y + v1.z * v2.z) / (dist(a, b) * dist(c, b));
    const ang = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
    measureShapes.push(viewer.addCylinder({ start: b, end: c, radius: 0.06, color: D.colors.accent, dashed: true }));
    hm.textContent = a.elem + a.index + "–" + b.elem + b.index + "–" + c.elem + c.index + "  θ = " + ang.toFixed(2) + "°";
  }
  viewer.render();
}
viewer.setClickable({}, true, onPick);
viewer.setHoverable({}, true,
  function (atom) {
    if (atom.hoverLabel) return;
    atom.hoverLabel = viewer.addLabel(atom.elem + atom.index + "  (" + fmt(atom.x) + ", " + fmt(atom.y) + ", " + fmt(atom.z) + ")" +
      (D.fixed.includes(atom.index) ? "  fixed" : ""),
      { position: atom, fontSize: 12, fontColor: D.colors.text, backgroundColor: D.colors.label_bg,
        backgroundOpacity: 0.85, borderThickness: 0, inFront: true });
  },
  function (atom) { if (atom.hoverLabel) { viewer.removeLabel(atom.hoverLabel); delete atom.hoverLabel; } });

// ── Control bar ────────────────────────────────────────────────────────────
function btn(txt, title, fn, id) {
  const b = document.createElement("button"); b.textContent = txt; b.title = title; b.onclick = fn; if (id) b.id = id; return b;
}
function sel(opts, value, fn, title) {
  const s = document.createElement("select"); s.title = title;
  for (const [v, l] of opts) { const o = document.createElement("option"); o.value = v; o.textContent = l; if (v === value) o.selected = true; s.appendChild(o); }
  s.onchange = () => fn(s.value); return s;
}
function sepEl() { const d = document.createElement("div"); d.className = "sep"; return d; }

const bar = document.getElementById("bar");
if (D.controls) {
  if (D.n > 1) {
    const g = document.createElement("div"); g.className = "grp";
    g.appendChild(btn("⏮", "First frame", () => { play(false); setFrame(0); }));
    g.appendChild(btn("◂", "Previous frame", () => { play(false); setFrame(frame - 1); }));
    g.appendChild(btn("▶", "Play / pause", () => play(!playing), "play"));
    g.appendChild(btn("▸", "Next frame", () => { play(false); setFrame(frame + 1); }));
    g.appendChild(btn("⏭", "Last frame", () => { play(false); setFrame(D.n - 1); }));
    bar.appendChild(g);
    const sl = document.createElement("input"); sl.type = "range"; sl.min = 0; sl.max = D.n - 1; sl.value = 0; sl.id = "slider";
    sl.oninput = () => { play(false); setFrame(parseInt(sl.value)); };
    bar.appendChild(sl);
    const fl = document.createElement("span"); fl.className = "lbl"; fl.id = "frame-lbl"; bar.appendChild(fl);
    bar.appendChild(sel([["200", "slow"], ["80", "normal"], ["30", "fast"]], "80", v => { speed = parseInt(v); if (playing) play(true); }, "Playback speed"));
    bar.appendChild(sepEl());
  }
  bar.appendChild(sel([["ballstick", "Ball & stick"], ["spacefill", "Space filling"], ["sticks", "Sticks"], ["wire", "Wireframe"]],
                      style, v => { style = v; applyStyle(); viewer.render(); }, "Drawing style"));
  const cellBtn = btn("⬚ cell", "Toggle unit cell", () => { showCell = !showCell; cellBtn.classList.toggle("on", showCell); drawCell(); viewer.render(); });
  cellBtn.classList.toggle("on", showCell); bar.appendChild(cellBtn);
  const lblBtn = btn("Aa", "Toggle atom labels", () => { showLabels = !showLabels; lblBtn.classList.toggle("on", showLabels); drawLabels(); viewer.render(); });
  bar.appendChild(lblBtn);
  bar.appendChild(btn("📏 clear", "Clear measurement", () => clearMeasure()));
  bar.appendChild(btn("⟲", "Reset view", () => { viewer.zoomTo(); viewer.render(); }));
  bar.appendChild(btn("⬇ PNG", "Download image", () => {
    const a = document.createElement("a"); a.href = viewer.pngURI(); a.download = D.formula + ".png"; a.click(); }));
}
document.getElementById("hint").textContent = "drag · rotate   wheel · zoom   click atoms · measure";

applyStyle();
setFrame(0, false);
viewer.zoomTo();
viewer.render();
if (D.autoplay) play(true);
</script>
</body></html>
"""
