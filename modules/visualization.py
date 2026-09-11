"""
Plotly visualisation helpers — theme aware (dark/light via :mod:`modules.ui`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from ase import Atoms
from ase.data import covalent_radii
from ase.data.colors import jmol_colors

import config
from modules import ui


def _axis(title: str, color: str | None = None, **kw) -> dict:
    c = ui.chart_colors()
    d = dict(
        title=dict(text=title, font=dict(color=color or c["text"])),
        gridcolor=c["grid"],
        zeroline=False,
        tickfont=dict(color=color or c["text"]),
    )
    d.update(kw)
    return d


def plot_energy_vs_step(history: list[dict[str, Any]], fmax_target: float | None = None) -> go.Figure:
    """Dual-axis convergence plot: energy and max force vs optimiser step."""
    c = ui.chart_colors()
    df = pd.DataFrame(history)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["energy"], name="Energy (eV)",
        line=dict(color=c["accent"], width=2.4), yaxis="y1",
        hovertemplate="step %{x}<br>E = %{y:.6f} eV<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["max_force"], name="Max force (eV/Å)",
        line=dict(color=c["primary"], width=2, dash="dot"), yaxis="y2",
        hovertemplate="step %{x}<br>Fmax = %{y:.4f} eV/Å<extra></extra>",
    ))
    if fmax_target:
        fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2",
                      y0=fmax_target, y1=fmax_target,
                      line=dict(color=c["success"], width=1, dash="dash"))
        fig.add_annotation(xref="paper", x=0.01, yref="y2", y=np.log10(fmax_target),
                           text=f"fmax = {fmax_target:g}", showarrow=False,
                           font=dict(color=c["success"], size=11), yshift=10)

    fig.update_layout(
        **ui.plotly_layout(400),
        title=dict(text="Convergence", x=0),
        xaxis=_axis("Step"),
        yaxis=_axis("Energy (eV)", c["accent"]),
        yaxis2=dict(**_axis("Max force (eV/Å)", c["primary"], showgrid=False),
                    overlaying="y", side="right", type="log"),
        hovermode="x unified",
    )
    return fig


def plot_md_trajectory(history: list[dict[str, Any]]) -> go.Figure:
    """Dual-axis MD plot: potential energy and temperature vs time."""
    c = ui.chart_colors()
    df = pd.DataFrame(history)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["time_fs"], y=df["energy"], name="Potential energy (eV)",
        line=dict(color=c["violet"], width=1.8), yaxis="y1",
        hovertemplate="t = %{x:.1f} fs<br>E = %{y:.4f} eV<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df["time_fs"], y=df["temperature_k"], name="Temperature (K)",
        line=dict(color=c["primary"], width=1.4), opacity=0.9, yaxis="y2",
        hovertemplate="t = %{x:.1f} fs<br>T = %{y:.1f} K<extra></extra>",
    ))
    if len(df) > 20:
        win = max(5, len(df) // 25)
        fig.add_trace(go.Scatter(
            x=df["time_fs"], y=df["temperature_k"].rolling(win, center=True).mean(),
            name=f"T running mean ({win})", line=dict(color=c["warning"], width=2.2), yaxis="y2",
            hoverinfo="skip",
        ))

    fig.update_layout(
        **ui.plotly_layout(400),
        title=dict(text="Molecular dynamics", x=0),
        xaxis=_axis("Time (fs)"),
        yaxis=_axis("Potential energy (eV)", c["violet"]),
        yaxis2=dict(**_axis("Temperature (K)", c["primary"], showgrid=False),
                    overlaying="y", side="right"),
        hovermode="x unified",
    )
    return fig


def plot_eos(result: dict[str, Any]) -> go.Figure:
    """Energy–volume scan with the fitted EOS curve."""
    c = ui.chart_colors()
    fig = go.Figure()
    if result.get("fit_volumes"):
        fig.add_trace(go.Scatter(
            x=result["fit_volumes"], y=result["fit_energies"], name=f"{result['eos']} fit",
            line=dict(color=c["accent"], width=2.4), hoverinfo="skip",
        ))
    fig.add_trace(go.Scatter(
        x=result["volumes"], y=result["energies"], name="MACE points", mode="markers",
        marker=dict(color=c["primary"], size=10, line=dict(color="white", width=1)),
        hovertemplate="V = %{x:.3f} Å³<br>E = %{y:.5f} eV<extra></extra>",
    ))
    if result.get("v0") is not None:
        fig.add_vline(x=result["v0"], line=dict(color=c["success"], width=1, dash="dash"),
                      annotation_text=f"V₀ = {result['v0']:.3f} Å³",
                      annotation_font_color=c["success"], annotation_position="top right")
    fig.update_layout(
        **ui.plotly_layout(400),
        title=dict(text="Equation of state", x=0),
        xaxis=_axis("Volume (Å³)"),
        yaxis=_axis("Energy (eV)"),
        hovermode="closest",
    )
    return fig


def plot_batch_ranking(df: pd.DataFrame) -> go.Figure:
    """Bar chart of relative energies from a batch-ranking result."""
    c = ui.chart_colors()
    plot_df = df.reset_index()
    colors = [c["success"] if v <= 1e-6 else c["violet"] for v in plot_df["e_rel_ev"]]
    fig = go.Figure(go.Bar(
        x=plot_df["label"], y=plot_df["e_rel_ev"],
        marker=dict(color=colors, line=dict(width=0)),
        customdata=np.stack([plot_df["rank"], plot_df["formula"], plot_df["n_atoms"],
                             plot_df["energy_ev"], plot_df["converged"]], axis=-1),
        hovertemplate=("<b>%{x}</b><br>rank %{customdata[0]} · %{customdata[1]} · %{customdata[2]} atoms"
                       "<br>E = %{customdata[3]:.6f} eV<br>ΔE = %{y:.4f} eV<br>converged: %{customdata[4]}"
                       "<extra></extra>"),
    ))
    fig.update_layout(
        **ui.plotly_layout(400),
        title=dict(text="Relative energies (E − E<sub>min</sub>)", x=0),
        xaxis=_axis("Structure"),
        yaxis=_axis("ΔE (eV)"),
        showlegend=False,
    )
    return fig


def plot_forces_hist(forces: list[list[float]]) -> go.Figure:
    """Histogram of per-atom force magnitudes."""
    c = ui.chart_colors()
    mags = np.linalg.norm(np.asarray(forces), axis=1)
    fig = go.Figure(go.Histogram(x=mags, nbinsx=30, marker=dict(color=c["accent"]),
                                 hovertemplate="|F| ≈ %{x:.3f} eV/Å<br>%{y} atoms<extra></extra>"))
    fig.update_layout(
        **ui.plotly_layout(300),
        title=dict(text="Force magnitude distribution", x=0),
        xaxis=_axis("|F| (eV/Å)"),
        yaxis=_axis("Atoms"),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# 3D structure viewer
# ---------------------------------------------------------------------------


def _cell_edge_trace(cell: np.ndarray, color: str) -> go.Scatter3d | None:
    if np.allclose(cell, 0.0):
        return None
    a, b, c = cell[0], cell[1], cell[2]
    o = np.zeros(3)
    corners = {"000": o, "100": a, "010": b, "001": c, "110": a + b,
               "101": a + c, "011": b + c, "111": a + b + c}
    edges = [("000", "100"), ("000", "010"), ("000", "001"), ("100", "110"), ("100", "101"),
             ("010", "110"), ("010", "011"), ("001", "101"), ("001", "011"),
             ("110", "111"), ("101", "111"), ("011", "111")]
    xs: list = []
    ys: list = []
    zs: list = []
    for p, q in edges:
        for pt in (corners[p], corners[q]):
            xs.append(float(pt[0])); ys.append(float(pt[1])); zs.append(float(pt[2]))
        xs.append(None); ys.append(None); zs.append(None)
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=2.5),
                        name="Unit cell", hoverinfo="skip", showlegend=False)


def _bond_trace(atoms: Atoms, color: str) -> go.Scatter3d | None:
    if len(atoms) > config.MAX_ATOMS_FOR_BONDS:
        return None
    try:
        from ase.neighborlist import natural_cutoffs, neighbor_list

        cutoffs = np.asarray(natural_cutoffs(atoms, mult=1.15), dtype=float)
        i_idx, j_idx, d_vec = neighbor_list("ijD", atoms, cutoff=cutoffs)
    except Exception:
        return None

    pos = atoms.get_positions()
    xs: list = []
    ys: list = []
    zs: list = []
    for i, j, d in zip(i_idx, j_idx, d_vec):
        if i >= j:
            continue
        p0, p1 = pos[i], pos[i] + d
        xs.extend([float(p0[0]), float(p1[0]), None])
        ys.extend([float(p0[1]), float(p1[1]), None])
        zs.extend([float(p0[2]), float(p1[2]), None])
    if not xs:
        return None
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=5),
                        name="Bonds", hoverinfo="skip", showlegend=False)


def plot_structure_3d(atoms: Atoms, height: int = 460) -> go.Figure:
    """Interactive 3D view (JMOL colours, bonds, unit cell, fixed atoms highlighted)."""
    c = ui.chart_colors()
    pos = atoms.get_positions()
    numbers = atoms.get_atomic_numbers()
    symbols = atoms.get_chemical_symbols()

    fixed: set[int] = set()
    for con in atoms.constraints:
        idx = getattr(con, "index", None)
        if idx is not None:
            fixed.update(int(i) for i in idx)

    colors = ["rgb({:d},{:d},{:d})".format(*(255 * jmol_colors[z]).astype(int)) for z in numbers]
    sizes = [max(6.0, 16.0 * float(covalent_radii[z])) for z in numbers]
    hover = [f"{s}{i} · ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) Å" + (" · fixed" if i in fixed else "")
             for i, (s, p) in enumerate(zip(symbols, pos))]
    outline = [c["primary"] if i in fixed else c["cell"] for i in range(len(atoms))]

    fig = go.Figure()
    bt = _bond_trace(atoms, c["bond"])
    if bt is not None:
        fig.add_trace(bt)
    fig.add_trace(go.Scatter3d(
        x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers",
        marker=dict(size=sizes, color=colors, line=dict(color=outline, width=1.5)),
        text=hover, hoverinfo="text", name="Atoms", showlegend=False,
    ))
    ct = _cell_edge_trace(np.asarray(atoms.get_cell()), c["cell"])
    if ct is not None:
        fig.add_trace(ct)

    axis_cfg = dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title="")
    layout = ui.plotly_layout(height)
    layout["margin"] = dict(l=0, r=0, t=0, b=0)
    fig.update_layout(
        **layout,
        scene=dict(xaxis=axis_cfg, yaxis=axis_cfg, zaxis=axis_cfg, aspectmode="data",
                   bgcolor="rgba(0,0,0,0)"),
        showlegend=False,
    )
    return fig
