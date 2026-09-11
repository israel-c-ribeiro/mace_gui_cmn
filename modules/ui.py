"""
Theme engine and reusable UI building blocks for CMN-MACE Studio.

* Dark is the default theme; a light theme is available from the sidebar.
* Streamlit's own widgets follow the theme through ``st._config.set_option``
  (server-wide — fine for a lab tool served per user), while everything we
  draw ourselves uses the CSS variables injected by :func:`inject_css`.
"""

from __future__ import annotations

import html
from typing import Any, Iterable

import streamlit as st

import config

_THEME_KEY = "theme"

# ═══════════════════════════════════════════════════════════════════════════
# Palettes
# ═══════════════════════════════════════════════════════════════════════════

PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0A0E1A",
        "surface": "#121828",
        "surface2": "#1A2236",
        "border": "rgba(255,255,255,0.09)",
        "text": "#E8ECF4",
        "muted": "#98A3B8",
        "primary": "#FF3D5A",       # CMN crimson, lifted for dark backgrounds
        "accent": "#38E1FF",        # electric cyan
        "violet": "#8B7CFF",
        "success": "#3DDC97",
        "warning": "#FFC857",
        "danger": "#FF5C7A",
        "code_bg": "#0D1322",
        "grid": "rgba(255,255,255,0.07)",
        "shadow": "0 18px 48px rgba(0,0,0,0.45)",
        "glow": "0 0 0 1px rgba(255,61,90,0.25), 0 12px 40px rgba(255,61,90,0.18)",
        "plotly": "plotly_dark",
    },
    "light": {
        "bg": "#F5F6FB",
        "surface": "#FFFFFF",
        "surface2": "#EEF1F8",
        "border": "rgba(15,23,42,0.09)",
        "text": "#0F172A",
        "muted": "#5B6478",
        "primary": "#C8102E",       # CMN red
        "accent": "#0EA5E9",
        "violet": "#6D5BFF",
        "success": "#0E9F6E",
        "warning": "#D97706",
        "danger": "#DC2626",
        "code_bg": "#F1F3F9",
        "grid": "rgba(15,23,42,0.07)",
        "shadow": "0 14px 40px rgba(15,23,42,0.08)",
        "glow": "0 0 0 1px rgba(200,16,46,0.18), 0 12px 36px rgba(200,16,46,0.12)",
        "plotly": "plotly_white",
    },
}

# Streamlit config keys applied for each theme (all optional/guarded).
_ST_THEME: dict[str, dict[str, Any]] = {
    "dark": {
        "base": "dark",
        "primaryColor": PALETTES["dark"]["primary"],
        "backgroundColor": PALETTES["dark"]["bg"],
        "secondaryBackgroundColor": PALETTES["dark"]["surface"],
        "textColor": PALETTES["dark"]["text"],
        "linkColor": PALETTES["dark"]["accent"],
        "codeBackgroundColor": PALETTES["dark"]["code_bg"],
        "borderColor": "#243049",
        "dataframeBorderColor": "#243049",
        "sidebar.backgroundColor": "#0D1322",
        "sidebar.secondaryBackgroundColor": "#161D30",
        "sidebar.borderColor": "#243049",
    },
    "light": {
        "base": "light",
        "primaryColor": PALETTES["light"]["primary"],
        "backgroundColor": PALETTES["light"]["bg"],
        "secondaryBackgroundColor": PALETTES["light"]["surface"],
        "textColor": PALETTES["light"]["text"],
        "linkColor": PALETTES["light"]["accent"],
        "codeBackgroundColor": PALETTES["light"]["code_bg"],
        "borderColor": "#DDE2EE",
        "dataframeBorderColor": "#DDE2EE",
        "sidebar.backgroundColor": "#FFFFFF",
        "sidebar.secondaryBackgroundColor": "#F1F3F9",
        "sidebar.borderColor": "#E4E8F1",
    },
}

# Keys that are identical for both themes (typography, radii)
_ST_THEME_COMMON: dict[str, Any] = {
    "font": "Inter, sans-serif",
    "headingFont": "Space Grotesk, Inter, sans-serif",
    "codeFont": "JetBrains Mono, monospace",
    "baseRadius": "0.75rem",
    "buttonRadius": "0.65rem",
    "showWidgetBorder": True,
    "showSidebarBorder": False,
}


# ═══════════════════════════════════════════════════════════════════════════
# Theme state
# ═══════════════════════════════════════════════════════════════════════════


def theme_name() -> str:
    """Return the active theme name (session → URL → default)."""
    name = st.session_state.get(_THEME_KEY)
    if name in PALETTES:
        return name
    try:
        name = st.query_params.get(_THEME_KEY)
    except Exception:  # pragma: no cover
        name = None
    if name not in PALETTES:
        name = config.DEFAULT_THEME
    st.session_state[_THEME_KEY] = name
    return name


def set_theme(name: str) -> None:
    if name not in PALETTES:
        name = config.DEFAULT_THEME
    st.session_state[_THEME_KEY] = name
    try:
        st.query_params[_THEME_KEY] = name
    except Exception:  # pragma: no cover
        pass


def toggle_theme() -> None:
    set_theme("light" if theme_name() == "dark" else "dark")


def palette() -> dict[str, str]:
    return PALETTES[theme_name()]


def is_dark() -> bool:
    return theme_name() == "dark"


def apply_streamlit_theme() -> None:
    """Push the active palette into Streamlit's runtime theme config.

    Uses the (private but long-standing) ``st._config.set_option``. Each key
    is guarded so older Streamlit releases simply ignore unknown options.
    """
    options = {**_ST_THEME_COMMON, **_ST_THEME[theme_name()]}
    cfg = getattr(st, "_config", None)
    setter = getattr(cfg, "set_option", None)
    getter = getattr(cfg, "get_option", None)
    if setter is None:  # pragma: no cover
        return
    try:
        changed = getter("theme.base") != options["base"] if getter else True
    except Exception:
        changed = True
    for key, value in options.items():
        try:
            setter(f"theme.{key}", value)
        except Exception:
            continue
    # The theme travels to the browser in the message that *starts* a script
    # run, i.e. before this code executes. When the base theme actually
    # changed, trigger one extra rerun so the new palette is delivered now.
    if changed:
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════════════════


def inject_css() -> None:
    """Inject fonts, CSS variables and component styles for the active theme."""
    p = palette()
    dark = is_dark()
    hero_bg = (
        "radial-gradient(1200px 500px at 10% -10%, rgba(255,61,90,0.28), transparent 60%),"
        "radial-gradient(900px 500px at 90% 0%, rgba(56,225,255,0.22), transparent 60%),"
        "radial-gradient(700px 400px at 50% 120%, rgba(139,124,255,0.22), transparent 60%),"
        "linear-gradient(180deg, #111A2E 0%, #0C1222 100%)"
        if dark
        else
        "radial-gradient(1200px 500px at 10% -10%, rgba(200,16,46,0.14), transparent 60%),"
        "radial-gradient(900px 500px at 90% 0%, rgba(14,165,233,0.16), transparent 60%),"
        "radial-gradient(700px 400px at 50% 120%, rgba(109,91,255,0.14), transparent 60%),"
        "linear-gradient(180deg, #FFFFFF 0%, #F3F5FB 100%)"
    )
    # NB: keep this a single <style> block — Streamlit's markdown renderer
    # treats a leading <link> as inline HTML and then drops the <style>.
    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
  --cmn-bg: {p['bg']};
  --cmn-surface: {p['surface']};
  --cmn-surface2: {p['surface2']};
  --cmn-border: {p['border']};
  --cmn-text: {p['text']};
  --cmn-muted: {p['muted']};
  --cmn-primary: {p['primary']};
  --cmn-accent: {p['accent']};
  --cmn-violet: {p['violet']};
  --cmn-success: {p['success']};
  --cmn-warning: {p['warning']};
  --cmn-danger: {p['danger']};
  --cmn-shadow: {p['shadow']};
  --cmn-glow: {p['glow']};
  --cmn-grad: linear-gradient(135deg, var(--cmn-primary) 0%, var(--cmn-violet) 55%, var(--cmn-accent) 100%);
  --cmn-hero-bg: {hero_bg};
  --cmn-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --cmn-font-display: 'Space Grotesk', 'Inter', sans-serif;
  --cmn-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}}

/* ── Global ─────────────────────────────────────────────────────────── */
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  font-family: var(--cmn-font);
}}
h1, h2, h3, .stApp h1, .stApp h2, .stApp h3 {{
  font-family: var(--cmn-font-display);
  letter-spacing: -0.01em;
}}
code, pre, .stCode, [data-testid="stCode"] {{
  font-family: var(--cmn-font-mono) !important;
}}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stToolbar"] [data-testid="stToolbarActions"] > *:not(:last-child) {{ display: none; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 0.5rem; }}

/* ── Sidebar ────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
  border-right: 1px solid var(--cmn-border);
}}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{ display: none; }}
.cmn-navsec {{
  font-family: var(--cmn-font-mono); font-size: .68rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--cmn-muted); margin: .9rem 0 .25rem .2rem;
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"],
[data-testid="stSidebar"] [data-testid="stPageLink"] a {{
  border-radius: 0.65rem;
  font-weight: 500;
  padding: .35rem .6rem;
}}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] {{
  background: linear-gradient(90deg, rgba(255,61,90,0.16), rgba(139,124,255,0.10));
  box-shadow: inset 3px 0 0 var(--cmn-primary);
}}
[data-testid="stSidebar"] [data-testid="stPageLink"] {{ margin-bottom: -0.35rem; }}

/* ── Buttons ────────────────────────────────────────────────────────── */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 0.65rem;
  font-weight: 600;
  transition: transform .12s ease, box-shadow .2s ease, filter .2s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  transform: translateY(-1px);
}}
button[kind="primary"], [data-testid="stBaseButton-primary"] {{
  background: var(--cmn-grad) !important;
  border: none !important;
  color: white !important;
  box-shadow: 0 8px 24px rgba(255,61,90,0.25);
}}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{
  filter: brightness(1.08);
  box-shadow: 0 10px 30px rgba(255,61,90,0.35);
}}
button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled {{
  filter: grayscale(.55);
  opacity: .45;
  box-shadow: none;
  transform: none;
  cursor: not-allowed;
}}

/* ── Containers / cards ────────────────────────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] > div {{
  border-radius: 1rem;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 1rem;
  background: var(--cmn-surface);
  box-shadow: var(--cmn-shadow);
}}
[data-testid="stExpander"] {{
  border-radius: 0.9rem;
  background: var(--cmn-surface);
}}
[data-testid="stMetric"] {{
  background: var(--cmn-surface);
  border: 1px solid var(--cmn-border);
  border-radius: 0.9rem;
  padding: 0.85rem 1rem;
}}
[data-testid="stMetricLabel"] {{ color: var(--cmn-muted); font-size: 0.8rem; }}
[data-testid="stFileUploaderDropzone"] {{
  border: 1.5px dashed rgba(139,124,255,0.55);
  border-radius: 1rem;
  background: var(--cmn-surface2);
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  background: var(--cmn-grad);
  height: 3px;
  border-radius: 3px;
}}
[data-testid="stCode"] pre, .stCode pre {{
  border-radius: 0.9rem !important;
}}

/* ── Custom components ─────────────────────────────────────────────── */
.cmn-hero {{
  position: relative;
  overflow: hidden;
  border-radius: 1.4rem;
  padding: 2.6rem 2.6rem 2.4rem;
  background: var(--cmn-hero-bg);
  border: 1px solid var(--cmn-border);
  box-shadow: var(--cmn-shadow);
  margin-bottom: 1.4rem;
}}
.cmn-hero::after {{
  content: "";
  position: absolute; inset: 0;
  background-image:
    linear-gradient(var(--cmn-grid) 1px, transparent 1px),
    linear-gradient(90deg, var(--cmn-grid) 1px, transparent 1px);
  background-size: 36px 36px;
  mask-image: radial-gradient(ellipse at 30% 20%, rgba(0,0,0,0.9), transparent 70%);
  pointer-events: none;
}}
.cmn-hero > * {{ position: relative; z-index: 1; }}
.cmn-eyebrow {{
  display: inline-flex; align-items: center; gap: .5rem;
  font-family: var(--cmn-font-mono);
  font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--cmn-muted);
  padding: .3rem .7rem;
  border: 1px solid var(--cmn-border);
  border-radius: 999px;
  background: rgba(255,255,255,0.04);
}}
.cmn-eyebrow::before {{
  content: ""; width: 7px; height: 7px; border-radius: 50%;
  background: var(--cmn-grad);
  box-shadow: 0 0 12px var(--cmn-primary);
}}
.cmn-hero h1 {{
  font-family: var(--cmn-font-display);
  font-size: clamp(2rem, 3.6vw, 3.1rem);
  line-height: 1.08;
  margin: .9rem 0 .8rem;
  color: var(--cmn-text);
  letter-spacing: -0.02em;
}}
.cmn-grad-text {{
  background: var(--cmn-grad);
  -webkit-background-clip: text; background-clip: text;
  color: transparent;
}}
.cmn-hero p {{
  max-width: 62ch; font-size: 1.05rem; color: var(--cmn-muted); margin: 0;
}}
.cmn-badges {{ display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1.2rem; }}

.cmn-pill {{
  display: inline-flex; align-items: center; gap: .4rem;
  font-size: .78rem; font-weight: 600; line-height: 1;
  padding: .38rem .7rem; border-radius: 999px;
  border: 1px solid var(--cmn-border);
  background: var(--cmn-surface2); color: var(--cmn-text);
  white-space: nowrap;
}}
.cmn-pill .dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--cmn-muted); }}
.cmn-pill.ok .dot {{ background: var(--cmn-success); box-shadow: 0 0 10px var(--cmn-success); }}
.cmn-pill.warn .dot {{ background: var(--cmn-warning); box-shadow: 0 0 10px var(--cmn-warning); }}
.cmn-pill.bad .dot {{ background: var(--cmn-danger); box-shadow: 0 0 10px var(--cmn-danger); }}
.cmn-pill.accent {{ border-color: rgba(56,225,255,0.4); color: var(--cmn-accent); }}
.cmn-pill.primary {{ border-color: rgba(255,61,90,0.45); color: var(--cmn-primary); }}
.cmn-pill.violet {{ border-color: rgba(139,124,255,0.45); color: var(--cmn-violet); }}

.cmn-kpi {{
  position: relative;
  border-radius: 1rem; padding: 1rem 1.1rem;
  background: var(--cmn-surface);
  border: 1px solid var(--cmn-border);
  box-shadow: var(--cmn-shadow);
  min-height: 92px;
}}
.cmn-kpi::before {{
  content: ""; position: absolute; left: 1.1rem; right: 1.1rem; top: 0; height: 2px;
  border-radius: 2px; background: var(--cmn-grad); opacity: .85;
}}
.cmn-kpi .label {{ font-size: .74rem; letter-spacing: .06em; text-transform: uppercase; color: var(--cmn-muted); }}
.cmn-kpi .value {{
  font-family: var(--cmn-font-display);
  font-size: clamp(1.05rem, 1.35vw, 1.45rem); font-weight: 700; margin-top: .25rem; color: var(--cmn-text);
  overflow-wrap: anywhere; line-height: 1.15;
}}
.cmn-kpi .sub {{ font-size: .8rem; color: var(--cmn-muted); margin-top: .15rem; }}
.cmn-kpi.ok .value {{ color: var(--cmn-success); }}
.cmn-kpi.warn .value {{ color: var(--cmn-warning); }}
.cmn-kpi.bad .value {{ color: var(--cmn-danger); }}

.cmn-card {{
  height: 100%;
  border-radius: 1rem; padding: 1.15rem 1.2rem;
  background: var(--cmn-surface);
  border: 1px solid var(--cmn-border);
  box-shadow: var(--cmn-shadow);
  transition: transform .15s ease, box-shadow .2s ease, border-color .2s ease;
}}
.cmn-card:hover {{ transform: translateY(-2px); border-color: rgba(139,124,255,0.45); }}
.cmn-card .icon {{
  width: 40px; height: 40px; border-radius: .8rem;
  display: grid; place-items: center; font-size: 1.25rem;
  background: linear-gradient(135deg, rgba(255,61,90,0.18), rgba(56,225,255,0.18));
  border: 1px solid var(--cmn-border);
  margin-bottom: .7rem;
}}
.cmn-card h4 {{ margin: 0 0 .35rem; font-family: var(--cmn-font-display); font-size: 1.02rem; color: var(--cmn-text); }}
.cmn-card p {{ margin: 0; font-size: .9rem; color: var(--cmn-muted); line-height: 1.5; }}

.cmn-step {{
  display: flex; gap: .9rem; align-items: flex-start;
  border-radius: 1rem; padding: 1rem 1.1rem;
  background: var(--cmn-surface);
  border: 1px solid var(--cmn-border);
  height: 100%;
}}
.cmn-step .num {{
  flex: 0 0 auto;
  width: 34px; height: 34px; border-radius: 50%;
  display: grid; place-items: center;
  font-family: var(--cmn-font-mono); font-weight: 600; font-size: .9rem;
  color: white; background: var(--cmn-grad);
}}
.cmn-step h4 {{ margin: 0 0 .25rem; font-size: .98rem; font-family: var(--cmn-font-display); color: var(--cmn-text); }}
.cmn-step p {{ margin: 0; font-size: .88rem; color: var(--cmn-muted); line-height: 1.5; }}

.cmn-page-title {{ display: flex; align-items: center; gap: .8rem; margin-bottom: .1rem; }}
.cmn-page-title h1 {{
  font-family: var(--cmn-font-display); font-size: 2rem; margin: 0; letter-spacing: -0.02em;
}}
.cmn-page-title .glyph {{
  width: 44px; height: 44px; border-radius: .9rem; display: grid; place-items: center;
  font-size: 1.35rem; background: var(--cmn-grad); color: white;
  box-shadow: 0 8px 22px rgba(255,61,90,0.28);
}}
.cmn-subtitle {{ color: var(--cmn-muted); margin: .1rem 0 1.2rem; font-size: 1rem; }}

.cmn-section {{ margin: 1.6rem 0 .7rem; }}
.cmn-section h3 {{ margin: 0; font-size: 1.2rem; font-family: var(--cmn-font-display); }}
.cmn-section p {{ margin: .15rem 0 0; color: var(--cmn-muted); font-size: .92rem; }}

.cmn-empty {{
  border-radius: 1.2rem; padding: 2.2rem;
  text-align: center;
  border: 1.5px dashed rgba(139,124,255,0.45);
  background: var(--cmn-surface2);
}}
.cmn-empty .glyph {{ font-size: 2.2rem; }}
.cmn-empty h3 {{ margin: .6rem 0 .3rem; font-family: var(--cmn-font-display); }}
.cmn-empty p {{ margin: 0; color: var(--cmn-muted); }}

.cmn-run {{
  display: flex; align-items: center; gap: .8rem;
  padding: .6rem .8rem; border-radius: .8rem;
  border: 1px solid var(--cmn-border); background: var(--cmn-surface);
  margin-bottom: .45rem; font-size: .9rem;
}}
.cmn-run .time {{ font-family: var(--cmn-font-mono); color: var(--cmn-muted); font-size: .8rem; }}
.cmn-run .head {{ margin-left: auto; font-family: var(--cmn-font-mono); font-size: .82rem; color: var(--cmn-accent); }}

.cmn-logo {{ display: flex; align-items: center; gap: .7rem; padding: .3rem 0 .6rem; }}
.cmn-logo .word {{ line-height: 1.05; }}
.cmn-logo .word b {{ font-family: var(--cmn-font-display); font-size: 1.15rem; letter-spacing: -0.01em; color: var(--cmn-text); display: block; }}
.cmn-logo .word span {{ font-family: var(--cmn-font-mono); font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: var(--cmn-muted); }}

.cmn-footer {{
  margin-top: 2.5rem; padding-top: 1rem;
  border-top: 1px solid var(--cmn-border);
  color: var(--cmn-muted); font-size: .82rem;
  display: flex; flex-wrap: wrap; gap: .5rem 1.2rem; align-items: center;
}}
.cmn-footer a {{ color: var(--cmn-accent); text-decoration: none; }}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Components (return HTML or render directly)
# ═══════════════════════════════════════════════════════════════════════════


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=False)


def logo_svg(size: int = 40) -> str:
    """Vector CMN hexagon mark with the brand gradient (theme independent)."""
    return f"""
<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="CMN">
  <defs>
    <linearGradient id="cmnGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#FF3D5A"/>
      <stop offset=".55" stop-color="#8B7CFF"/>
      <stop offset="1" stop-color="#38E1FF"/>
    </linearGradient>
  </defs>
  <path d="M32 4 56 18v28L32 60 8 46V18L32 4Z" stroke="url(#cmnGrad)" stroke-width="3.5" stroke-linejoin="round"/>
  <path d="M32 16 44 23v14L32 44 20 37V23l12-7Z" fill="url(#cmnGrad)" opacity=".18" stroke="url(#cmnGrad)" stroke-width="2" stroke-linejoin="round"/>
  <circle cx="32" cy="30" r="4.2" fill="url(#cmnGrad)"/>
  <circle cx="20" cy="23" r="2.4" fill="#38E1FF"/>
  <circle cx="44" cy="23" r="2.4" fill="#FF3D5A"/>
  <circle cx="32" cy="44" r="2.4" fill="#8B7CFF"/>
  <path d="M32 30 20 23M32 30l12-7M32 30v14" stroke="url(#cmnGrad)" stroke-width="1.6" opacity=".8"/>
</svg>"""


def logo_block(subtitle: str = "MACE Studio") -> None:
    st.markdown(
        f"""
<div class="cmn-logo">
  {logo_svg(42)}
  <div class="word"><b>CMN-MACE</b><span>{_esc(subtitle)}</span></div>
</div>""",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str | None = None, glyph: str = "⚛") -> None:
    st.markdown(
        f"""
<div class="cmn-page-title">
  <div class="glyph">{_esc(glyph)}</div>
  <h1>{_esc(title)}</h1>
</div>
{f'<p class="cmn-subtitle">{_esc(subtitle)}</p>' if subtitle else ''}
""",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str | None = None) -> None:
    st.markdown(
        f"""
<div class="cmn-section">
  <h3>{_esc(title)}</h3>
  {f'<p>{_esc(subtitle)}</p>' if subtitle else ''}
</div>""",
        unsafe_allow_html=True,
    )


def pill(text: str, tone: str = "") -> str:
    """Return HTML for a status pill. tone ∈ {ok, warn, bad, accent, primary, violet, ''}."""
    dot = '<span class="dot"></span>' if tone in ("ok", "warn", "bad") else ""
    return f'<span class="cmn-pill {tone}">{dot}{_esc(text)}</span>'


def pills(items: Iterable[tuple[str, str]]) -> None:
    st.markdown(
        '<div class="cmn-badges">' + "".join(pill(t, tone) for t, tone in items) + "</div>",
        unsafe_allow_html=True,
    )


def kpi(label: str, value: Any, sub: str | None = None, tone: str = "") -> str:
    return f"""
<div class="cmn-kpi {tone}">
  <div class="label">{_esc(label)}</div>
  <div class="value">{_esc(value)}</div>
  {f'<div class="sub">{_esc(sub)}</div>' if sub else ''}
</div>"""


def kpi_row(items: list[tuple], columns: int | None = None) -> None:
    """Render KPI tiles in a row. Each item: (label, value[, sub[, tone]])."""
    cols = st.columns(columns or len(items))
    for col, item in zip(cols, items):
        label, value, *rest = item
        sub = rest[0] if len(rest) > 0 else None
        tone = rest[1] if len(rest) > 1 else ""
        col.markdown(kpi(label, value, sub, tone), unsafe_allow_html=True)


def card(title: str, body: str, icon: str = "✦") -> str:
    return f"""
<div class="cmn-card">
  <div class="icon">{_esc(icon)}</div>
  <h4>{_esc(title)}</h4>
  <p>{_esc(body)}</p>
</div>"""


def card_grid(items: list[tuple[str, str, str]], columns: int = 4) -> None:
    """items: (icon, title, body)."""
    cols = st.columns(columns)
    for i, (icon, title, body) in enumerate(items):
        cols[i % columns].markdown(card(title, body, icon), unsafe_allow_html=True)


def step(num: int, title: str, body: str) -> str:
    return f"""
<div class="cmn-step">
  <div class="num">{num}</div>
  <div><h4>{_esc(title)}</h4><p>{_esc(body)}</p></div>
</div>"""


def empty_state(title: str, body: str, glyph: str = "🧬") -> None:
    st.markdown(
        f"""
<div class="cmn-empty">
  <div class="glyph">{_esc(glyph)}</div>
  <h3>{_esc(title)}</h3>
  <p>{_esc(body)}</p>
</div>""",
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, accent: str, subtitle: str, badges: list[tuple[str, str]]) -> None:
    st.markdown(
        f"""
<div class="cmn-hero">
  <span class="cmn-eyebrow">{_esc(eyebrow)}</span>
  <h1>{_esc(title)}<br><span class="cmn-grad-text">{_esc(accent)}</span></h1>
  <p>{_esc(subtitle)}</p>
  <div class="cmn-badges">{''.join(pill(t, tone) for t, tone in badges)}</div>
</div>""",
        unsafe_allow_html=True,
    )


def run_row(time: str, mode_label: str, formula: str, n_atoms: int, headline: str) -> str:
    return f"""
<div class="cmn-run">
  <span class="time">{_esc(time)}</span>
  {pill(mode_label, 'violet')}
  <span>{_esc(formula)} · {n_atoms}</span>
  <span class="head">{_esc(headline)}</span>
</div>"""


def footer(text: str, repo_url: str) -> None:
    st.markdown(
        f"""
<div class="cmn-footer">
  <span>{_esc(text)}</span>
  <a href="{_esc(repo_url)}" target="_blank">GitHub ↗</a>
  <a href="https://github.com/ACEsuit/mace" target="_blank">MACE ↗</a>
  <a href="https://wiki.fysik.dtu.dk/ase/" target="_blank">ASE ↗</a>
</div>""",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Plotly helpers
# ═══════════════════════════════════════════════════════════════════════════


def plotly_layout(height: int = 420) -> dict[str, Any]:
    """Base layout kwargs so charts blend with the active theme."""
    p = palette()
    return dict(
        template=p["plotly"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=p["text"], size=13),
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        hoverlabel=dict(font=dict(family="JetBrains Mono, monospace", size=12)),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.08, x=0),
    )


def chart_colors() -> dict[str, str]:
    p = palette()
    return {
        "primary": p["primary"],
        "accent": p["accent"],
        "violet": p["violet"],
        "success": p["success"],
        "warning": p["warning"],
        "muted": p["muted"],
        "grid": p["grid"],
        "text": p["text"],
        "bond": "#7B8496" if is_dark() else "#9AA3B2",
        "cell": "#C8D0E0" if is_dark() else "#1B2A4A",
    }
