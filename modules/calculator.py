"""
MACE calculator setup and device detection.
"""

from __future__ import annotations

from typing import Literal

import streamlit as st

DType = Literal["float32", "float64"]

# --- optional torch import ---------------------------------------------------
try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

# --- optional mace import (needs matscipy which requires a C compiler) -------
try:
    from mace.calculators import mace_mp as _mace_mp  # noqa: F401

    _MACE_AVAILABLE = True
except Exception:  # ImportError, OSError (missing DLLs)…
    _MACE_AVAILABLE = False


def detect_device() -> str:
    """Return ``'cuda'`` if a GPU is available, otherwise ``'cpu'``."""
    if _TORCH_AVAILABLE:
        try:
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover
            return "cpu"
    return "cpu"


def gpu_name() -> str | None:
    """Return the name of the first CUDA device, if any."""
    if _TORCH_AVAILABLE:
        try:
            if torch.cuda.is_available():
                return torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            return None
    return None


def is_mace_available() -> bool:
    """Return True if the MACE package was imported successfully."""
    return _MACE_AVAILABLE


def mace_version() -> str | None:
    if not _MACE_AVAILABLE:
        return None
    try:
        import mace

        return getattr(mace, "__version__", None)
    except Exception:  # pragma: no cover
        return None


@st.cache_resource(show_spinner=False)
def get_calculator(
    model: str,
    device: str,
    default_dtype: DType,
    dispersion: bool = False,
):
    """Load and cache a MACE-MP calculator.

    Parameters
    ----------
    model:
        A MACE-MP model key (``'small'``, ``'medium'``, ``'large'``,
        ``'medium-mpa-0'``, ``'medium-omat-0'`` …) or a path to a ``.model``.
    device:
        ``'cpu'`` or ``'cuda'``.
    default_dtype:
        ``'float32'`` or ``'float64'``.
    dispersion:
        Add Grimme D3 corrections (requires ``torch-dftd``).
    """
    if not _MACE_AVAILABLE:
        raise RuntimeError(
            "MACE is not available in this environment.\n\n"
            "Install it in the active environment with:\n"
            "  pip install mace-torch"
        )

    from mace.calculators import mace_mp

    return mace_mp(
        model=model,
        device=device,
        default_dtype=default_dtype,
        dispersion=dispersion,
    )
