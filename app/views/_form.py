"""Small Streamlit helpers shared by the Pool A/B pages (session-state backed inputs + example loading)."""
from __future__ import annotations

import math

import streamlit as st


def init_state(prefix: str, defaults: dict) -> None:
    """Give every input a starting value once, so widgets can be driven by session_state (examples, reset)."""
    for k, v in defaults.items():
        st.session_state.setdefault(f"{prefix}{k}", v)


def set_state(prefix: str, values: dict) -> None:
    """Callback: overwrite inputs (runs before the rerun, so it is allowed to touch widget keys)."""
    for k, v in values.items():
        st.session_state[f"{prefix}{k}"] = v
    st.session_state.pop(f"{prefix}__result", None)


def example_loader(prefix: str, examples: dict, defaults: dict | None = None, label: str = "Load an example") -> None:
    """Selectbox + 'Load' button (+ optional 'Reset') that fill the form from `examples` {name: values}."""
    if not examples:
        return
    names = list(examples)
    c1, c2, c3 = st.columns([3, 1, 1])
    pick = c1.selectbox(label, names, key=f"{prefix}__pick")
    c2.button("Load", key=f"{prefix}__load", use_container_width=True, on_click=set_state,
              args=(prefix, examples[pick]))
    if defaults is not None:
        c3.button("Reset", key=f"{prefix}__reset", use_container_width=True, on_click=set_state,
                  args=(prefix, defaults))


def step_for(stats: dict | None) -> float:
    """A sensible number_input step from a feature's training range."""
    if not stats:
        return 0.01
    span = float(stats.get("max", 1)) - float(stats.get("min", 0))
    if not span or not math.isfinite(span) or span <= 0:
        return 0.01
    return float(10 ** math.floor(math.log10(span / 100))) if span > 0 else 0.01


def fmt_for(step: float) -> str:
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return f"%.{min(decimals + 1, 6)}f"


def number_field(container, prefix: str, name: str, stats: dict | None = None, label: str | None = None,
                 help: str | None = None):
    step = step_for(stats)
    h = help
    if stats and h is None:
        h = f"Training range {stats['min']:.4g} – {stats['max']:.4g} (mean {stats['mean']:.4g})"
    return container.number_input(label or name, key=f"{prefix}{name}", step=step, format=fmt_for(step), help=h)


def select_field(container, prefix: str, name: str, options: list, label: str | None = None, blank: str = ""):
    """Selectbox whose options always include the current value (e.g. an example's rare category)."""
    opts = [blank] + [o for o in options if o != blank]
    cur = st.session_state.get(f"{prefix}{name}", blank)
    if cur is None:
        cur = blank
        st.session_state[f"{prefix}{name}"] = blank
    if cur not in opts:
        opts.append(cur)
    return container.selectbox(label or name, opts, key=f"{prefix}{name}")


def none_if_blank(v):
    return None if v is None or (isinstance(v, str) and v.strip() == "") else v
