"""A2 · Concrete compressive strength from mix design and age."""
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, number_field

P = "a2_"
LABELS = {"cement": "Cement (kg/m³)", "slag": "Blast-furnace slag (kg/m³)", "fly_ash": "Fly ash (kg/m³)",
          "water": "Water (kg/m³)", "superplasticizer": "Superplasticizer (kg/m³)",
          "coarse_agg": "Coarse aggregate (kg/m³)", "fine_agg": "Fine aggregate (kg/m³)", "age": "Age (days)"}


def render():
    page_header("A2", "predicts compressive strength in MPa")
    if missing_model_notice("A2"):
        return
    b = load_bundle("A2")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    base, stats = b["base_features"], b["stats"]
    defaults = {f: round(float(stats[f]["mean"]), 2) for f in base}
    defaults["age"] = 28.0
    init_state(P, defaults)
    examples = {f"Test sample {i + 1} (actual {r['strength']:.1f} MPa)": {f: float(r[f]) for f in base}
                for i, r in enumerate(b.get("examples", []))}
    example_loader(P, examples, defaults, label="Load a test-set mix")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("#### Mix design")
        with st.form(f"{P}form"):
            cols = st.columns(2)
            for i, f in enumerate(base):
                number_field(cols[i % 2], P, f, stats.get(f), label=LABELS.get(f, f))
            submitted = st.form_submit_button("Predict strength", type="primary", use_container_width=True)
    values = {f: st.session_state[f"{P}{f}"] for f in base}
    if submitted:
        st.session_state[f"{P}__result"] = True

    with right:
        if not st.session_state.get(f"{P}__result"):
            st.info("Set the mix (or load a test mix) and press **Predict strength**.")
            return
        if values["cement"] <= 0 or values["age"] <= 0:
            st.error("Cement and age must be greater than zero.")
            return
        mpa = T.predict_a2(b, values)
        wc = values["water"] / values["cement"]
        c1, c2 = st.columns(2)
        with c1:
            result_card("Predicted strength", f"{mpa:.1f} MPa", f"at {values['age']:.0f} days")
        with c2:
            tone = "green" if wc <= 0.45 else "amber" if wc <= 0.6 else "red"
            result_card("Water / cement ratio", f"{wc:.2f}", "lower w/c → stronger concrete (Abrams' law)", tone=tone)
        st.markdown("#### Strength development for this mix")
        curve = T.strength_curve(b, values)
        st.line_chart(curve.set_index("age (days)"))
        st.caption("Same mix, age varied from 1 to 365 days. Predictions outside the training range "
                   f"(age {stats['age']['min']:.0f}–{stats['age']['max']:.0f} days) are extrapolations.")
