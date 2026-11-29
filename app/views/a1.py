"""A1 · Breast cancer diagnosis from cell-nucleus measurements."""
import pandas as pd
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, number_field

P = "a1_"


def render():
    page_header("A1", "malignant = positive class")
    if missing_model_notice("A1"):
        return
    b = load_bundle("A1")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    feats, stats = b["features"], b["stats"]
    defaults = {f: round(float(stats[f]["mean"]), 6) for f in feats}
    init_state(P, defaults)
    st.session_state.setdefault(f"{P}thr", float(b["threshold"]))

    example_loader(P, {k: {f: float(v[f]) for f in feats} for k, v in b["examples"].items()}, defaults,
                   label="Load a test-set sample")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Cell-nucleus measurements")
        groups = {"Mean": [f for f in feats if f.startswith("mean ")],
                  "Standard error": [f for f in feats if f.endswith(" error")],
                  "Worst": [f for f in feats if f.startswith("worst ")]}
        other = [f for f in feats if not any(f in g for g in groups.values())]
        if other:
            groups["Other"] = other
        with st.form(f"{P}form"):
            for tab, (gname, fs) in zip(st.tabs(list(groups)), groups.items()):
                with tab:
                    cols = st.columns(2)
                    for i, f in enumerate(fs):
                        label = f.replace("mean ", "").replace("worst ", "").replace(" error", "")
                        number_field(cols[i % 2], P, f, stats.get(f), label=label.capitalize())
            submitted = st.form_submit_button("Predict diagnosis", type="primary", use_container_width=True)

    with right:
        st.markdown("#### Decision threshold")
        thr = st.slider("Predict malignant when P(malignant) ≥", 0.01, 0.99, key=f"{P}thr", step=0.01,
                        help=f"Notebook threshold (chosen on cross-validation): {b['threshold']:.3f}. "
                             "Lower it to catch more malignant cases at the cost of more false alarms.")
        if submitted:
            values = {f: st.session_state[f"{P}{f}"] for f in feats}
            st.session_state[f"{P}__result"] = T.predict_a1(b, values, thr)
        if st.session_state.get(f"{P}__result"):          # re-apply the (possibly moved) threshold to the last inputs
            st.session_state[f"{P}__result"] = T.predict_a1(b, {f: st.session_state[f"{P}{f}"] for f in feats}, thr)
        res = st.session_state.get(f"{P}__result")
        if res:
            malignant = res["label"] == "malignant"
            result_card("Predicted diagnosis", res["label"].upper(),
                        f"P(malignant) = {res['prob']:.3f} · threshold {res['threshold']:.2f}",
                        tone="red" if malignant else "green")
            st.progress(min(max(res["prob"], 0.0), 1.0), text=f"P(malignant) {res['prob']:.1%}")
            st.caption("Educational model trained on the Wisconsin Diagnostic dataset — not a medical device.")
        else:
            st.info("Enter measurements (or load a sample) and press **Predict diagnosis**.")

        if b.get("top_features"):
            st.markdown("#### Most important features")
            st.bar_chart(pd.Series(b["top_features"], name="importance"))
            st.caption("Random Forest impurity importances from the notebook.")
