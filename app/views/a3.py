"""A3 · Dry bean variety from 16 shape features."""
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, number_field

P = "a3_"


def render():
    page_header("A3", "7 varieties from image-derived shape features")
    if missing_model_notice("A3"):
        return
    b = load_bundle("A3")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    feats, stats = b["features"], b["stats"]
    defaults = {f: round(float(stats[f]["mean"]), 6) for f in feats}
    init_state(P, defaults)
    examples = {f"A real {c} bean (test set)": {f: float(v[f]) for f in feats} for c, v in b["examples"].items()}
    example_loader(P, examples, defaults, label="Load a test-set bean")

    st.markdown("#### Shape features")
    with st.form(f"{P}form"):
        cols = st.columns(4)
        for i, f in enumerate(feats):
            number_field(cols[i % 4], P, f, stats.get(f))
        submitted = st.form_submit_button("Classify bean", type="primary", use_container_width=True)
    if submitted:
        st.session_state[f"{P}__result"] = T.predict_a3(b, {f: st.session_state[f"{P}{f}"] for f in feats})

    res = st.session_state.get(f"{P}__result")
    if not res:
        st.info("Enter the 16 features (or load a test-set bean) and press **Classify bean**.")
        return
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        conf = f"confidence {res['probs'].iloc[0]:.1%}" if res["probs"] is not None else ""
        result_card("Predicted variety", res["label"], conf)
        st.caption(f"Scores: {res['prob_source']}.")
    with c2:
        if res["probs"] is not None:
            st.bar_chart(res["probs"].rename("score"))
        else:
            st.caption("This model does not output class scores.")
