"""B3 · Star-rating predictor for clothing reviews (text + reviewer/product metadata)."""
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, none_if_blank, select_field

P = "b3_"
CATS = {"division": ("Division Name", "Division"), "department": ("Department Name", "Department"),
        "class_name": ("Class Name", "Product class")}


def _to_state(r: dict) -> dict:
    s = {"title": r.get("Title") or "", "review": r.get("Review Text") or "",
         "age": int(r["Age"]) if r.get("Age") is not None else 35,
         "feedback": int(r.get("Positive Feedback Count") or 0)}
    s.update({k: r.get(col) or "" for k, (col, _) in CATS.items()})
    return s


def stars(n: int) -> str:
    n = max(1, min(5, int(n)))
    return "★" * n + "☆" * (5 - n)


def render():
    page_header("B3", "predicts 1–5 stars · Recommended IND is never used")
    if missing_model_notice("B3"):
        return
    b = load_bundle("B3")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    defaults = {"title": "", "review": "", "age": 35, "feedback": 0, **{k: "" for k in CATS}}
    init_state(P, defaults)
    examples = {f"Test review {i + 1} (actual {int(r['Rating'])}★)": _to_state(r) for i, r in enumerate(b.get("examples", []))}
    example_loader(P, examples, defaults, label="Load a test-set review")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form(f"{P}form"):
            st.text_input("Review title", key=f"{P}title")
            st.text_area("Review", key=f"{P}review", height=150,
                         placeholder="e.g. Beautiful fabric but the sizing runs small, had to return it…")
            c1, c2 = st.columns(2)
            c1.number_input("Reviewer age", min_value=16, max_value=100, step=1, key=f"{P}age")
            c2.number_input("Positive feedback count", min_value=0, step=1, key=f"{P}feedback")
            cols = st.columns(3)
            for col, (k, (bcol, lbl)) in zip(cols, CATS.items()):
                select_field(col, P, k, b.get("options", {}).get(bcol, []), label=lbl, blank="")
            submitted = st.form_submit_button("Predict rating", type="primary", use_container_width=True)
    if submitted:
        st.session_state[f"{P}__result"] = True

    with right:
        if not st.session_state.get(f"{P}__result"):
            st.info("Write or load a review and press **Predict rating**.")
            return
        if not (st.session_state[f"{P}title"].strip() or st.session_state[f"{P}review"].strip()):
            st.warning("Both title and review are empty — the model has no text to read.")
        res = T.predict_b3(b, title=st.session_state[f"{P}title"], review=st.session_state[f"{P}review"],
                           age=st.session_state[f"{P}age"], feedback_count=st.session_state[f"{P}feedback"],
                           **{k: none_if_blank(st.session_state[f"{P}{k}"]) for k in CATS})
        tone = "green" if res["stars"] >= 4 else "amber" if res["stars"] == 3 else "red"
        result_card("Predicted rating", f"{stars(res['stars'])}", f"{res['stars']} of 5 stars", tone=tone)
        if res["sentiment"]:
            sent_tone = {"positive": "green", "neutral": "amber", "negative": "red"}.get(res["sentiment"], "blue")
            cap = ""
            if res["sentiment_probs"] is not None:
                cap = " · ".join(f"{k} {v:.0%}" for k, v in res["sentiment_probs"].items())
            result_card("3-class sentiment model", res["sentiment"].capitalize(), cap, tone=sent_tone)
        if res["probs"] is not None:
            st.markdown("##### Scores per star rating")
            st.bar_chart(res["probs"].rename("score"))
            st.caption(f"Scores: {res['prob_source']}.")
