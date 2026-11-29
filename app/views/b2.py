"""B2 · Wine critic-score predictor (tasting note + price + origin)."""
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, none_if_blank, select_field

P = "b2_"
CAT_LABELS = {"country": "Country", "province": "Province / region", "variety": "Grape variety",
              "winery": "Winery", "taster_name": "Taster"}


def _to_state(r: dict, price_median: float) -> dict:
    s = {"description": r.get("description") or "", "price_unknown": r.get("price") is None,
         "price": float(r["price"]) if r.get("price") is not None else price_median}
    s.update({k: r.get(k) or "Unknown" for k in CAT_LABELS})
    return s


def render():
    page_header("B2", "predicts WineEnthusiast points (80–100)")
    if missing_model_notice("B2"):
        return
    b = load_bundle("B2")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    pm = float(b.get("price_median", 25.0))
    defaults = {"description": "", "price": pm, "price_unknown": False, **{k: "Unknown" for k in CAT_LABELS}}
    init_state(P, defaults)
    examples = {f"Test review {i + 1} (actual {r['points']} pts)": _to_state(r, pm) for i, r in enumerate(b.get("examples", []))}
    example_loader(P, examples, defaults, label="Load a test-set review")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form(f"{P}form"):
            st.text_area("Tasting note", key=f"{P}description", height=150,
                         placeholder="e.g. Ripe black cherry and cassis, firm tannins, long spicy finish…")
            c1, c2 = st.columns([2, 1])
            c1.number_input("Price (USD per bottle)", min_value=1.0, step=1.0, key=f"{P}price")
            c2.checkbox("Price unknown", key=f"{P}price_unknown")
            cols = st.columns(2)
            for i, (k, lbl) in enumerate(CAT_LABELS.items()):
                select_field(cols[i % 2], P, k, b.get("options", {}).get(k, []), label=lbl, blank="Unknown")
            submitted = st.form_submit_button("Predict score", type="primary", use_container_width=True)
    if submitted:
        st.session_state[f"{P}__result"] = True

    with right:
        if not st.session_state.get(f"{P}__result"):
            st.info("Write or load a tasting note and press **Predict score**.")
            return
        desc = st.session_state[f"{P}description"]
        if not desc.strip():
            st.warning("The tasting note is empty — the prediction will rely on price and origin only.")
        fields = {"description": desc,
                  "price": None if st.session_state[f"{P}price_unknown"] else st.session_state[f"{P}price"],
                  **{k: none_if_blank(st.session_state[f"{P}{k}"]) for k in CAT_LABELS}}
        res = T.predict_b2(b, **fields)
        tone = "green" if res["points"] >= 90 else "blue" if res["points"] >= 85 else "amber"
        result_card("Predicted score", f"{res['points']:.1f} pts", res["band"], tone=tone)
        st.progress(min(max((res["points"] - 80) / 20, 0.0), 1.0), text="80 ←  scale  → 100")
        st.caption("The model regresses towards the mean: very low (80–82) and very high (95+) wines are "
                   "pulled towards the middle — see the error-by-band table in the report.")
