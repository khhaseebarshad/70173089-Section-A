"""B1 · Fraudulent job-posting detector (TF-IDF text + structured metadata)."""
import streamlit as st

from core import tabular as T
from core.common import (load_bundle, missing_model_notice, model_strip, page_header, result_card,
                         sklearn_version_warning)
from views._form import example_loader, init_state, none_if_blank, select_field

P = "b1_"
TEXT_FIELDS = {"title": "Job title", "company_profile": "Company profile", "description": "Job description",
               "requirements": "Requirements", "benefits": "Benefits"}
SHORT_FIELDS = {"location": "Location (e.g. US, NY, New York)", "salary_range": "Salary range (e.g. 40000-60000)",
                "department": "Department"}
CAT_LABELS = {"employment_type": "Employment type", "required_experience": "Required experience",
              "required_education": "Required education", "industry": "Industry", "function": "Function"}
FLAG_LABELS = {"telecommuting": "Remote / telecommuting", "has_company_logo": "Company logo present",
               "has_questions": "Screening questions present"}


def _blank_defaults():
    d = {k: "" for k in list(TEXT_FIELDS) + list(SHORT_FIELDS) + list(CAT_LABELS)}
    d.update({k: False for k in FLAG_LABELS})
    d.update({"has_company_logo": True})
    return d


def _to_state(raw: dict) -> dict:
    out = _blank_defaults()
    for k, v in raw.items():
        if k in FLAG_LABELS:
            out[k] = bool(v)
        elif k in out:
            out[k] = "" if v is None else str(v)
    return out


def render():
    page_header("B1", "flags likely fraudulent job adverts")
    if missing_model_notice("B1"):
        return
    b = load_bundle("B1")
    sklearn_version_warning(b)
    model_strip(b["model_name"], b["metrics"])

    defaults = _blank_defaults()
    init_state(P, defaults)
    example_loader(P, {k: _to_state(v) for k, v in b.get("examples", {}).items()}, defaults,
                   label="Load an example posting")

    is_prob = hasattr(b["model"].named_steps["clf"], "predict_proba")
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form(f"{P}form"):
            st.text_input(TEXT_FIELDS["title"], key=f"{P}title")
            for k in ["company_profile", "description", "requirements", "benefits"]:
                st.text_area(TEXT_FIELDS[k], key=f"{P}{k}", height=110 if k == "description" else 80)
            c = st.columns(3)
            for col, (k, lbl) in zip(c, SHORT_FIELDS.items()):
                col.text_input(lbl, key=f"{P}{k}")
            c = st.columns(3)
            for i, (k, lbl) in enumerate(CAT_LABELS.items()):
                select_field(c[i % 3], P, k, b.get("options", {}).get(k, []), label=lbl, blank="")
            c = st.columns(3)
            for col, (k, lbl) in zip(c, FLAG_LABELS.items()):
                col.checkbox(lbl, key=f"{P}{k}")
            submitted = st.form_submit_button("Check posting", type="primary", use_container_width=True)

    with right:
        st.markdown("#### Decision threshold")
        if is_prob:
            st.session_state.setdefault(f"{P}thr", float(min(max(b["threshold"], 0.01), 0.99)))
            thr = st.slider("Flag as fraud when P(fraud) ≥", 0.01, 0.99, key=f"{P}thr", step=0.01,
                            help=f"Notebook threshold (best F1 on validation): {b['threshold']:.3f}")
        else:
            st.session_state.setdefault(f"{P}thr", float(b["threshold"]))
            thr = st.slider("Flag as fraud when SVM margin ≥", -3.0, 3.0, key=f"{P}thr", step=0.05,
                            help=f"Notebook threshold (best F1 on validation): {b['threshold']:.3f}")
        raw = {k: none_if_blank(st.session_state[f"{P}{k}"]) for k in list(TEXT_FIELDS) + list(SHORT_FIELDS) + list(CAT_LABELS)}
        raw.update({k: bool(st.session_state[f"{P}{k}"]) for k in FLAG_LABELS})
        if submitted:
            st.session_state[f"{P}__result"] = True
        if not st.session_state.get(f"{P}__result"):
            st.info("Fill in the posting (or load an example) and press **Check posting**.")
            return
        res = T.predict_b1(b, raw, thr)
        fraud = res["label"] == "fraudulent"
        score_txt = f"P(fraud) = {res['score']:.3f}" if is_prob else f"SVM margin = {res['score']:.3f}"
        result_card("Verdict", "LIKELY FRAUD" if fraud else "LOOKS REAL", f"{score_txt} · threshold {thr:.2f}",
                    tone="red" if fraud else "green")
        if is_prob:
            st.progress(min(max(res["score"], 0.0), 1.0), text=f"P(fraud) {res['score']:.1%}")
        missing = [lbl for k, lbl in {**TEXT_FIELDS, **SHORT_FIELDS, **CAT_LABELS}.items() if raw.get(k) is None]
        if missing:
            st.caption("Empty fields (missingness is itself a signal the model uses): " + ", ".join(missing))
