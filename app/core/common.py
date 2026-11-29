"""Shared helpers for the AI-101 Model Studio app: task registry, paths, model loading and UI building blocks."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]          # repository root (…/AI101-ML-Assignment-<RollNo>)

TASKS = {
    "A1": {"folder": "A1_Breast_Cancer", "title": "Breast Cancer Diagnosis", "pool": "A", "icon": "🩺",
           "kind": "Binary classification", "files": ["A1_bundle.joblib"]},
    "A2": {"folder": "A2_Concrete_Strength", "title": "Concrete Strength", "pool": "A", "icon": "🏗️",
           "kind": "Regression", "files": ["A2_bundle.joblib"]},
    "A3": {"folder": "A3_Dry_Bean", "title": "Dry Bean Variety", "pool": "A", "icon": "🫘",
           "kind": "7-class classification", "files": ["A3_bundle.joblib"]},
    "B1": {"folder": "B1_Fake_Job_Postings", "title": "Fake Job Detector", "pool": "B", "icon": "🕵️",
           "kind": "Binary classification (text + metadata)", "files": ["B1_bundle.joblib"]},
    "B2": {"folder": "B2_Wine_Reviews", "title": "Wine Score Predictor", "pool": "B", "icon": "🍷",
           "kind": "Regression (text + metadata)", "files": ["B2_bundle.joblib"]},
    "B3": {"folder": "B3_Clothing_Reviews", "title": "Review Star Rating", "pool": "B", "icon": "⭐",
           "kind": "5-class ordinal (text + metadata)", "files": ["B3_bundle.joblib"]},
    "C1": {"folder": "C1_English_Urdu_Translation", "title": "English → Urdu Translator", "pool": "C", "icon": "🌐",
           "kind": "Seq2seq translation", "files": ["c1_seq2seq.pt", "spm_en.model", "spm_ur.model"]},
    "C2": {"folder": "C2_News_Summarisation", "title": "News Summariser", "pool": "C", "icon": "📰",
           "kind": "Seq2seq summarisation", "files": ["c2_summariser.pt", "c2_spm.model"]},
    "C3": {"folder": "C3_Image_Captioning", "title": "Image Captioner", "pool": "C", "icon": "🖼️",
           "kind": "Image → text", "files": ["c3_captioners.pt"]},
}
POOLS = {"A": "Pool A · Numerical", "B": "Pool B · Numbers + Text", "C": "Pool C · Sequence-to-Sequence"}


def model_dir(task_id: str) -> Path:
    return ROOT / TASKS[task_id]["folder"] / "models"


def model_status(task_id: str) -> tuple[bool, list[str]]:
    """(all files present?, list of missing files)."""
    missing = [f for f in TASKS[task_id]["files"] if not (model_dir(task_id) / f).exists()]
    return not missing, missing


@st.cache_resource(show_spinner="Loading model…")
def load_bundle(task_id: str):
    """Load a scikit-learn bundle saved by the notebook's last cell (Pools A and B)."""
    import joblib
    return joblib.load(model_dir(task_id) / f"{task_id}_bundle.joblib")


def sklearn_version_warning(bundle: dict) -> None:
    import sklearn
    trained = bundle.get("sklearn")
    if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        st.warning(f"Model was trained with scikit-learn {trained}, but this app runs {sklearn.__version__}. "
                   f"If predictions fail, install the same version: `pip install scikit-learn=={trained}`.")


# ----------------------------------------------------------------------------- UI building blocks
def page_header(task_id: str, subtitle: str = "") -> None:
    t = TASKS[task_id]
    st.markdown(
        f"""<div class="hero"><div class="hero-id">{task_id}</div>
        <div><h1>{t['icon']} {t['title']}</h1><p>{t['kind']}{' · ' + subtitle if subtitle else ''}</p></div></div>""",
        unsafe_allow_html=True)


def missing_model_notice(task_id: str) -> bool:
    """Show how to produce the model files; return True if the model is missing."""
    ok, missing = model_status(task_id)
    if ok:
        return False
    t = TASKS[task_id]
    where = ("run the notebook on Kaggle, download the zip from the Output panel and unzip it into"
             if t["pool"] == "C" else "run the notebook to the end (last cell saves the model) — it writes to")
    st.info(f"**Model not found.** To use this page, {where} `{t['folder']}/models/`.\n\n"
            f"Missing: {', '.join(f'`{m}`' for m in missing)}")
    return True


def metric_cards(metrics: dict, fmt: str = "{:.3f}") -> None:
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, (k, v) in zip(cols, metrics.items()):
        col.metric(k, fmt.format(v) if isinstance(v, (int, float)) else str(v))


def model_strip(model_name: str, metrics: dict, note: str = "Test-set metrics from your notebook run") -> None:
    st.markdown(f'<div class="strip"><b>Model:</b> {model_name} &nbsp;·&nbsp; <span>{note}</span></div>',
                unsafe_allow_html=True)
    metric_cards(metrics)


def result_card(title: str, value: str, caption: str = "", tone: str = "blue") -> None:
    st.markdown(f'<div class="result {tone}"><div class="r-title">{title}</div><div class="r-value">{value}</div>'
                f'<div class="r-cap">{caption}</div></div>', unsafe_allow_html=True)


def rtl(text: str) -> None:
    """Render Urdu (right-to-left) text."""
    st.markdown(f'<div class="rtl">{text}</div>', unsafe_allow_html=True)


CSS = """
<style>
:root { --blue:#1d4ed8; --blue-2:#3b82f6; --ink:#0f172a; --muted:#64748b; --glass:rgba(255,255,255,.72); }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #dbeafe 0%, transparent 60%),
                     radial-gradient(900px 500px at 110% 10%, #e0f2fe 0%, transparent 55%), #f8fafc; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b3aa8 0%,#1d4ed8 100%); }
section[data-testid="stSidebar"] * { color:#eef4ff !important; }
.hero { display:flex; gap:18px; align-items:center; padding:18px 22px; margin-bottom:14px; border-radius:18px;
        background:var(--glass); backdrop-filter: blur(10px); border:1px solid rgba(29,78,216,.15);
        box-shadow:0 8px 30px rgba(15,23,42,.06); }
.hero h1 { margin:0; font-size:1.7rem; color:var(--ink); }
.hero p { margin:2px 0 0; color:var(--muted); }
.hero-id { font-weight:800; font-size:1.3rem; color:#fff; background:linear-gradient(135deg,var(--blue),var(--blue-2));
           border-radius:14px; padding:12px 14px; min-width:56px; text-align:center; }
.strip { padding:10px 14px; border-radius:12px; background:#eff6ff; border:1px solid #bfdbfe; margin:6px 0 10px; color:var(--ink); }
.strip span { color:var(--muted); }
.result { padding:18px 20px; border-radius:16px; margin:8px 0; background:var(--glass); backdrop-filter: blur(8px);
          border:1px solid rgba(29,78,216,.18); box-shadow:0 6px 24px rgba(15,23,42,.06); }
.result .r-title { color:var(--muted); font-size:.85rem; text-transform:uppercase; letter-spacing:.06em; }
.result .r-value { font-size:2rem; font-weight:800; color:var(--blue); line-height:1.2; }
.result .r-cap { color:var(--muted); }
.result.red .r-value { color:#dc2626; } .result.green .r-value { color:#059669; } .result.amber .r-value { color:#d97706; }
.card { padding:16px; border-radius:16px; background:var(--glass); border:1px solid rgba(29,78,216,.15);
        box-shadow:0 6px 20px rgba(15,23,42,.05); height:100%; }
.card h3 { margin:0 0 4px; font-size:1.05rem; } .card p { margin:0; color:var(--muted); font-size:.88rem; }
.badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:.75rem; font-weight:700; }
.badge.ok { background:#dcfce7; color:#166534; } .badge.no { background:#fee2e2; color:#991b1b; }
.rtl { direction:rtl; text-align:right; font-size:1.35rem; line-height:2.1; padding:12px 16px; border-radius:12px;
       background:#fff; border:1px solid #e2e8f0; font-family:'Noto Nastaliq Urdu','Noto Naskh Arabic','Jameel Noori Nastaleeq',serif; }
div.stButton > button[kind="primary"] { background:linear-gradient(135deg,var(--blue),var(--blue-2)); border:0; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
