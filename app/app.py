"""AI-101 Model Studio — one app to use all nine trained models.

Run from the repository root:
    streamlit run app/app.py
"""
import importlib
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.common import TASKS, POOLS, inject_css, model_status  # noqa: E402

st.set_page_config(page_title="AI-101 Model Studio", page_icon="🧠", layout="wide")
inject_css()

# ----------------------------------------------------------------------------- sidebar navigation
labels = ["🏠 Home"] + [f"{t['icon']} {k} · {t['title']}" for k, t in TASKS.items()]
ids = ["HOME"] + list(TASKS)
if "page" not in st.session_state:
    st.session_state.page = "HOME"
with st.sidebar:
    st.markdown("## 🧠 AI-101 Model Studio")
    st.caption("Three data modalities · nine models")
    choice = st.radio("Navigate", labels, index=ids.index(st.session_state.page), label_visibility="collapsed")
    st.session_state.page = ids[labels.index(choice)]
    st.divider()
    ready = sum(model_status(k)[0] for k in TASKS)
    st.caption(f"Models found: **{ready} / {len(TASKS)}**")


def home():
    st.markdown("""<div class="hero"><div class="hero-id">AI</div><div><h1>AI-101 Model Studio</h1>
    <p>Use every trained model from the assignment in one place — pick a task on the left or below.</p></div></div>""",
                unsafe_allow_html=True)
    for pool, pool_name in POOLS.items():
        st.subheader(pool_name)
        cols = st.columns(3)
        for col, (k, t) in zip(cols, [(k, t) for k, t in TASKS.items() if t["pool"] == pool]):
            ok, _ = model_status(k)
            badge = '<span class="badge ok">model ready</span>' if ok else '<span class="badge no">model missing</span>'
            with col:
                st.markdown(f'<div class="card"><h3>{t["icon"]} {k} · {t["title"]}</h3><p>{t["kind"]}</p><br>{badge}</div>',
                            unsafe_allow_html=True)
                if st.button(f"Open {k}", key=f"open_{k}", use_container_width=True):
                    st.session_state.page = k
                    st.rerun()
    with st.expander("How to get the model files"):
        st.markdown("""
* **Pools A & B:** run the task notebook to the end — the last cell writes `models/<ID>_bundle.joblib`.
  Run this app with the **same scikit-learn version** that trained the model.
* **Pool C:** run the notebook on Kaggle, download `<ID>_models.zip` from the *Output* panel and unzip it into
  `<task folder>/models/`. C1/C2/C3 also download MarianMT / ResNet-50 weights on first use (internet needed once).
""")


page = st.session_state.page
if page == "HOME":
    home()
else:
    try:
        importlib.import_module(f"views.{page.lower()}").render()
    except ModuleNotFoundError as e:
        st.error(f"Page module missing: {e}")
