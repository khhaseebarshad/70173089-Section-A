"""C3 — Flickr8k image captioning: merge model (Model 1) vs Show-Attend-Tell (Model 2) on a frozen ResNet-50."""
import streamlit as st

from core.common import missing_model_notice, model_dir, model_strip, page_header, result_card


@st.cache_resource(show_spinner="Loading captioners + ResNet-50 (downloads ~100 MB of ImageNet weights on first use)…")
def _captioner():
    from core.seq_models import load_c3
    return load_c3(model_dir("C3"))


def _best_bleu(meta):
    """Best BLEU-4 per model from the saved results records."""
    out = {}
    for r in meta.get("results", []):
        name, b4 = str(r.get("Model", "")), r.get("BLEU-4")
        if name.startswith("Model") and b4 == b4 and b4 is not None:
            key = f"{name.split('–')[0].strip()} BLEU-4"
            out[key] = max(out.get(key, 0.0), float(b4))
    return out


def _attention_grid(img, words, A, max_words=10):
    import matplotlib.pyplot as plt
    import numpy as np
    words, A = words[:max_words], A[:max_words]
    n = len(words)
    if n == 0:
        return None
    cols = min(5, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    base = img.convert("RGB").resize((224, 224))
    for ax in axes:
        ax.axis("off")
    for t, (ax, w) in enumerate(zip(axes, words)):
        ax.imshow(base)
        ax.imshow(np.kron(A[t].reshape(7, 7), np.ones((32, 32))), alpha=0.55, cmap="jet")
        ax.set_title(w, fontsize=10)
    fig.tight_layout()
    return fig


def render():
    page_header("C3", "Flickr8k · frozen ResNet-50 encoder + LSTM decoders · BLEU-1…4")
    if missing_model_notice("C3"):
        return
    from PIL import Image
    cap = _captioner()
    model_strip("Model 1 – merge (ResNet-50 vector + LSTM) · Model 2 – Show-Attend-Tell (7×7 attention)",
                _best_bleu(cap.meta), note="Best test BLEU-4 per model from your notebook run")

    left, right = st.columns([2, 1])
    with right:
        source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
        decoding = st.radio("Decoding", ["Greedy", "Beam 3", "Beam 5"], index=1)
        show_attn = st.toggle("Show Model 2 attention maps", value=True)
    with left:
        f = st.file_uploader("Image (JPG/PNG)", type=["jpg", "jpeg", "png"]) if source == "Upload" \
            else st.camera_input("Take a photo")
    if f is None:
        st.caption("Flickr8k contains everyday scenes of people and animals — photos like that work best.")
        return

    img = Image.open(f).convert("RGB")
    with left:
        st.image(img, use_container_width=True)
    with st.spinner("Extracting ResNet-50 features and decoding…"):
        feats = cap.features(img)
        g_attn_words, A = cap.greedy(feats, "attn")
        if decoding == "Greedy":
            w1 = cap.greedy(feats, "merge")[0]; w2 = g_attn_words
        else:
            k = int(decoding.split()[1])
            w1 = cap.beam(feats, "merge", k=k); w2 = cap.beam(feats, "attn", k=k)

    c1, c2 = st.columns(2)
    with c1:
        result_card("Model 1 · merge", "", decoding)
        st.markdown(f"### {' '.join(w1) or '∅'}")
    with c2:
        result_card("Model 2 · Show-Attend-Tell", "", decoding)
        st.markdown(f"### {' '.join(w2) or '∅'}")

    if show_attn and A is not None:
        st.markdown("#### Where Model 2 looks for each word (greedy decoding)")
        fig = _attention_grid(img, g_attn_words, A)
        if fig is not None:
            st.pyplot(fig)
