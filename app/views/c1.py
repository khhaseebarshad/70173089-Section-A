"""C1 — English → Urdu translation: trained BiGRU+attention (Model 1) vs pretrained MarianMT (Model 2)."""
import streamlit as st

from core.common import missing_model_notice, model_dir, model_strip, page_header, rtl

EXAMPLES = [
    "How are you today?",
    "The weather is very hot in Lahore this week.",
    "Please close the door when you leave.",
    "I am a student at the university.",
    "Where is the nearest hospital?",
]


@st.cache_resource(show_spinner="Loading Model 1 (BiGRU + attention)…")
def _model1():
    from core.seq_models import load_c1
    return load_c1(model_dir("C1"))


@st.cache_resource(show_spinner="Loading MarianMT (downloads ~300 MB on first use)…")
def _marian():
    from core.seq_models import MarianTranslator
    return MarianTranslator()


def _attention_plot(src_pieces, tgt_pieces, A):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(4, 0.55 * len(src_pieces)), max(3, 0.4 * len(tgt_pieces))))
    ax.imshow(A[:len(tgt_pieces), :len(src_pieces)], cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(src_pieces))); ax.set_xticklabels(src_pieces, rotation=90, fontsize=8)
    ax.set_yticks(range(len(tgt_pieces))); ax.set_yticklabels(tgt_pieces, fontsize=8)
    ax.set_xlabel("English source subwords"); ax.set_ylabel("Generated Urdu subwords")
    ax.set_title("Bahdanau attention (greedy decoding)")
    fig.tight_layout()
    return fig


def render():
    page_header("C1", "OPUS-100 en–ur · sacreBLEU / chrF")
    if missing_model_notice("C1"):
        return
    from core.seq_models import results_metrics
    m1 = _model1()
    model_strip("Model 1 – BiGRU encoder + Bahdanau attention (SentencePiece 8k)",
                results_metrics(m1.meta, "beam", ["BLEU", "chrF"]) or results_metrics(m1.meta, "Model 1", ["BLEU", "chrF"]),
                note="Test BLEU / chrF of Model 1 (beam) from your notebook run")

    c_in, c_opt = st.columns([3, 1])
    with c_opt:
        ex = st.selectbox("Example sentence", ["—"] + EXAMPLES)
        mode = st.radio("Model 1 decoding", ["Beam search", "Greedy"], horizontal=False)
        k = st.slider("Beam size k", 2, 8, 4, disabled=mode == "Greedy")
        use_marian = st.toggle("Compare with MarianMT", value=True)
        show_attn = st.toggle("Show attention heat-map", value=False)
    with c_in:
        default = EXAMPLES[0] if ex == "—" else ex
        text = st.text_area("English sentence", value=default, height=120, max_chars=400,
                            help="Model 1 was trained on sentences of ≤ 30 words; short sentences work best.")
        go = st.button("Translate", type="primary", use_container_width=True)

    if not go or not text.strip():
        return
    sent = " ".join(text.split())
    if len(sent.split()) > 30:
        st.caption("⚠️ Longer than the 30-word training limit — expect weaker Model 1 output.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Model 1 · BiGRU + attention")
        with st.spinner("Decoding…"):
            greedy_out, src_p, tgt_p, A = m1.greedy(sent)
            out = greedy_out if mode == "Greedy" else m1.beam(sent, k=k)
        rtl(out or "∅")
        st.caption(f"{'Greedy' if mode == 'Greedy' else f'Beam k={k}'} · {len(out.split())} words")
    with col2:
        st.markdown("#### Model 2 · MarianMT opus-mt-en-ur")
        if use_marian:
            try:
                with st.spinner("Translating with MarianMT…"):
                    rtl(_marian().translate(sent))
                st.caption("Pretrained, beam 4 · not fine-tuned")
            except Exception as e:  # no internet / transformers missing
                st.warning(f"MarianMT unavailable ({type(e).__name__}). It needs `transformers`, `sentencepiece` "
                           "and an internet connection the first time to download the model.")
        else:
            st.caption("Turned off.")

    if show_attn:
        st.pyplot(_attention_plot(src_p, tgt_p, A), use_container_width=False)
        st.caption("Rows are generated Urdu subwords (SentencePiece pieces), columns are English subwords. "
                   "Urdu pieces may display unjoined in matplotlib.")
