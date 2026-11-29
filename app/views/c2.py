"""C2 — XSum abstractive summarisation: Lead-1 vs BiLSTM+attention (Model 1) vs fine-tuned transformer (Model 2)."""
import streamlit as st

from core.common import missing_model_notice, model_dir, model_strip, page_header, result_card

SAMPLE = """A new public library has opened in the centre of the city after three years of construction.
The four-storey building holds more than 120,000 books and includes a children's floor, study rooms and a digital lab with free internet access.
City officials said the project cost about 2.5 billion rupees and was funded jointly by the provincial government and a private foundation.
On its first day, more than 4,000 visitors queued outside before the doors opened at nine in the morning.
"We wanted a place where students who cannot afford books or internet at home can learn for free," the head librarian said.
The library will stay open until 10pm on weekdays, and membership is free for anyone with a national identity card or a school ID.
Critics had questioned the cost during construction, but local residents said the building was already busy with students preparing for exams."""


@st.cache_resource(show_spinner="Loading Model 1 (BiLSTM + attention)…")
def _summariser():
    from core.seq_models import load_c2
    return load_c2(model_dir("C2"))


@st.cache_resource(show_spinner="Loading Model 2 (fine-tuned transformer)…")
def _m2_loaded(_s):
    _s.load_m2()
    return True


def render():
    page_header("C2", "XSum one-sentence summaries · ROUGE-1/2/L")
    if missing_model_notice("C2"):
        return
    from core.seq_models import first_sentence, results_metrics
    s = _summariser()
    m2_name = s.meta.get("m2_name", "fine-tuned model")
    model_strip(f"Model 1 – BiLSTM + attention · Model 2 – {m2_name}",
                results_metrics(s.meta, "Model 2", ["rouge1", "rouge2", "rougeL"]),
                note="Test ROUGE (F1 ×100) of Model 2 from your notebook run")

    left, right = st.columns([3, 1])
    with right:
        use_sample = st.toggle("Use the sample article", value=True)
        m1_mode = st.radio("Model 1 decoding", ["Beam search", "Greedy"])
        k1 = st.slider("Model 1 beam size", 2, 8, 4, disabled=m1_mode == "Greedy")
        st.divider()
        if s.has_m2:
            k2 = st.slider("Model 2 beam size", 1, 8, 4)
            max_new = st.slider("Model 2 max new tokens", 16, 128, int(s.m2_tgt), step=8)
        else:
            st.caption(f"Model 2 folder `models/c2_m2` not found — only Lead-1 and Model 1 will run.")
    with left:
        article = st.text_area("News article", value=SAMPLE if use_sample else "", height=300,
                               placeholder="Paste a BBC-style news article (one sentence per line works best)…")
        go = st.button("Summarise", type="primary", use_container_width=True)

    if not go or not article.strip():
        return
    n_words = len(article.split())
    st.caption(f"Article: {n_words} words · Model 1 reads the first {s.src_max} subwords, "
               f"Model 2 the first {s.m2_src} tokens.")

    cols = st.columns(3 if s.has_m2 else 2)
    lead = first_sentence(article)
    with cols[0]:
        result_card("Lead-1 baseline", "", f"{len(lead.split())} words")
        st.write(lead)
    with cols[1]:
        with st.spinner("Model 1 decoding…"):
            out1 = s.m1_greedy(article) if m1_mode == "Greedy" else s.m1_beam(article, k=k1)
        result_card("Model 1 · BiLSTM + attention", "", f"{'greedy' if m1_mode == 'Greedy' else f'beam {k1}'} · {len(out1.split())} words")
        st.write(out1 or "∅")
    if s.has_m2:
        with cols[2]:
            try:
                with st.spinner("Model 2 generating…"):
                    _m2_loaded(s)
                    out2 = s.m2_generate(article, num_beams=k2, max_new_tokens=max_new)
                result_card(f"Model 2 · {m2_name}", "", f"beam {k2}, no_repeat_ngram_size=3 · {len(out2.split())} words")
                st.write(out2)
            except Exception as e:
                st.warning(f"Model 2 failed to load ({type(e).__name__}: {e}). Check that `transformers` is installed "
                           "and `models/c2_m2` holds the saved model and tokenizer.")
    st.info("XSum summaries are highly abstractive — check each output against the article for facts it does not "
            "contain (hallucination).")
