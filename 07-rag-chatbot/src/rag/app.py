"""Interface de chat Streamlit.

Usage : streamlit run src/rag/app.py
"""
from __future__ import annotations

import re

import streamlit as st

from rag.pipeline import Source, extract_citations
from rag.service import default_pipeline

st.set_page_config(page_title="Assistant RH · droit du travail", page_icon="⚖️", layout="centered")
st.title("Assistant RH : droit du travail")
st.caption("Réponses générées par un LLM local à partir des 260 fiches officielles de travail-emploi.gouv.fr. "
           "Chaque affirmation renvoie à sa source.")


@st.cache_resource(show_spinner="Chargement de l'index et du modèle d'embeddings…")
def pipeline():
    return default_pipeline()


def linkify(text: str, sources) -> str:
    urls = {s.number: s.url for s in sources}
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})"
                  if int(m.group(1)) in urls else m.group(0), text)


def show_sources(sources, cited):
    with st.expander(f"Sources ({len(cited)} citée(s) sur {len(sources)} consultées)"):
        for s in sources:
            badge = "✅" if s.number in cited else "▫️"
            st.markdown(f"{badge} **[{s.number}] [{s.title}]({s.url})**  · similarité {s.score:.2f}")
            st.caption(s.text[:400] + ("…" if len(s.text) > 400 else ""))


if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            show_sources(turn["sources"], turn["cited"])

with st.sidebar:
    st.subheader("Exemples")
    examples = ["Combien de jours de congés payés acquiert-on par mois ?",
                "Un salarié qui démissionne peut-il toucher le chômage ?",
                "Quelles contreparties pour le travail de nuit ?"]
    clicked = next((e for e in examples if st.button(e, use_container_width=True)), None)
    st.divider()
    st.caption("Les réponses peuvent contenir des erreurs : vérifiez toujours la fiche source.")

question = st.chat_input("Posez votre question sur le droit du travail…") or clicked
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        pipe = pipeline()
        hits = pipe.retriever.retrieve(question, pipe.k)
        sources = [Source(i, c.title, c.url, c.text, s, c.chunk_id) for i, (c, s) in enumerate(hits, start=1)]
        # Streaming : le premier mot s'affiche dès que le LLM commence à générer
        text = st.write_stream(pipe.llm.stream(pipe.build_messages(question, hits), max_tokens=pipe.max_tokens))
        cited = extract_citations(text, len(sources))
        show_sources(sources, cited)
    st.session_state.history.append({"role": "assistant", "content": linkify(text, sources),
                                     "sources": sources, "cited": cited})
