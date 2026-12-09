"""Application web : déposer un enregistrement, obtenir transcription attribuée et compte rendu.

meeting-app            # http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .asr import MODELS
from .config import WHISPER_MODEL

AUTO = "Automatique"


def run(audio_path, whisper_model, n_speakers, summary_lang, with_summary, progress=None):
    import gradio as gr

    from .pipeline import process

    if not audio_path:
        raise gr.Error("Déposez ou enregistrez un fichier audio.")
    prog = progress or gr.Progress()
    n = None if n_speakers in (None, AUTO) else int(n_speakers)
    try:
        res = process(audio_path, whisper_model, None, n, "fr" if summary_lang == "Français" else "en",
                      summarize=with_summary, progress=lambda f, m: prog(f, desc=m))
    except Exception as e:   # serveur LLM injoignable, fichier illisible…
        raise gr.Error(f"Échec du traitement : {e}") from e
    fr = summary_lang == "Français"
    cr = res.report.markdown(fr=fr) if res.report else "_Compte rendu désactivé._"
    info = (f"{res.duration_s / 60:.1f} min d'audio · langue détectée : {res.language} · "
            f"{len(res.speakers)} locuteur(s) · " + " · ".join(f"{k.replace('_s', '')} {v:.0f} s"
                                                            for k, v in res.timings.items()))
    md = cr + ("\n## Transcription\n\n" if fr else "\n## Transcript\n\n") + res.transcript_text + "\n"
    out = Path(tempfile.mkdtemp()) / "compte_rendu.md"
    out.write_text(md, encoding="utf-8")
    return cr, res.transcript_text, info, str(out)


def build():
    import gradio as gr

    with gr.Blocks(title="Assistant de réunion") as demo:
        gr.Markdown("# Assistant de réunion\nTranscription (Whisper), diarisation (qui parle quand) et compte "
                    "rendu structuré par un LLM local. Tout tourne sur la machine : aucun audio ne sort.")
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Enregistrement")
                model = gr.Dropdown(sorted(MODELS), value=WHISPER_MODEL, label="Modèle Whisper")
                spk = gr.Dropdown([AUTO] + [str(i) for i in range(1, 9)], value=AUTO, label="Nombre de locuteurs")
                lang = gr.Radio(["Français", "English"], value="Français", label="Langue du compte rendu")
                summ = gr.Checkbox(value=True, label="Rédiger le compte rendu (serveur LLM requis)")
                go = gr.Button("Analyser", variant="primary")
            with gr.Column(scale=2):
                info = gr.Markdown()
                with gr.Tab("Compte rendu"):
                    cr = gr.Markdown()
                with gr.Tab("Transcription"):
                    txt = gr.Textbox(lines=20, show_label=False)
                dl = gr.File(label="Télécharger (Markdown)")
        go.click(run, [audio, model, spk, lang, summ], [cr, txt, info, dl])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().queue(max_size=4).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
