# gradio demo - runs on hugging face spaces
# uses the fine-tuned muril model if MODEL_ID is set (or models/muril-base-cased exists), else the tf-idf baseline
import os
from pathlib import Path

import gradio as gr
import joblib

ROOT = Path(__file__).parent
baseline = joblib.load(ROOT / "models" / "baseline.joblib")

muril = None
model_id = os.getenv("MODEL_ID") or (str(ROOT / "models" / "muril-base-cased") if (ROOT / "models" / "muril-base-cased").exists() else None)
if model_id:
    from transformers import pipeline
    muril = pipeline("text-classification", model=model_id, top_k=None)

EXAMPLES = [
    "Bhai kya video banaya hai, maza aa gaya 🔥",
    "Itna bakwas content, time waste ho gaya",
    "Ma'am isme pyaaz daal sakte hai kya?",
    "Recipe achhi thi but salt bahut zyada ho gaya",
]


def classify(text):
    text = text.strip()
    if not text:
        return {}, {}
    probs = baseline.predict_proba([text])[0]
    b = dict(zip(baseline.classes_, map(float, probs)))
    m = {r["label"]: float(r["score"]) for r in muril(text)[0]} if muril else {}
    return b, m


with gr.Blocks(title="Hinglish Comment Classifier") as demo:
    gr.Markdown("## Hinglish Comment Classifier\nPaste a YouTube comment in Hinglish (Roman script).")
    inp = gr.Textbox(label="Comment", lines=2)
    btn = gr.Button("Classify")
    with gr.Row():
        out_b = gr.Label(label="TF-IDF baseline")
        out_m = gr.Label(label="MuRIL (fine-tuned)", visible=muril is not None)
    gr.Examples(EXAMPLES, inp)
    btn.click(classify, inp, [out_b, out_m])
    inp.submit(classify, inp, [out_b, out_m])

if __name__ == "__main__":
    demo.launch()
