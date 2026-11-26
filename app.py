"""
Disaster Help-Request Detector - Gradio app (for Hugging Face Spaces)

What this file does:
  1. Loads the saved models (DistilBERT from the Hugging Face Hub or a local folder,
     and the TF-IDF + Logistic Regression .pkl file).
  2. Lets the user type a post and shows the predicted class + confidence.

Files needed in the Space:  app.py, requirements.txt, tfidf_logreg.pkl
The transformer is loaded from TRANSFORMER_SOURCE (your Hub model id, or a local folder name).
"""
import os
import re
import html

import joblib
import numpy as np
import gradio as gr

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_OK = True
except Exception as e:  # the app still works with the sklearn model only
    print("Transformers/torch not available:", e)
    TRANSFORMERS_OK = False

# ----------------------------- SETTINGS -----------------------------
# 1) Your DistilBERT model: Hub id like "your-username/disaster-help-distilbert",
#    or a folder name inside the Space like "distilbert_helprequest".
TRANSFORMER_SOURCE = os.environ.get("TRANSFORMER_SOURCE", "YOUR-USERNAME/disaster-help-distilbert")
# 2) The saved sklearn pipeline (TF-IDF + Logistic Regression) from the notebook.
ML_MODEL_PATH = os.environ.get("ML_MODEL_PATH", "tfidf_logreg.pkl")
MAX_LEN = 64
# ---------------------------------------------------------------------

# Same order as in the notebook (class id 0..5)
CLASSES = [
    "Help Request / Urgent Need",
    "Rescue & Donation Effort",
    "Missing / Displaced People",
    "Damage & Casualty Report",
    "Caution & Advice",
    "Not Actionable",
]

ACTIONS = {
    CLASSES[0]: "PRIORITY: possible help request. Send to the rescue / relief team first.",
    CLASSES[1]: "Offer of rescue, volunteering or donations. Pass to the coordination team.",
    CLASSES[2]: "Missing or displaced people. Pass to the search / evacuation team.",
    CLASSES[3]: "Damage or casualty report. Pass to the assessment team.",
    CLASSES[4]: "Warning or advice. Can be shared or broadcast to the public.",
    CLASSES[5]: "Not actionable (sympathy, general news or unrelated). Low priority.",
}

# (icon, main colour, light background) for every class
STYLE = {
    CLASSES[0]: ("🚨", "#dc2626", "#fee2e2"),
    CLASSES[1]: ("🤝", "#16a34a", "#dcfce7"),
    CLASSES[2]: ("🔎", "#7c3aed", "#ede9fe"),
    CLASSES[3]: ("🏚️", "#ea580c", "#ffedd5"),
    CLASSES[4]: ("⚠️", "#ca8a04", "#fef9c3"),
    CLASSES[5]: ("💬", "#4b5563", "#f3f4f6"),
}

EXAMPLES = [
    "Our house is flooded, we have no food or clean water for two days. Please send help!",
    "Army and volunteers are rescuing families from Nowshera by boat, donation camps open at the school",
    "My brother is missing since the flood, last seen near Charsadda. Please share",
    "The bridge near Sukkur has collapsed and the main road is under water",
    "Please stay away from the river banks, more water is expected tonight",
    "Praying for everyone affected by the floods",
]


# ---- text cleaning: MUST be identical to the notebook ----
def clean_text(t):
    t = str(t).lower()
    t = re.sub(r"^rt\s+@\w+:?\s*", " ", t)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"\brt\b", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def light_clean(t):
    t = str(t)
    t = re.sub(r"^rt\s+@\w+:?\s*", "", t, flags=re.I)
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", "@user", t)
    t = t.replace("#", "")
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ----------------------------- load models -----------------------------
ml_model = None
if os.path.exists(ML_MODEL_PATH):
    try:
        ml_model = joblib.load(ML_MODEL_PATH)
        print("Loaded sklearn model:", ML_MODEL_PATH)
    except Exception as e:
        print("Could not load the sklearn model:", e)
else:
    print("sklearn model file not found:", ML_MODEL_PATH)

tok = bert = None
bert_labels = CLASSES
if TRANSFORMERS_OK:
    try:
        tok = AutoTokenizer.from_pretrained(TRANSFORMER_SOURCE)
        bert = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_SOURCE).eval()
        bert_labels = [bert.config.id2label[i] for i in range(bert.config.num_labels)]
        print("Loaded transformer:", TRANSFORMER_SOURCE)
    except Exception as e:
        print("Could not load the transformer:", e)
        tok = bert = None

CHOICES = []
if bert is not None:
    CHOICES.append("DistilBERT (transformer)")
if ml_model is not None:
    CHOICES.append("Logistic Regression (TF-IDF)")
if not CHOICES:
    raise RuntimeError("No model could be loaded. Check TRANSFORMER_SOURCE and that tfidf_logreg.pkl is uploaded.")


# ----------------------------- prediction -----------------------------
def predict_probs(text, choice):
    """Return (list of class names, numpy array of probabilities)."""
    if choice.startswith("DistilBERT") and bert is not None:
        enc = tok(light_clean(text), truncation=True, max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            logits = bert(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].numpy()
        return bert_labels, probs
    probs = ml_model.predict_proba([clean_text(text)])[0]
    return [CLASSES[int(i)] for i in ml_model.classes_], probs


HEADER_HTML = """
<div style="background:linear-gradient(135deg,#b91c1c 0%,#ea580c 55%,#f59e0b 100%);
            border-radius:18px;padding:28px 30px;color:#ffffff;margin-bottom:6px;">
  <div style="font-size:34px;font-weight:800;letter-spacing:-0.5px;">🚨 Disaster Help-Request Detector</div>
  <div style="font-size:16px;margin-top:8px;opacity:0.95;max-width:760px;line-height:1.5;">
    Paste a social media post from a flood or disaster. The AI sorts it into one of 6 classes
    so rescue teams can find urgent help requests first.
  </div>
  <div style="margin-top:16px;">
    <span style="background:rgba(255,255,255,0.22);padding:5px 12px;border-radius:999px;font-size:13px;margin-right:8px;">DistilBERT</span>
    <span style="background:rgba(255,255,255,0.22);padding:5px 12px;border-radius:999px;font-size:13px;margin-right:8px;">TF-IDF + ML</span>
    <span style="background:rgba(255,255,255,0.22);padding:5px 12px;border-radius:999px;font-size:13px;">HumAID dataset</span>
  </div>
</div>
"""

EMPTY_HTML = """
<div style="border:2px dashed #cbd5e1;border-radius:16px;padding:44px 20px;text-align:center;
            background:#f8fafc;color:#475569;">
  <div style="font-size:42px;">📡</div>
  <div style="font-size:17px;font-weight:600;margin-top:8px;">Waiting for a post</div>
  <div style="font-size:14px;margin-top:4px;">Type a post on the left (or pick an example) and press <b>Classify</b>.</div>
</div>
"""

FOOTER_HTML = """
<div style="text-align:center;font-size:12.5px;color:#64748b;margin-top:10px;line-height:1.6;">
  English posts only (Urdu / Roman Urdu is not supported). Trained on HumAID (Alam et al., ICWSM 2021, non-commercial research use).<br>
  AIC354 Semester Project, COMSATS University Islamabad, Lahore Campus. This is a student project, not an official emergency system.
</div>
"""


def render_result(text, top, conf, scores):
    icon, color, bg = STYLE.get(top, ("•", "#334155", "#f1f5f9"))
    low = ""
    if conf < 0.5:
        low = ('<div style="margin-top:10px;font-size:13px;background:#fff7ed;color:#9a3412;'
               'padding:8px 12px;border-radius:10px;">Low confidence: please check this post manually.</div>')

    bars = ""
    for name, p in sorted(scores.items(), key=lambda kv: -kv[1]):
        _, c, _ = STYLE.get(name, ("", "#64748b", ""))
        pct = p * 100
        bars += (
            '<div style="margin:9px 0;">'
            f'<div style="display:flex;justify-content:space-between;font-size:13.5px;color:#1e293b;">'
            f'<span>{html.escape(name)}</span><span style="font-weight:600;">{pct:.1f}%</span></div>'
            '<div style="background:#e2e8f0;border-radius:999px;height:10px;overflow:hidden;margin-top:4px;">'
            f'<div style="width:{max(pct, 1.5):.1f}%;background:{c};height:10px;border-radius:999px;"></div></div>'
            '</div>'
        )

    shown = html.escape(text if len(text) <= 220 else text[:220] + "...")
    return f"""
<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:20px;color:#1e293b;
            box-shadow:0 4px 14px rgba(15,23,42,0.08);">
  <div style="background:{bg};border-left:8px solid {color};border-radius:12px;padding:16px 18px;">
    <div style="font-size:13px;color:#475569;text-transform:uppercase;letter-spacing:1px;">Predicted class</div>
    <div style="font-size:26px;font-weight:800;color:{color};margin-top:2px;">{icon} {html.escape(top)}</div>
    <div style="font-size:15px;color:#1e293b;margin-top:6px;"><b>Confidence: {conf:.0%}</b></div>
    <div style="font-size:14.5px;color:#1e293b;margin-top:8px;line-height:1.45;">{html.escape(ACTIONS.get(top, ""))}</div>
    {low}
  </div>
  <div style="margin-top:16px;font-size:13px;color:#475569;font-weight:600;text-transform:uppercase;letter-spacing:1px;">All class probabilities</div>
  {bars}
  <div style="margin-top:14px;padding-top:12px;border-top:1px solid #e2e8f0;font-size:12.5px;color:#64748b;">
    <b>Post analysed:</b> {shown}
  </div>
</div>
"""


def predict(text, choice):
    text = (text or "").strip()
    if not text:
        return EMPTY_HTML
    if len(clean_text(text)) == 0:
        return ('<div style="background:#fff7ed;color:#9a3412;padding:18px;border-radius:14px;">'
                'The post has no readable words. Please type a sentence in English.</div>')

    names, probs = predict_probs(text, choice)
    scores = {n: float(p) for n, p in zip(names, probs)}
    top = names[int(np.argmax(probs))]
    conf = float(np.max(probs))
    return render_result(text, top, conf, scores)


# ----------------------------- web page -----------------------------
with gr.Blocks(title="Disaster Help-Request Detector") as demo:
    gr.HTML(HEADER_HTML)
    with gr.Row():
        with gr.Column(scale=5):
            box = gr.Textbox(label="Social media post (English)", lines=5,
                             placeholder="Example: We have no food or clean water, please send a boat!")
            choice = gr.Radio(choices=CHOICES, value=CHOICES[0], label="Model")
            btn = gr.Button("🔍 Classify post", variant="primary", size="lg")
            gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[box], label="Try an example (click one)")
        with gr.Column(scale=6):
            out = gr.HTML(EMPTY_HTML)
    gr.HTML(FOOTER_HTML)

    btn.click(predict, inputs=[box, choice], outputs=[out])
    box.submit(predict, inputs=[box, choice], outputs=[out])

if __name__ == "__main__":
    demo.launch()
