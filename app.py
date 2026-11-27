"""
Disaster Help-Request Detector - Streamlit app (for Streamlit Community Cloud)

Files needed in the GitHub repo (all in the main folder):
  app.py, requirements.txt, tfidf_logreg.pkl   (best_ml_model.pkl is optional)
"""
import html
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

BASE = Path(__file__).parent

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

# (icon, main colour, light background)
STYLE = {
    CLASSES[0]: ("🚨", "#dc2626", "#fee2e2"),
    CLASSES[1]: ("🤝", "#16a34a", "#dcfce7"),
    CLASSES[2]: ("🔎", "#7c3aed", "#ede9fe"),
    CLASSES[3]: ("🏚️", "#ea580c", "#ffedd5"),
    CLASSES[4]: ("⚠️", "#ca8a04", "#fef9c3"),
    CLASSES[5]: ("💬", "#4b5563", "#f3f4f6"),
}

EXAMPLES = [
    ("🚨 Help request", "Our house is flooded, we have no food or clean water for two days. Please send help!"),
    ("🤝 Rescue / donation", "Army and volunteers are rescuing families from Nowshera by boat, donation camps open at the school"),
    ("🔎 Missing person", "My brother is missing since the flood, last seen near Charsadda. Please share"),
    ("🏚️ Damage report", "The bridge near Sukkur has collapsed and the main road is under water"),
    ("⚠️ Warning", "Please stay away from the river banks, more water is expected tonight"),
    ("💬 Sympathy", "Praying for everyone affected by the floods"),
]

MODEL_FILES = {
    "Logistic Regression (TF-IDF)": "tfidf_logreg.pkl",
    "Best ML model (TF-IDF)": "best_ml_model.pkl",
}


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


@st.cache_resource(show_spinner="Loading the model...")
def load_models():
    models = {}
    for name, fn in MODEL_FILES.items():
        path = BASE / fn
        if path.exists():
            try:
                models[name] = joblib.load(path)
            except Exception as e:
                st.warning(f"Could not load {fn}: {e}")
    return models


def get_probs(pipe, text):
    x = [clean_text(text)]
    if hasattr(pipe, "predict_proba"):
        p = pipe.predict_proba(x)[0]
    else:  # e.g. LinearSVC has no probabilities: turn its scores into a softmax
        d = pipe.decision_function(x)[0]
        e = np.exp(d - np.max(d))
        p = e / e.sum()
    names = [CLASSES[int(i)] for i in pipe.classes_]
    return names, p


def one_line(s):
    # remove line breaks and indentation so Markdown does not treat the HTML as code
    return re.sub(r"\n\s*", "", s)


HEADER_HTML = one_line("""
<div style="background:linear-gradient(135deg,#b91c1c 0%,#ea580c 55%,#f59e0b 100%);
            border-radius:18px;padding:26px 28px;color:#ffffff;margin-bottom:14px;">
  <div style="font-size:32px;font-weight:800;">🚨 Disaster Help-Request Detector</div>
  <div style="font-size:16px;margin-top:8px;max-width:760px;line-height:1.5;">
    Paste a social media post from a flood or disaster. The AI sorts it into one of 6 classes
    so rescue teams can find urgent help requests first.
  </div>
  <div style="margin-top:14px;">
    <span style="background:rgba(255,255,255,0.22);padding:5px 12px;border-radius:999px;font-size:13px;margin-right:8px;">TF-IDF + Machine Learning</span>
    <span style="background:rgba(255,255,255,0.22);padding:5px 12px;border-radius:999px;font-size:13px;">HumAID dataset</span>
  </div>
</div>
""")

EMPTY_HTML = one_line("""
<div style="border:2px dashed #94a3b8;border-radius:16px;padding:40px 20px;text-align:center;
            background:#f8fafc;color:#475569;">
  <div style="font-size:40px;">📡</div>
  <div style="font-size:17px;font-weight:600;margin-top:8px;">Waiting for a post</div>
  <div style="font-size:14px;margin-top:4px;">Type a post (or click an example) and press <b>Classify</b>.</div>
</div>
""")


def render_result(text, top, conf, scores):
    icon, color, bg = STYLE.get(top, ("•", "#334155", "#f1f5f9"))
    low = ""
    if conf < 0.5:
        low = ('<div style="margin-top:10px;font-size:13px;background:#fff7ed;color:#9a3412;'
               'padding:8px 12px;border-radius:10px;">Low confidence: please check this post manually.</div>')
    bars = ""
    for name, p in sorted(scores.items(), key=lambda kv: -kv[1]):
        c = STYLE.get(name, ("", "#64748b", ""))[1]
        pct = p * 100
        bars += (
            '<div style="margin:9px 0;">'
            '<div style="display:flex;justify-content:space-between;font-size:13.5px;color:#1e293b;">'
            f'<span>{html.escape(name)}</span><span style="font-weight:600;">{pct:.1f}%</span></div>'
            '<div style="background:#e2e8f0;border-radius:999px;height:10px;overflow:hidden;margin-top:4px;">'
            f'<div style="width:{max(pct, 1.5):.1f}%;background:{c};height:10px;border-radius:999px;"></div></div>'
            '</div>'
        )
    shown = html.escape(text if len(text) <= 220 else text[:220] + "...")
    return one_line(f"""
<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;padding:20px;color:#1e293b;">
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
""")


# ----------------------------- page -----------------------------
st.set_page_config(page_title="Disaster Help-Request Detector", page_icon="🚨", layout="wide")
st.markdown(HEADER_HTML, unsafe_allow_html=True)

models = load_models()
if not models:
    st.error("No model file found. Upload `tfidf_logreg.pkl` (from the notebook's `models` folder) "
             "to the main folder of your GitHub repo, next to app.py.")
    st.stop()

if "post" not in st.session_state:
    st.session_state.post = ""
if "run" not in st.session_state:
    st.session_state.run = False


def use_example(example_text):
    st.session_state.post = example_text
    st.session_state.run = True


def start_classify():
    st.session_state.run = True


left, right = st.columns([5, 6], gap="large")

with left:
    st.text_area("Social media post (English)", key="post", height=150,
                 placeholder="Example: We have no food or clean water, please send a boat!")
    if len(models) > 1:
        choice = st.radio("Model", list(models.keys()), horizontal=True)
    else:
        choice = list(models.keys())[0]
    st.button("🔍 Classify post", type="primary", use_container_width=True, on_click=start_classify)

    st.markdown("**Try an example (click one):**")
    for i, (label, example) in enumerate(EXAMPLES):
        st.button(label, key=f"ex{i}", on_click=use_example, args=(example,), use_container_width=True)

with right:
    text = st.session_state.post.strip()
    if st.session_state.run and text:
        if not clean_text(text):
            st.warning("The post has no readable words. Please type a sentence in English.")
        else:
            names, probs = get_probs(models[choice], text)
            scores = {n: float(p) for n, p in zip(names, probs)}
            top = names[int(np.argmax(probs))]
            st.markdown(render_result(text, top, float(np.max(probs)), scores), unsafe_allow_html=True)
    else:
        st.markdown(EMPTY_HTML, unsafe_allow_html=True)

st.caption("English posts only (Urdu / Roman Urdu is not supported). Trained on HumAID (Alam et al., ICWSM 2021, "
           "non-commercial research use). AIC354 Semester Project, COMSATS University Islamabad, Lahore Campus. "
           "This is a student project, not an official emergency system.")
