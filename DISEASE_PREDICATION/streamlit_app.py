import sys
from pathlib import Path
from datetime import datetime
import time

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import torch
from torchvision import transforms

from src.predict import DiseasePredictorInference
from src.diabetes_predictor import DiabetesPredictor
from src.explainability import HealthcareExplainer
from src.xray_classifier import SimpleXRayCNN

MODELS_DIR = BASE_DIR.parent / "models"
XRAY_MODEL_PATH = BASE_DIR / "models" / "xray_classifier.pth"
REPORTS_DIR = BASE_DIR.parent / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="MediPredict | AI Health Dashboard",
    page_icon="🩺",
    layout="wide",
)

PAGE_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*='css'] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(160deg, #f8fafc 0%, #eef2ff 40%, #fdf2f8 100%);
}

section[data-testid='stSidebar'] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

.topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 14px;
    padding: 18px 24px;
    background: #ffffff;
    border-radius: 24px;
    box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
    margin-bottom: 1.4rem;
}

.brand {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.85rem;
    background: linear-gradient(90deg, #ff6b6b, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-sub {
    color: #475569;
    margin-top: 4px;
    font-size: 0.95rem;
}

.stTabs [data-baseweb='tab-list'] {
    gap: 10px;
    background: #ffffff;
    padding: 8px;
    border-radius: 20px;
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.07);
}

.stTabs [data-baseweb='tab'] {
    min-height: 50px;
    border-radius: 14px;
    font-weight: 700;
    color: #475569;
    padding: 0 22px;
}

.stTabs [aria-selected='true'] {
    background: linear-gradient(90deg, #ff6b6b, #06b6d4) !important;
    color: white !important;
}

.card {
    background: #ffffff;
    border-radius: 24px;
    padding: 24px;
    box-shadow: 0 18px 40px rgba(15, 23, 42, 0.08);
    border: 1px solid #e2e8f0;
    margin-bottom: 1.3rem;
}

.card h3 {
    margin-top: 0;
    margin-bottom: 14px;
    color: #0f172a;
    font-family: 'Poppins', sans-serif;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.01em;
}

.pill-blue { background: #dbecff; color: #1d4ed8; }
.pill-green { background: #dcfce7; color: #15803d; }
.pill-yellow { background: #fef9c3; color: #a16207; }
.pill-red { background: #fee2e2; color: #b91c1c; }

.disclaimer {
    background: #fffbeb;
    border-left: 4px solid #f97316;
    padding: 16px 20px;
    border-radius: 16px;
    margin: 1.2rem 0;
    color: #92400e;
}

.precaution-box {
    background: #ecfeff;
    border-left: 4px solid #06b6d4;
    padding: 16px 20px;
    border-radius: 16px;
    margin: 1rem 0;
    color: #0f766e;
}

.stButton > button {
    background: linear-gradient(90deg, #ff6b6b, #06b6d4);
    color: #ffffff;
    border-radius: 16px;
    border: none;
    padding: 0.8rem 1.4rem;
    font-weight: 700;
}

.stButton > button:hover {
    filter: brightness(1.03);
}

div[data-testid='stImage'] {
    border-radius: 20px;
    padding: 10px;
    background: #ffffff;
    box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
}

div[data-testid='stImage'] img {
    border-radius: 18px;
}
</style>
"""

st.markdown(PAGE_STYLE, unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = {"disease": [], "diabetes": [], "xray": []}
if "patient_info" not in st.session_state:
    st.session_state.patient_info = {}

NORMAL_RANGES = {
    "Glucose": (70, 140),
    "BloodPressure": (60, 120),
    "SkinThickness": (10, 40),
    "Insulin": (16, 166),
    "BMI": (18.5, 24.9),
    "DiabetesPedigreeFunction": (0.0, 1.0),
}

PLOTLY_STYLE = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#334155", family="Inter"),
)

XRAY_CLASSES = ["COVID", "NORMAL", "PNEUMONIA"]


def log_event(kind, record):
    record["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.history[kind].append(record)


def render_disclaimer(text="Educational screening only. Always consult a qualified healthcare professional."):
    st.markdown(f'<div class="disclaimer">⚕ {text}</div>', unsafe_allow_html=True)


def render_precautions():
    with st.expander("🛡 Model disclaimers"):
        st.markdown(
            """
            - This dashboard is a demonstration tool and not a medical diagnosis.
            - Predictions may be incorrect for rare or out-of-distribution inputs.
            - Do not make treatment decisions without qualified clinical review.
            - Keep patient data private and avoid identifiable uploads.
            """
        )


def require_patient_details():
    if not st.session_state.patient_info.get("name"):
        st.warning("Please enter patient details in the sidebar to continue.")
        return False
    p = st.session_state.patient_info
    st.markdown(
        f'<div class="card"><strong>👤 Active patient:</strong> {p["name"]} '
        + (f'<span class="pill pill-blue">{p["phone"]}</span>' if p.get("phone") else "")
        + (f' <span class="pill pill-green">ID: {p["patient_id"]}</span>' if p.get("patient_id") else "")
        + '</div>',
        unsafe_allow_html=True,
    )
    return True


def render_patient_sidebar():
    st.sidebar.markdown("### 👤 Patient intake")
    with st.sidebar.form("patient_intake", clear_on_submit=False):
        name = st.text_input("Full name", value=st.session_state.patient_info.get("name", ""))
        phone = st.text_input("Contact phone", value=st.session_state.patient_info.get("phone", ""))
        patient_id = st.text_input("Patient ID (optional)", value=st.session_state.patient_info.get("patient_id", ""))
        submitted = st.form_submit_button("Save patient")
    if submitted:
        if not name.strip() or not phone.strip():
            st.sidebar.error("Name and phone are required.")
        else:
            st.session_state.patient_info = {
                "name": name.strip(),
                "phone": phone.strip(),
                "patient_id": patient_id.strip(),
            }
            st.sidebar.success("Patient saved.")
            st.rerun()

    if st.sidebar.button("Reset patient"):
        st.session_state.patient_info = {}
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.metric("Symptom runs", len(st.session_state.history["disease"]))
    st.sidebar.metric("Diabetes runs", len(st.session_state.history["diabetes"]))
    st.sidebar.metric("X-ray runs", len(st.session_state.history["xray"]))


@st.cache_resource

def load_disease_predictor():
    try:
        return DiseasePredictorInference(model_dir=str(MODELS_DIR))
    except Exception as exc:
        st.error(f"Unable to load disease predictor: {exc}")
        return None


@st.cache_resource

def load_diabetes_predictor():
    try:
        return DiabetesPredictor()
    except Exception as exc:
        st.error(f"Unable to load diabetes predictor: {exc}")
        return None


@st.cache_resource

def load_explainer():
    try:
        return HealthcareExplainer(model_dir=MODELS_DIR)
    except Exception as exc:
        st.error(f"Unable to load SHAP explainer: {exc}")
        return None


@st.cache_resource

def load_xray_model():
    try:
        if not XRAY_MODEL_PATH.exists():
            raise FileNotFoundError(f"X-ray model not found: {XRAY_MODEL_PATH}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SimpleXRayCNN(num_classes=3)
        model.load_state_dict(torch.load(str(XRAY_MODEL_PATH), map_location=device))
        model.to(device)
        model.eval()
        return model, device
    except Exception as exc:
        st.error(f"Unable to load X-ray model: {exc}")
        return None, None


xray_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def run_xray_prediction(image: Image.Image):
    model, device = load_xray_model()
    if model is None:
        return None, None
    tensor = xray_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    return np.argsort(probs)[::-1], probs


def render_topbar():
    st.markdown(
        '<div class="topbar">'
        '<div><div class="brand">🩺 MediPredict</div>'
        '<div class="brand-sub">AI Health Dashboard — screening, risk, and X-ray in one place.</div></div>'
        '<div><span class="pill pill-blue">Demo</span><span class="pill pill-green">Live</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def show_home():
    st.markdown("### Welcome to MediPredict")
    st.markdown("A modern, clean dashboard for multimodal healthcare screening.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Diseases", "41", "Symptom coverage")
    c2.metric("Diabetes AUC", "90.1%", "PIMA dataset")
    c3.metric("X-ray labels", "3", "COVID / Normal / Pneumonia")
    c4.metric("Session runs", sum(len(v) for v in st.session_state.history.values()))

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### What you can do")
    st.markdown("- Predict disease from patient symptoms.")
    st.markdown("- Estimate diabetes risk with a clinical model.")
    st.markdown("- Interpret risk using SHAP explanations.")
    st.markdown("- Classify chest X-rays with a lightweight CNN.")
    st.markdown('</div>', unsafe_allow_html=True)
    render_disclaimer()
    render_precautions()


def show_disease_prediction():
    st.markdown("### 🩺 Symptom Prediction")
    if not require_patient_details():
        return

    predictor = load_disease_predictor()
    if predictor is None:
        return

    symptoms = predictor.feature_names
    search = st.text_input("Search symptoms", "")
    filtered = [s for s in symptoms if search.lower() in s.lower()] if search else symptoms
    st.caption(f"Showing {len(filtered)} of {len(symptoms)} symptoms")
    selected = st.multiselect("Select symptoms", filtered)

    if selected:
        st.markdown(f'<span class="pill pill-blue">{len(selected)} selected</span>', unsafe_allow_html=True)
        if st.button("Predict disease"):
            if len(selected) < 2:
                st.warning("Choose at least 2 symptoms.")
            else:
                with st.spinner("Predicting..."):
                    results = predictor.predict(selected, top_k=5)
                st.success("Prediction complete")
                df = pd.DataFrame(results)
                fig = px.bar(
                    df.sort_values("confidence"),
                    x="confidence",
                    y="disease",
                    orientation="h",
                    color="confidence",
                    color_continuous_scale=["#06b6d4", "#ff6b6b"],
                    labels={"confidence": "Confidence (%)", "disease": ""},
                )
                fig.update_layout(height=360, **PLOTLY_STYLE)
                st.plotly_chart(fig, use_container_width=True)
                for item in results:
                    pill_class = "pill-green" if item["confidence"] > 50 else "pill-yellow" if item["confidence"] > 30 else "pill-red"
                    st.markdown(f'<span class="pill {pill_class}">{item["disease"]}: {item["confidence"]:.1f}%</span>', unsafe_allow_html=True)

                log_event("disease", {
                    "patient": st.session_state.patient_info["name"],
                    "symptoms": ", ".join(selected),
                    "top_prediction": results[0]["disease"],
                    "confidence_%": float(results[0]["confidence"]),
                })
                render_precautions()


def show_diabetes_assessment():
    st.markdown("### 💉 Diabetes Risk Assessment")
    if not require_patient_details():
        return

    predictor = load_diabetes_predictor()
    explainer = load_explainer()
    if predictor is None or explainer is None:
        return

    st.markdown("#### Patient clinical values")
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.slider("Glucose (mg/dL)", 50, 250, 120)
        bp = st.slider("Blood Pressure (mm Hg)", 40, 150, 80)
        skin = st.slider("Skin Thickness (mm)", 5, 100, 25)
    with col2:
        insulin = st.slider("Insulin (mu U/ml)", 0, 900, 100)
        bmi = st.slider("BMI", 10.0, 70.0, 25.0, step=0.1)
        dpf = st.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.5, step=0.01)
        age = st.number_input("Age", min_value=1, max_value=120, value=35)

    if st.button("Calculate risk"):
        patient_data = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }
        with st.spinner("Scoring diabetes risk..."):
            result = predictor.predict_risk(patient_data, model_dir=str(MODELS_DIR))
            ts = int(time.time() * 1000)
            waterfall_path = REPORTS_DIR / f"shap_patient_{ts}.png"
            report_text, _ = explainer.explain_patient(patient_data, save_path=str(waterfall_path))

        st.markdown(f'<div class="card"><h3>{result["risk_level"]}</h3><p>{result["recommendation"]}</p></div>', unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result["probability"],
            title={"text": "Diabetes probability (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#ff6b6b"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 60], "color": "#fef9c3"},
                    {"range": [60, 100], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "#b91c1c", "width": 4}, "value": result["probability"]},
            },
        ))
        fig.update_layout(height=340, **PLOTLY_STYLE)
        st.plotly_chart(fig, use_container_width=True)

        if waterfall_path.exists():
            st.image(str(waterfall_path), caption="SHAP explanation", use_container_width=True)
        else:
            st.warning("SHAP explanation image not available.")

        report = (
            f"Patient: {st.session_state.patient_info['name']}\n"
            f"Risk level: {result['risk_level']}\n"
            f"Probability: {result['probability']:.2f}%\n\n"
            f"Recommendation: {result['recommendation']}\n\n"
            f"Inputs:\n" + "\n".join(f"  {k}: {v}" for k, v in patient_data.items()) +
            f"\n\nExplanation:\n{report_text}"
        )
        st.download_button("Download report", data=report, file_name=f"diabetes_report_{ts}.txt", mime="text/plain")
        log_event("diabetes", {"patient": st.session_state.patient_info['name'], "probability_%": float(result['probability'])})
        render_precautions()


def show_xray_analysis():
    st.markdown("### 🫁 Chest X-ray Classification")
    if not require_patient_details():
        return
    uploaded = st.file_uploader("Upload a chest X-ray image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        return

    image = Image.open(uploaded).convert("RGB")
    if st.button("Analyze image"):
        order, probs = run_xray_prediction(image)
        if order is None:
            return
        st.image(image, caption="Uploaded X-ray", use_container_width=True)
        labels = [XRAY_CLASSES[i] for i in order]
        values = [float(probs[i]) * 100 for i in order]

        fig = px.bar(
            x=values,
            y=labels,
            orientation="h",
            color=values,
            color_continuous_scale=["#06b6d4", "#ff6b6b"],
            labels={"x": "Confidence (%)", "y": ""},
        )
        fig.update_layout(height=320, showlegend=False, **PLOTLY_STYLE)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f'<div class="card"><h3>{labels[0]}</h3><p>{values[0]:.1f}% confidence</p></div>', unsafe_allow_html=True)
        log_event("xray", {"patient": st.session_state.patient_info['name'], "filename": uploaded.name, "prediction": labels[0], "confidence_%": values[0]})
        render_precautions()


def show_history():
    st.markdown("### 📜 Session History")
    if not any(st.session_state.history.values()):
        st.info("No screening events yet.")
        return

    def render_history_table(df):
        st.markdown(
            df.to_html(index=False, escape=True, classes="history-table", border=0),
            unsafe_allow_html=True,
        )

    tabs = st.tabs(["Symptoms", "Diabetes", "X-ray"])
    with tabs[0]:
        df = pd.DataFrame(st.session_state.history['disease'])
        render_history_table(df)
        st.download_button("Download symptom history", df.to_csv(index=False).encode(), "symptoms_history.csv", "text/csv")
    with tabs[1]:
        df = pd.DataFrame(st.session_state.history['diabetes'])
        render_history_table(df)
        st.download_button("Download diabetes history", df.to_csv(index=False).encode(), "diabetes_history.csv", "text/csv")
    with tabs[2]:
        df = pd.DataFrame(st.session_state.history['xray'])
        render_history_table(df)
        st.download_button("Download x-ray history", df.to_csv(index=False).encode(), "xray_history.csv", "text/csv")

    if st.button("Clear history"):
        st.session_state.history = {'disease': [], 'diabetes': [], 'xray': []}
        st.rerun()


def show_analytics():
    st.markdown("### 📊 Analytics")
    st.markdown("Session metrics and model summaries.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Symptom runs", len(st.session_state.history['disease']))
    c2.metric("Diabetes runs", len(st.session_state.history['diabetes']))
    c3.metric("X-ray runs", len(st.session_state.history['xray']))

    tab1, tab2, tab3 = st.tabs(["Disease", "Diabetes", "SHAP"])
    with tab1:
        models = ["Random Forest", "SVM", "KNN", "Naive Bayes", "Decision Tree", "Gradient Boosting"]
        scores = [0.9920, 0.9926, 0.9904, 0.8713, 0.8767, 0.9681]
        fig = go.Figure(go.Bar(x=models, y=scores, marker_color="#06b6d4"))
        fig.update_layout(title_text="Disease model CV accuracy", yaxis=dict(range=[0.8, 1.0]), **PLOTLY_STYLE)
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        st.markdown("**Diabetes model performance**")
        st.write("Accuracy: 82.5% • F1-score: 83.4% • ROC-AUC: 90.1%")
    with tab3:
        shap_path = REPORTS_DIR / "shap_summary.png"
        if shap_path.exists():
            st.image(str(shap_path), caption="SHAP feature importance", use_container_width=True)
        else:
            st.warning("SHAP summary plot not found. Run the explainability module first.")


def show_about():
    st.markdown("### ℹ About MediPredict")
    st.markdown(
        '<div class="card"><h3>About this demo</h3>'
        '<p>MediPredict is an educational health dashboard that combines symptom screening, diabetes risk scoring, and chest X-ray classification.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Built with")
    st.markdown("- Streamlit\n- Scikit-learn\n- PyTorch\n- SHAP\n- Plotly")
    render_disclaimer("This tool is not a medical diagnosis system. Always consult a healthcare professional.")


def main():
    render_topbar()
    render_patient_sidebar()
    tabs = st.tabs(["🏠 Dashboard", "🩺 Symptoms", "💉 Diabetes", "🫁 X-ray", "📜 History", "📊 Analytics", "ℹ About"])
    with tabs[0]:
        show_home()
    with tabs[1]:
        show_disease_prediction()
    with tabs[2]:
        show_diabetes_assessment()
    with tabs[3]:
        show_xray_analysis()
    with tabs[4]:
        show_history()
    with tabs[5]:
        show_analytics()
    with tabs[6]:
        show_about()


if __name__ == "__main__":
    main()