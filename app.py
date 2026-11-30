import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from fitur import prepare_features

st.set_page_config(page_title="Titanic Survival Classifier", page_icon="🚢", layout="centered")
st.title("Prediksi Keselamatan Penumpang Titanic")
st.caption("UTS Intelegensi Buatan — Kasus 10: Klasifikasi")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).resolve().parent / "models" / "titanic_survival.joblib")

try:
    artifact = load_model()
except FileNotFoundError:
    st.error("Model belum tersedia. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

with st.form("prediction_form"):
    passenger_class = st.selectbox("Kelas penumpang", ["1st", "2nd", "3rd", "Crew"])
    sex = st.selectbox("Jenis kelamin", ["Male", "Female"])
    age_group = st.selectbox("Kelompok usia", ["Adult", "Child"])
    submitted = st.form_submit_button("Prediksi")

if submitted:
    raw = pd.DataFrame([{"class": passenger_class, "sex": sex, "age": age_group}])
    X = prepare_features(raw)
    model = artifact["pipeline"]
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    classes = model.classes_
    st.subheader("Hasil prediksi")
    st.success(f"Prediksi: {'Selamat' if prediction == 'Yes' else 'Tidak selamat'} ({prediction})")
    st.write("Probabilitas setiap kelas:")
    for label, probability in zip(classes, probabilities):
        st.write(f"**{label}**: {probability:.1%}")
    st.caption("Prediksi model bersifat pembelajaran dan tidak merepresentasikan kepastian historis.")

st.divider()
st.subheader("Metrik evaluasi model")
metrics = artifact.get("metrics", {})
if metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics.get('test_accuracy', 0):.3f}")
    m2.metric("Macro Precision", f"{metrics.get('test_precision_macro', 0):.3f}")
    m3.metric("Macro Recall", f"{metrics.get('test_recall_macro', 0):.3f}")
    m4.metric("Macro F1", f"{metrics.get('test_f1_macro', 0):.3f}")
    st.write("Model terpilih berdasarkan cross-validation:", metrics.get("selected_model", "-"))
    st.write("Perbandingan Macro F1 CV:", metrics.get("cv_results", {}))
else:
    st.info("Metrik akan muncul setelah training selesai.")
