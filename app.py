"""Dashboard de análisis y predicción de dictámenes agrícolas."""
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from groq import Groq

BASE = Path(__file__).resolve().parent
CSV_PATH = BASE / "solicitudes_agricolas.csv"
MODEL_PATH = BASE / "modelo_agricola.pkl"
FEATURES = ["municipio", "localidad", "variedad", "superficie_ha"]
TARGET = "dictamen"

st.set_page_config(page_title="Agricultura predictiva | Nayarit", page_icon="🌾", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    needed = FEATURES + [TARGET]
    df = df[needed].copy()
    df["superficie_ha"] = pd.to_numeric(df["superficie_ha"], errors="coerce")
    return df.dropna(subset=needed)


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["metrics"], bundle["metrics"]["decision_threshold"]


st.title("🌾 Análisis predictivo de solicitudes agrícolas")
st.caption("Categoría asignada: Agricultura · Tema: apoyos agrícolas para arroz en Nayarit")
st.info(
    "Fuente: SADER, listado de productores con dictamen para semilla certificada de arroz, Nayarit. "
    "La ficha consultada indica categoría Agricultura; CSV descargado el 9 de diciembre de 2026. "
    "[Ver ficha oficial del conjunto](https://www.datos.gob.mx/dataset/adquisicion_material_genetico_insumos_semilla_certificada-arroz_paquete_tecnologico)."
)
st.warning(
    "Este prototipo analiza registros históricos; no determina elegibilidad ni recomienda negar apoyos. "
    "La muestra está muy desbalanceada (305 positivos y 15 negativos), así que las probabilidades "
    "no deben interpretarse como la posibilidad real de aprobación de una persona."
)

try:
    data = load_data()
    model, metrics, decision_threshold = load_model()
except Exception as exc:
    st.error(f"No se pudieron cargar los datos o el modelo: {type(exc).__name__}: {exc}")
    st.info("En la carpeta del proyecto, ejecuta `python entrenar.py` y vuelve a iniciar Streamlit.")
    st.stop()

counts = data[TARGET].value_counts()
positive = int(counts.get("Positivo", 0))
negative = int(counts.get("Negativo", 0))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Solicitudes analizadas", f"{len(data):,}")
c2.metric("Dictámenes positivos", f"{positive:,}")
c3.metric("Dictámenes negativos", f"{negative:,}")
c4.metric("Accuracy en prueba", f"{metrics['accuracy']:.1%}")

with st.expander("Cómo se evaluó el modelo", expanded=False):
    st.write(
        f"Se reservaron {metrics['test_size']} registros para evaluación y se comparó el resultado "
        f"con una referencia que siempre predice la clase más común ({metrics['baseline_accuracy']:.1%} accuracy)."
    )
    m1, m2 = st.columns(2)
    m1.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.1%}")
    m2.metric("Referencia mayoritaria", f"{metrics['baseline_accuracy']:.1%}")
    if metrics["baseline_accuracy"] > metrics["accuracy"]:
        st.warning(
            "La referencia mayoritaria supera al modelo en accuracy. El modelo detecta algunos casos negativos, "
            "pero todavía no demuestra una mejora global frente a predecir siempre Positivo."
        )
    st.caption("La clase negativa tiene pocos ejemplos; sus métricas son muy inestables y requieren más datos.")
    st.json(metrics["report"])

left, right = st.columns(2)
with left:
    st.subheader("Distribución de dictámenes")
    st.bar_chart(counts.rename_axis("Dictamen").to_frame("Solicitudes"))
with right:
    st.subheader("Solicitudes por municipio")
    municipality_counts = data.groupby(["municipio", TARGET]).size().unstack(fill_value=0)
    st.bar_chart(municipality_counts)

st.divider()
st.subheader("🔎 Explorar una combinación de características")
st.write("La predicción usa cuatro variables disponibles en el archivo: municipio, localidad, variedad y superficie.")
col1, col2, col3, col4 = st.columns(4)
municipalities = sorted(data["municipio"].astype(str).unique())
varieties = sorted(data["variedad"].astype(str).unique())
with col2:
    municipality = st.selectbox("Municipio", municipalities)
with col3:
    locality_options = sorted(data.loc[data["municipio"] == municipality, "localidad"].astype(str).unique())
    locality = st.selectbox("Localidad", locality_options)
with col1:
    variety = st.selectbox("Variedad de arroz", varieties)
with col4:
    min_area = float(data["superficie_ha"].min())
    max_area = float(data["superficie_ha"].max())
    area = st.slider("Superficie (ha)", min_area, max_area, min(max_area, max(min_area, 5.0)), 0.25)

row = pd.DataFrame([{
    "municipio": municipality,
    "localidad": locality,
    "variedad": variety,
    "superficie_ha": area,
}])[FEATURES]
probabilities = model.predict_proba(row)[0]
classes = list(model.classes_)
positive_label = "Positivo"
positive_probability = float(probabilities[classes.index(positive_label)])
prediction = positive_label if positive_probability >= decision_threshold else "Negativo"
probability = float(probabilities[classes.index(prediction)])
result_col, chart_col = st.columns([1, 2])
with result_col:
    st.metric("Clase estimada por el modelo", prediction)
    st.metric("Probabilidad estimada de esa clase", f"{probability:.1%}")
    st.caption(
        f"Umbral de clasificación para Positivo: {decision_threshold:.2f}. "
        "Estimación exploratoria basada únicamente en patrones de esta muestra histórica."
    )
with chart_col:
    probability_df = pd.DataFrame(
        {"Probabilidad (%)": [float(p * 100) for p in probabilities]},
        index=classes,
    )
    st.bar_chart(probability_df)

st.divider()
st.subheader("🤖 Recomendación estratégica con Groq")
st.write("Solicita una sugerencia general de seguimiento y transparencia para el programa, sin datos personales.")
if st.button("Generar recomendación"):
    api_key = os.getenv("GROQ_API_KEY", "")
    try:
        api_key = st.secrets.get("GROQ_API_KEY", api_key)
    except Exception:
        pass
    if not api_key:
        st.info("Configura GROQ_API_KEY en `.streamlit/secrets.toml` o como secreto de la aplicación desplegada.")
    else:
        try:
            client = Groq(api_key=api_key)
            available = [
                item.id for item in client.models.list().data
                if not any(term in item.id.lower() for term in ("whisper", "guard", "tts", "playai", "embed"))
            ]
            if not available:
                raise RuntimeError("La cuenta no devolvió modelos de chat disponibles.")
            selected_model = next((m for m in available if "llama" in m.lower()), available[0])
            prompt = (
                f"En español, redacta 3 recomendaciones breves y accionables para mejorar el seguimiento "
                f"del programa agrícola de arroz en Nayarit. La base contiene {len(data)} registros, "
                f"con {positive} dictámenes positivos y {negative} negativos. La combinación explorada "
                f"recibió una predicción de {prediction} con probabilidad {probability:.1%}. "
                "Aclara que es un análisis exploratorio pequeño y desbalanceado; no infieras causalidad, "
                "no des consejos individuales y prioriza transparencia, revisión humana y evaluación de equidad."
            )
            with st.spinner("Consultando Groq..."):
                response = client.chat.completions.create(
                    model=selected_model,
                    messages=[
                        {"role": "system", "content": "Eres especialista en evaluación responsable de programas agrícolas."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                )
            st.markdown(response.choices[0].message.content)
            st.caption(f"Modelo activo detectado: `{selected_model}`")
        except Exception as exc:
            st.error(f"No fue posible generar la recomendación ({type(exc).__name__}). Revisa la clave y el acceso a Groq.")

st.divider()
st.caption(
    "Datos oficiales de SADER, Nayarit · Descarga: 9 de diciembre de 2026 · Archivo depurado para el análisis."
)
