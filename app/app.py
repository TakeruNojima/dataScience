import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Risiko Banjir",
    page_icon="🌊",
    layout="centered"
)

# Load model pipeline (Preprocessor + Logistic Regression)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model_logreg.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("🌊 Sistem Prediksi Risiko Banjir")
st.markdown(
    "Aplikasi berbasis **Machine Learning (Logistic Regression)** untuk memprediksi "
    "potensi terjadinya banjir berdasarkan parameter meteorologi, hidrologi, dan geografis."
)

st.divider()

with st.form("form_prediksi_banjir"):
    st.subheader("Masukkan Parameter Wilayah")

    col1, col2 = st.columns(2)

    with col1:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=20.59, step=0.1, format="%.4f")
        rainfall = st.number_input("Curah Hujan / Rainfall (mm)", min_value=0.0, max_value=1000.0, value=150.0, step=10.0)
        humidity = st.number_input("Kelembapan / Humidity (%)", min_value=0.0, max_value=100.0, value=75.0, step=5.0)
        water_level = st.number_input("Tinggi Muka Air / Water Level (m)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        pop_density = st.number_input("Kepadatan Penduduk / Population Density", min_value=0, value=500, step=50)
        land_cover = st.selectbox(
            "Tutupan Lahan / Land Cover",
            options=["Urban", "Forest", "Agricultural", "Water Body", "Desert"]
        )

    with col2:
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=78.96, step=0.1, format="%.4f")
        temperature = st.number_input("Suhu / Temperature (°C)", min_value=-10.0, max_value=60.0, value=28.0, step=1.0)
        river_discharge = st.number_input("Debit Sungai / River Discharge (m³/s)", min_value=0.0, value=2500.0, step=100.0)
        elevation = st.number_input("Ketinggian / Elevation (m)", min_value=-100.0, max_value=9000.0, value=100.0, step=10.0)
        soil_type = st.selectbox(
            "Jenis Tanah / Soil Type",
            options=["Clay", "Silt", "Sandy", "Loam", "Peat"]
        )
        infrastructure = st.selectbox(
            "Ketersediaan Infrastruktur Pengendali Banjir",
            options=[1, 0],
            format_func=lambda x: "Ada (1)" if x == 1 else "Tidak Ada (0)"
        )

    historical_floods = st.selectbox(
        "Riwayat Banjir Sebelumnya (Historical Floods)",
        options=[1, 0],
        format_func=lambda x: "Pernah Banjir (1)" if x == 1 else "Belum Pernah (0)"
    )

    submitted = st.form_submit_button("🔍 Prediksi Risiko Banjir", use_container_width=True)

if submitted:
    # Susun DataFrame dengan nama kolom persis seperti X_train
    input_data = pd.DataFrame([{
        "Latitude": latitude,
        "Longitude": longitude,
        "Rainfall (mm)": rainfall,
        "Temperature (°C)": temperature,
        "Humidity (%)": humidity,
        "River Discharge (m³/s)": river_discharge,
        "Water Level (m)": water_level,
        "Elevation (m)": elevation,
        "Land Cover": land_cover,
        "Soil Type": soil_type,
        "Population Density": pop_density,
        "Infrastructure": infrastructure,
        "Historical Floods": historical_floods,
    }])

    prediksi = model.predict(input_data)[0]
    probabilitas = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Hasil Prediksi")

    if prediksi == 1:
        st.error(f"⚠️ **BERISIKO BANJIR** (Probabilitas: {probabilitas * 100:.2f}%)")
    else:
        st.success(f"✅ **AMAN / RISIKO RENDAH** (Probabilitas Banjir: {probabilitas * 100:.2f}%)")

    st.progress(float(probabilitas))