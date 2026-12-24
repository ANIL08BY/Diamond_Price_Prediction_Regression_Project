import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Elmas Fiyatı Tahmini", page_icon="💎", layout="centered")

# Hugging Face Model Repo ID'si
HF_REPO_ID = "Anl08By/Diamond_Price_Prediction"

MODEL_FILES = {
    "XGBRegressor": "XGBRegressor.joblib",
    "Random Forest Regressor": "Random_Forest.joblib",
    "Gradient Boosting": "Gradient_Boosting.joblib",
    "Decision Tree": "Decision_Tree.joblib",
    "Extra Tree": "Extra_Tree.joblib",
    "KNeighbors Regressor": "KNeighbors.joblib",
    "Linear Regression": "Linear_Regression.joblib",
    "Ridge": "Ridge.joblib",
    "ElasticNet": "ElasticNet.joblib",
    "Lasso": "Lasso.joblib",
    "Deep Learning (ANN)": "ANN_Model.keras"
}

@st.cache_resource
def load_preprocessors():
    scaler_path = hf_hub_download(repo_id=HF_REPO_ID, filename="scaler.joblib")
    cols_path = hf_hub_download(repo_id=HF_REPO_ID, filename="feature_columns.joblib")
    return joblib.load(scaler_path), joblib.load(cols_path)

@st.cache_resource
def load_selected_model(model_name):
    filename = MODEL_FILES[model_name]
    model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    if filename.endswith(".keras"):
        return tf.keras.models.load_model(model_path)
    return joblib.load(model_path)

st.title("💎 Elmas Fiyatı Tahmin Uygulaması")
st.write("Elmasın fiziksel ölçülerini ve 4C kalite özelliklerini girerek istediğiniz modelle tahmini piyasa değerini (USD) hesaplayın.")

selected_model_name = st.selectbox("Tahmin Modelini Seçin", list(MODEL_FILES.keys()))

col1, col2 = st.columns(2)
with col1:
    carat = st.number_input("Karat Ağırlığı (carat)", min_value=0.20, max_value=5.50, value=0.70, step=0.01)
    cut_label = st.selectbox("Kesim Kalitesi (cut)", ["Fair", "Good", "Very Good", "Premium", "Ideal"], index=4)
    color_label = st.selectbox("Renk Sınıfı (color: J en düşük -> D en yüksek)", ["J", "I", "H", "G", "F", "E", "D"], index=3)
    clarity_label = st.selectbox("Berraklık (clarity: I1 en düşük -> IF kusursuz)", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"], index=3)

with col2:
    depth = st.number_input("Derinlik Yüzdesi (depth %)", min_value=43.0, max_value=79.0, value=61.8, step=0.1)
    table = st.number_input("Tabla Genişliği (table %)", min_value=43.0, max_value=95.0, value=57.0, step=0.1)
    x_len = st.number_input("Uzunluk - x (mm)", min_value=3.00, max_value=12.00, value=5.70, step=0.01)
    y_wid = st.number_input("Genişlik - y (mm)", min_value=3.00, max_value=12.00, value=5.72, step=0.01)
    z_dep = st.number_input("Yükseklik - z (mm)", min_value=1.50, max_value=8.00, value=3.53, step=0.01)

if st.button("Fiyatı Tahmin Et", type="primary"):
    scaler, feature_columns = load_preprocessors()
    model = load_selected_model(selected_model_name)

    # Notebook'taki Feature Engineering adımlarının birebir uygulanması
    cut_map = {'Fair': 1, 'Good': 2, 'Very Good': 3, 'Premium': 4, 'Ideal': 5}
    color_map = {'J': 1, 'I': 2, 'H': 3, 'G': 4, 'F': 5, 'E': 6, 'D': 7}
    clarity_map = {'I1': 1, 'SI2': 2, 'SI1': 3, 'VS2': 4, 'VS1': 5, 'VVS2': 6, 'VVS1': 7, 'IF': 8}

    cut_val = cut_map[cut_label]
    color_val = color_map[color_label]
    clarity_val = clarity_map[clarity_label]

    volume = x_len * y_wid * z_dep
    xy_ratio = x_len / y_wid
    depth_table_ratio = depth / table
    density_ratio = carat / volume
    quality_score = cut_val * color_val * clarity_val

    input_dict = {
        'carat': carat,
        'cut': cut_val,
        'color': color_val,
        'clarity': clarity_val,
        'depth': depth,
        'table': table,
        'xy_ratio': xy_ratio,
        'depth_table_ratio': depth_table_ratio,
        'density_ratio': density_ratio,
        'quality_score': quality_score,
        'carat_group_Half_to_One': 0.5 < carat <= 1.0,
        'carat_group_One_to_OneHalf': 1.0 < carat <= 1.5,
        'carat_group_OneHalf_to_Two': 1.5 < carat <= 2.0,
        'carat_group_Large': carat > 2.0
    }

    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=feature_columns, fill_value=False)

    scaled_input = scaler.transform(input_df)

    if selected_model_name == "Deep Learning (ANN)":
        pred_log = float(model.predict(scaled_input, verbose=0).flatten()[0])
    else:
        pred_log = float(model.predict(scaled_input)[0])

    # Eğitimde np.log uygulandığı için np.exp ile gerçek USD değerine dönüyoruz
    predicted_price = np.exp(pred_log)
    st.success(f"**{selected_model_name}** Tahmini Elmas Fiyatı: **${predicted_price:,.2f}**")