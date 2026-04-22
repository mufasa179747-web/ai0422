import pandas as pd
import streamlit as st
from joblib import load
from pathlib import Path

st.set_page_config(page_title="Iris 分類模型預測", page_icon="🌸", layout="centered")


MODEL_PATHS = {
    "KNN": "KNN_model.joblib",
    "羅吉斯迴歸": "Logistic_Regression_model.joblib",
    "高斯貝葉斯": "Gaussian_Naive_Bayes_model.joblib",
    "XGBoost": "XGBoost_model.joblib",
}

TARGET_NAMES = ["Setosa", "Versicolor", "Virginica"]
FEATURE_COLUMNS = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]


@st.cache_resource
def load_models() -> dict:
    models = {}
    for model_name, model_path in MODEL_PATHS.items():
        models[model_name] = load(model_path)
    return models


@st.cache_resource
def load_scaler():
    scaler_iris = Path("scaler_iris.joblib")
    if scaler_iris.exists():
        return load(scaler_iris)

    scaler_model = Path("scaler_model.joblib")
    if scaler_model.exists():
        return load(scaler_model)

    raise FileNotFoundError("找不到 scaler_iris.joblib 或 scaler_model.joblib")


st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(130deg, #eef6ff 0%, #f8fff4 50%, #fff6e8 100%);
        }
        .main-title {
            font-size: 2.1rem;
            font-weight: 800;
            color: #143a52;
            margin-bottom: 0.3rem;
        }
        .sub-title {
            color: #355a70;
            margin-bottom: 1.2rem;
        }
        .result-box {
            background: #ffffff;
            border: 1px solid #d9e7f5;
            border-radius: 14px;
            padding: 1rem;
            box-shadow: 0 6px 18px rgba(20, 58, 82, 0.08);
            margin-top: 0.8rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='main-title'>Iris 分類模型預測 APP</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>選擇模型並輸入花朵特徵值，按下按鈕即可得到分類結果。</div>",
    unsafe_allow_html=True,
)

models = load_models()
scaler = load_scaler()

selected_model = st.selectbox("選擇分類模型", list(MODEL_PATHS.keys()))

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
    petal_length = st.slider("Petal Length (cm)", min_value=1.0, max_value=7.0, value=4.3, step=0.1)
with col2:
    sepal_width = st.slider("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
    petal_width = st.slider("Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.3, step=0.1)

if st.button("進行預測", type="primary", use_container_width=True):
    model = models[selected_model]
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_COLUMNS,
    )
    scaled_data = scaler.transform(input_data)
    pred_class = int(model.predict(scaled_data)[0])

    st.markdown("<div class='result-box'>", unsafe_allow_html=True)
    st.success(f"預測結果：{TARGET_NAMES[pred_class]} (類別 {pred_class})")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(scaled_data)[0]
        for idx, prob in enumerate(probs):
            st.write(f"{TARGET_NAMES[idx]}: {prob:.2%}")

    st.markdown("</div>", unsafe_allow_html=True)
