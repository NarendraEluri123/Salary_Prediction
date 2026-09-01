import os
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")


st.set_page_config(page_title="Salary Prediction App", page_icon="💼", layout="wide")


COLUMN_NAMES = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]


@st.cache_data
def load_dataset():
    """Load the Adult income dataset or fall back to a synthetic sample."""
    try:
        df = pd.read_csv(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            header=None,
            names=COLUMN_NAMES,
            na_values=" ?",
            skipinitialspace=True,
        )
        return df
    except Exception:
        np.random.seed(42)
        n = 1200
        return pd.DataFrame(
            {
                "age": np.random.randint(18, 75, n),
                "workclass": np.random.choice([
                    "Private", "Self-emp-not-inc", "Local-gov", "State-gov",
                    "Federal-gov", np.nan
                ], n, p=[0.70, 0.08, 0.07, 0.05, 0.05, 0.05]),
                "fnlwgt": np.random.randint(10000, 1500000, n),
                "education": np.random.choice([
                    "Bachelors", "HS-grad", "Some-college", "Masters",
                    "Assoc-acdm", "11th"
                ], n),
                "education-num": np.random.randint(1, 16, n),
                "marital-status": np.random.choice([
                    "Married-civ-spouse", "Never-married", "Divorced", "Separated"
                ], n),
                "occupation": np.random.choice([
                    "Exec-managerial", "Prof-specialty", "Craft-repair",
                    "Sales", "Adm-clerical", np.nan
                ], n, p=[0.15, 0.20, 0.15, 0.15, 0.30, 0.05]),
                "relationship": np.random.choice([
                    "Husband", "Not-in-family", "Wife", "Own-child", "Unmarried"
                ], n),
                "race": np.random.choice([
                    "White", "Black", "Asian-Pac-Islander", "Other"
                ], n, p=[0.85, 0.09, 0.04, 0.02]),
                "sex": np.random.choice(["Male", "Female"], n, p=[0.67, 0.33]),
                "capital-gain": np.random.choice([0, 5178, 15024, 7688], n, p=[0.92, 0.03, 0.03, 0.02]),
                "capital-loss": np.random.choice([0, 1902, 2042, 1887], n, p=[0.95, 0.02, 0.02, 0.01]),
                "hours-per-week": np.random.randint(10, 80, n),
                "native-country": np.random.choice([
                    "United-States", "Mexico", "India", "Philippines", np.nan
                ], n, p=[0.88, 0.05, 0.03, 0.02, 0.02]),
                "income": np.random.choice(["<=50K", ">50K"], n, p=[0.75, 0.25]),
            }
        )


@st.cache_resource
def train_model():
    df = load_dataset()
    df = df.copy()
    df.drop(columns=["fnlwgt"], inplace=True)

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    for col in ["workclass", "occupation", "native-country"]:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    df["income"] = (df["income"].str.strip().str.replace(".", "", regex=False) == ">50K").astype(int)

    label_encoders = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    X = df.drop(columns=["income"])
    y = df["income"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, lr_pred)

    rf = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)

    best_model = "logistic" if lr_acc >= rf_acc else "random_forest"
    model = {"logistic": lr, "random_forest": rf}[best_model]
    model_type = best_model
    feature_columns = X.columns.tolist()

    return {
        "model": model,
        "model_type": model_type,
        "scaler": scaler,
        "label_encoders": label_encoders,
        "feature_columns": feature_columns,
        "lr_model": lr,
        "rf_model": rf,
        "lr_acc": lr_acc,
        "rf_acc": rf_acc,
    }


def encode_employee(profile, label_encoders, feature_columns, scaler, model_type):
    row = {}
    for col in feature_columns:
        value = profile.get(col)
        if col in label_encoders:
            le = label_encoders[col]
            row[col] = le.transform([str(value)])[0] if str(value) in le.classes_ else 0
        else:
            row[col] = value

    df_row = pd.DataFrame([row])[feature_columns]
    if model_type == "logistic":
        return scaler.transform(df_row.values)
    return df_row.values


st.title("💼 Employee Salary Prediction")
st.caption("Predict whether a person is likely to earn more than $50K per year.")

with st.sidebar:
    st.header("Employee Profile")
    profile = {
        "age": st.slider("Age", 18, 80, 35),
        "workclass": st.selectbox("Work Class", ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Federal-gov", "Without-pay"]),
        "education": st.selectbox("Education", ["Bachelors", "HS-grad", "Some-college", "Masters", "Assoc-acdm", "11th", "Doctorate", "Prof-school", "5th-6th", "7th-8th"]),
        "education-num": st.slider("Education Years", 1, 16, 12),
        "marital-status": st.selectbox("Marital Status", ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed", "Married-spouse-absent", "Married-AF-spouse"]),
        "occupation": st.selectbox("Occupation", ["Exec-managerial", "Prof-specialty", "Craft-repair", "Sales", "Adm-clerical", "Other-service", "Machine-op-inspct", "Transport-moving", "Handlers-cleaners"]),
        "relationship": st.selectbox("Relationship", ["Husband", "Not-in-family", "Wife", "Own-child", "Unmarried", "Other-relative"]),
        "race": st.selectbox("Race", ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]),
        "sex": st.selectbox("Sex", ["Male", "Female"]),
        "capital-gain": st.number_input("Capital Gain", min_value=0, max_value=100000, value=0, step=100),
        "capital-loss": st.number_input("Capital Loss", min_value=0, max_value=50000, value=0, step=100),
        "hours-per-week": st.slider("Hours per Week", 1, 100, 40),
        "native-country": st.selectbox("Native Country", ["United-States", "Mexico", "India", "Philippines", "Germany", "Canada", "England", "Puerto-Rico", "China", "Italy"]),
    }


if st.button("Predict Salary", type="primary"):
    model_info = train_model()
    model = model_info["model"]
    model_type = model_info["model_type"]
    scaler = model_info["scaler"]
    label_encoders = model_info["label_encoders"]
    feature_columns = model_info["feature_columns"]

    X_input = encode_employee(profile, label_encoders, feature_columns, scaler, model_type)

    if model_type == "logistic":
        prediction = model.predict(X_input)[0]
        probabilities = model.predict_proba(X_input)[0]
    else:
        prediction = model.predict(X_input)[0]
        probabilities = model.predict_proba(X_input)[0]

    label_map = {0: "<= 50K", 1: "> 50K"}
    outcome = label_map[prediction]
    prob_lower = probabilities[0] * 100
    prob_higher = probabilities[1] * 100

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"Predicted salary band: {outcome}")
    else:
        st.info(f"Predicted salary band: {outcome}")

    col1, col2 = st.columns(2)
    col1.metric("Probability of <=50K", f"{prob_lower:.1f}%")
    col2.metric("Probability of >50K", f"{prob_higher:.1f}%")

    st.write("Model summary:")
    st.write(
        f"- Logistic Regression accuracy: {model_info['lr_acc'] * 100:.2f}%"
    )
    st.write(
        f"- Random Forest accuracy: {model_info['rf_acc'] * 100:.2f}%"
    )
    st.write(f"- Selected model: {model_type.replace('_', ' ').title()}")

else:
    st.info("Use the sidebar to enter employee details and click Predict Salary.")

st.markdown("---")
st.write("This app uses the Adult dataset pattern to estimate whether the person's salary is likely to be above or below $50K.")
