import streamlit as st
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.svm import SVR
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- Logger ----------------
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# ---------------- Session State ----------------
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

# ---------------- Folder Setup ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

log("Application started")

# ---------------- Page Config ----------------
st.set_page_config("End-to-End SVM Regression", layout="wide")
st.title("End-to-End SVM Regression Platform")

# ---------------- Sidebar ----------------
st.sidebar.header("SVR Settings")
kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
C = st.sidebar.slider("C", 0.1, 100.0, 1.0)
epsilon = st.sidebar.slider("Epsilon", 0.01, 1.0, 0.1)

# ---------------- Step 1: Data Ingestion ----------------
st.header("Step 1: Data Ingestion")

if st.button("Download California Housing Dataset"):
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    raw_path = os.path.join(RAW_DIR, "california_housing.csv")
    df.to_csv(raw_path, index=False)

    st.success("Dataset downloaded successfully")
    st.info(raw_path)

# Load raw dataset if exists
raw_file = os.path.join(RAW_DIR, "california_housing.csv")
if os.path.exists(raw_file):
    df = pd.read_csv(raw_file)
else:
    st.warning("No raw dataset found")
    st.stop()

# ---------------- Step 2: EDA ----------------
st.header("Step 2: EDA")
st.dataframe(df.head())
st.write("Shape:", df.shape)
st.write("Missing values:", df.isnull().sum())

fig, ax = plt.subplots()
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ---------------- Step 3: Data Cleaning ----------------
st.header("Step 3: Data Cleaning")

df_clean = df.copy()  # dataset has no missing values
st.session_state.df_clean = df_clean

st.success("Data cleaning completed")

# ---------------- Step 4: Save Cleaned Data ----------------
if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("Please clean data first")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_path = os.path.join(
            CLEANED_DIR, f"cleaned_{timestamp}.csv"
        )
        st.session_state.df_clean.to_csv(clean_path, index=False)
        st.success("Cleaned dataset saved")
        st.info(clean_path)
        log(f"Cleaned dataset saved at {clean_path}")

# ---------------- Step 5: Load Cleaned Dataset ----------------
st.header("Step 5: Load Cleaned Dataset")

files = os.listdir(CLEANED_DIR)

if files:
    selected = st.selectbox("Select Dataset", files)
    df_model = pd.read_csv(os.path.join(CLEANED_DIR, selected))
    st.dataframe(df_model.head())
else:
    st.warning("No cleaned datasets found")
    st.stop()

# ---------------- Step 6: Train SVM Regression ----------------
st.header("Step 6: Train SVM Regression")

target = "MedHouseVal"
y = df_model[target]

X = df_model.drop(columns=[target])
X = X.select_dtypes(include=np.number)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = SVR(kernel=kernel, C=C, epsilon=epsilon)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- Step 7: Evaluation ----------------
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.success("SVR Model Trained Successfully")
log(f"SVR trained | RMSE={rmse:.3f}, R2={r2:.3f}")

col1, col2, col3 = st.columns(3)
col1.metric("RMSE", f"{rmse:.3f}")
col2.metric("MAE", f"{mae:.3f}")
col3.metric("R² Score", f"{r2:.3f}")

# ---------------- Step 8: Visualization ----------------
st.header("Step 8: Actual vs Predicted")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Values")
ax.set_ylabel("Predicted Values")
ax.set_title("SVR: Actual vs Predicted")
st.pyplot(fig)
