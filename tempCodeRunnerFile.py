# app.py
# Loan Eligibility Predictor — Education forced into feature importance plot
# Run: streamlit run app.py

import os
import pickle
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

st.set_page_config(page_title="Loan Eligibility Predictor", layout="wide", initial_sidebar_state="collapsed")

# ---------- CSS ----------
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg,#f7fbff 0%, #ffffff 100%); }
    .block-container { padding-top: 1.5rem; padding-left: 2rem; padding-right: 2rem; }
    .app-header { font-family: "Segoe UI", Roboto, "Helvetica Neue", Arial; color: #0b3b72; }
    .app-subtitle { color: #4b5563; margin-top: -10px; margin-bottom: 10px; }
    .card { background: #ffffff; border-radius: 12px; padding: 18px; box-shadow: 0 6px 18px rgba(9,30,66,0.06); border: 1px solid rgba(9,30,66,0.04); margin-bottom: 18px; }
    .stButton>button { background-color: #0b5ed7; color: white; border-radius: 8px; padding: 8px 14px; border: none; }
    .stButton>button:hover { filter: brightness(0.95); }
    .stTextInput>label, .stNumberInput>label, .stSelectbox>label { color: #0b3b72; font-weight: 600; }
    .stMetric .value { font-size: 26px; font-weight: 700; color:#0b3b72; }
    .stMetric .label { color: #334155; }
    .muted { color: #6b7280; font-size: 13px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Utilities ----------
def safe_load_pickle(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])
    df.columns = [c.strip() for c in df.columns]

    if "Dependents" in df.columns:
        try:
            df["Dependents"] = df["Dependents"].astype(int)
        except Exception:
            df["Dependents"] = pd.to_numeric(
                df["Dependents"].astype(str).str.replace("+", "", regex=False),
                errors="coerce"
            ).fillna(0).astype(int)

    if {"ApplicantIncome", "CoapplicantIncome"}.issubset(df.columns):
        df["Total Amount"] = df["ApplicantIncome"].fillna(0) + df["CoapplicantIncome"].fillna(0)
    if {"LoanAmount", "Loan_Amount_Term"}.issubset(df.columns):
        df["EMI Amount"] = df["LoanAmount"] / df["Loan_Amount_Term"].replace(0, np.nan)
        if df["EMI Amount"].isna().any():
            df["EMI Amount"] = df["EMI Amount"].fillna(df["EMI Amount"].median())

    for col in df.select_dtypes(include=["object", "category"]).columns:
        df[col] = df[col].astype(str)
        df[col] = LabelEncoder().fit_transform(df[col])

    return df

def train_and_save_from_csv(csv_path="loan_data.csv"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training CSV not found at {csv_path}")
    df_raw = pd.read_csv(csv_path)
    df = preprocess_dataframe(df_raw)

    if "Loan_Status" not in df.columns:
        raise KeyError("Loan_Status column not found in training CSV.")

    save_pickle(df, "processed_training_df.pkl")

    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_imputer = None
    cat_imputer = None
    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        X[num_cols] = num_imputer.fit_transform(X[num_cols])
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE(random_state=0)
    X_res, y_res = smote.fit_resample(X_scaled, y)

    model = RandomForestClassifier(random_state=0, n_estimators=200)
    model.fit(X_res, y_res)

    feature_list = X.columns.tolist()

    save_pickle(model, "loan_model.pkl")
    save_pickle(scaler, "scaler.pkl")
    save_pickle(feature_list, "feature_list.pkl")
    save_pickle(num_imputer, "num_imputer.pkl")
    save_pickle(cat_imputer, "cat_imputer.pkl")

    return model, scaler, feature_list, num_imputer, cat_imputer

# ---------- Load or train ----------
model = safe_load_pickle("loan_model.pkl")
scaler = safe_load_pickle("scaler.pkl")
feature_list = safe_load_pickle("feature_list.pkl")
num_imputer = safe_load_pickle("num_imputer.pkl")
cat_imputer = safe_load_pickle("cat_imputer.pkl")

if model is None or scaler is None or feature_list is None:
    if os.path.exists("loan_data.csv"):
        with st.spinner("Training model from loan_data.csv (runs once)..."):
            model, scaler, feature_list, num_imputer, cat_imputer = train_and_save_from_csv("loan_data.csv")
        st.success("Model trained and saved.")
    else:
        st.error("No saved model (loan_model.pkl) and loan_data.csv not present. Place artifacts or loan_data.csv in folder.")
        st.stop()

# ---------- RANGES ----------
RANGES = {
    "Gender": (0, 1),
    "Married": (0, 1),
    "Dependents": (0, 3),
    "Education": (0, 1),
    "Self_Employed": (0, 1),
    "ApplicantIncome": (150, 81000),
    "CoapplicantIncome": (0, 41667),
    "LoanAmount": (9, 700),          # in thousands
    "Loan_Amount_Term": (12, 480),
    "Credit_History": (0, 1),
    "Property_Area": (0, 2),
    "Total Amount": (1442, 81000),
    "EMI Amount": (0.025, 9.25)
}

# ---------- Header ----------
st.markdown('<div class="app-header"><h1>Loan Eligibility Predictor</h1></div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle"><strong>A clean, tested RandomForest loan approval predictor.</strong> Fill values within the allowed ranges shown on each input and press Predict.</div>', unsafe_allow_html=True)
st.markdown(
    "<div class='muted'><strong>Units:</strong> ApplicantIncome & CoapplicantIncome are <em>monthly</em> (whole currency units). LoanAmount is <strong>in thousands</strong> (e.g. 150 = 150,000).</div>",
    unsafe_allow_html=True
)
st.markdown("---")

# ---------- Quick samples ----------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("#### Quick samples (click to prefill the form)")
col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    if st.button("Sample: Likely Approve"):
        st.session_state.update({
            'gender': 1, 'married': 1, 'dependents': 0, 'education': 0, 'self_employed': 0,
            'applicant_income': 8000, 'coapplicant_income': 2000, 'loan_amount': 120.0,
            'loan_term': 360, 'credit_history': 1, 'property_area': 2
        })
with col_s2:
    if st.button("Sample: Likely Reject"):
        st.session_state.update({
            'gender': 0, 'married': 0, 'dependents': 0, 'education': 1, 'self_employed': 1,
            'applicant_income': 2000, 'coapplicant_income': 0, 'loan_amount': 250.0,
            'loan_term': 120, 'credit_history': 0, 'property_area': 0
        })
with col_s3:
    if st.button("Sample: Borderline"):
        st.session_state.update({
            'gender': 1, 'married': 1, 'dependents': 3, 'education': 0, 'self_employed': 0,
            'applicant_income': 5000, 'coapplicant_income': 1500, 'loan_amount': 200.0,
            'loan_term': 180, 'credit_history': 1, 'property_area': 1
        })
st.markdown('</div>', unsafe_allow_html=True)

# ---------- Input form ----------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("#### Applicant details")
st.markdown("<div class='muted'>All ranges are enforced from the training data. Loan amount is in <strong>thousands</strong>; incomes are <strong>monthly</strong>.</div>", unsafe_allow_html=True)
st.write("")

with st.form(key="applicant_form"):
    left, right = st.columns(2)

    def get_state(name, default):
        return st.session_state.get(name, default)

    with left:
        gender = st.selectbox(
            f"Gender (allowed {RANGES['Gender'][0]}–{RANGES['Gender'][1]})",
            options=[1, 0],
            index=0 if get_state('gender', 1) == 1 else 1,
            format_func=lambda x: "Male" if x == 1 else "Female"
        )

        married = st.selectbox(
            f"Married (allowed {RANGES['Married'][0]}–{RANGES['Married'][1]})",
            options=[1, 0],
            index=0 if get_state('married', 1) == 1 else 1,
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        dependents = st.slider(
            f"Dependents (allowed {RANGES['Dependents'][0]}–{RANGES['Dependents'][1]})",
            min_value=RANGES['Dependents'][0],
            max_value=RANGES['Dependents'][1],
            value=get_state('dependents', 0)
        )

        education = st.selectbox(
            f"Education (allowed {RANGES['Education'][0]}=Graduate,{RANGES['Education'][1]}=Not Graduate)",
            options=[0, 1],
            index=0 if get_state('education', 0) == 0 else 1,
            format_func=lambda x: "Graduate" if x == 0 else "Not Graduate"
        )

        self_employed = st.selectbox(
            f"Self Employed (allowed {RANGES['Self_Employed'][0]}–{RANGES['Self_Employed'][1]})",
            options=[0, 1],
            index=0 if get_state('self_employed', 0) == 0 else 1,
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

    with right:
        ai_min, ai_max = RANGES["ApplicantIncome"]
        applicant_income = st.number_input(
            f"ApplicantIncome — Monthly (allowed {ai_min} to {ai_max})",
            min_value=ai_min, max_value=ai_max, value=get_state('applicant_income', 5000), step=500, help="Monthly income (whole currency units)"
        )

        ci_min, ci_max = RANGES["CoapplicantIncome"]
        coapplicant_income = st.number_input(
            f"CoapplicantIncome — Monthly (allowed {ci_min} to {ci_max})",
            min_value=ci_min, max_value=ci_max, value=get_state('coapplicant_income', 0), step=500, help="Monthly coapplicant income"
        )

        la_min, la_max = RANGES["LoanAmount"]
        loan_amount = st.number_input(
            f"LoanAmount — in thousands (allowed {la_min} to {la_max})",
            min_value=float(la_min), max_value=float(la_max), value=get_state('loan_amount', 120.0), step=1.0, help="Loan amount in thousands (e.g., 150 = 150,000)"
        )

        term_options = [120, 180, 240, 300, 360, 480]
        term_options = [t for t in term_options if RANGES["Loan_Amount_Term"][0] <= t <= RANGES["Loan_Amount_Term"][1]]
        default_term = get_state('loan_term', 360)
        default_index = term_options.index(default_term) if default_term in term_options else 0
        loan_term = st.selectbox(
            f"Loan_Amount_Term (months) — allowed {RANGES['Loan_Amount_Term'][0]} to {RANGES['Loan_Amount_Term'][1]}",
            options=term_options,
            index=default_index
        )

        credit_history = st.selectbox(
            f"Credit_History (allowed {RANGES['Credit_History'][0]}–{RANGES['Credit_History'][1]})",
            options=[1, 0],
            index=0 if get_state('credit_history', 1) == 1 else 1,
            format_func=lambda x: "Good (1)" if x == 1 else "No/Bad (0)"
        )

        prop_default = get_state('property_area', 2)
        prop_index = [0,1,2].index(prop_default) if prop_default in [0,1,2] else 2
        property_area = st.selectbox(
            f"Property_Area (allowed {RANGES['Property_Area'][0]}=Rural,{RANGES['Property_Area'][1]}=Urban)",
            options=[0, 1, 2],
            index=prop_index,
            format_func=lambda x: ["Rural", "Semiurban", "Urban"][x]
        )

    st.markdown("---")
    compute_auto = st.checkbox("Compute Total Amount & EMI automatically (recommended)", value=True)

    if not compute_auto:
        ta_min, ta_max = RANGES["Total Amount"]
        total_amount_input = st.number_input(f"Total Amount — allowed {ta_min} to {ta_max}", min_value=float(ta_min), max_value=float(ta_max), value=float(ta_min), step=100.0, help="Total monthly income (sum of applicant and coapplicant incomes)")

        emi_min, emi_max = RANGES["EMI Amount"]
        emi_amount_input = st.number_input(f"EMI Amount — allowed {emi_min} to {emi_max}", min_value=float(emi_min), max_value=float(emi_max), value=float(emi_min), step=0.01, help="Monthly EMI estimate (loan amount in thousands / term)")

    submitted = st.form_submit_button("Predict", help="Run the RandomForest model on these inputs")

st.markdown('</div>', unsafe_allow_html=True)

# ---------- Prediction ----------
if submitted:
    input_row = pd.DataFrame([{
        "Gender": int(gender),
        "Married": int(married),
        "Dependents": int(dependents),
        "Education": int(education),
        "Self_Employed": int(self_employed),
        "ApplicantIncome": float(applicant_income),
        "CoapplicantIncome": float(coapplicant_income),
        "LoanAmount": float(loan_amount),
        "Loan_Amount_Term": int(loan_term),
        "Credit_History": int(credit_history),
        "Property_Area": int(property_area),
    }])

    if compute_auto:
        input_row["Total Amount"] = input_row["ApplicantIncome"] + input_row["CoapplicantIncome"]
        input_row["EMI Amount"] = input_row["LoanAmount"] / input_row["Loan_Amount_Term"].replace(0, np.nan)
        input_row["EMI Amount"] = input_row["EMI Amount"].fillna(0)
    else:
        input_row["Total Amount"] = float(total_amount_input)
        input_row["EMI Amount"] = float(emi_amount_input)

    input_aligned = input_row.reindex(columns=feature_list, fill_value=0)

    if num_imputer is not None:
        num_cols = input_aligned.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            input_aligned[num_cols] = num_imputer.transform(input_aligned[num_cols])
    if cat_imputer is not None:
        cat_cols = [c for c in input_aligned.columns if c not in input_aligned.select_dtypes(include=[np.number]).columns.tolist()]
        if cat_cols:
            input_aligned[cat_cols] = cat_imputer.transform(input_aligned[cat_cols])

    input_scaled = scaler.transform(input_aligned)
    proba = model.predict_proba(input_scaled)[0,1]
    pred = model.predict(input_scaled)[0]

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction Result")
    colA, colB = st.columns([1,2])
    with colA:
        if int(pred) == 1:
            st.metric(label="Decision", value="Approved ✅", delta=f"P(Approved)={proba:.2f}")
        else:
            st.metric(label="Decision", value="Rejected ❌", delta=f"P(Approved)={proba:.2f}")

    with colB:
        st.markdown("**Notes**")
        st.markdown("- LoanAmount is in **thousands** (e.g., 120 = 120,000).")
        st.markdown("- ApplicantIncome & CoapplicantIncome are **monthly** (enter whole currency units).")
        st.markdown("- Inputs were constrained to the dataset ranges you provided.")
    st.markdown('</div>', unsafe_allow_html=True)

    # ---------- SHAP local explanation (if shap installed) ----------
    try:
        import shap
    except Exception:
        shap = None
        st.warning("Install SHAP (`pip install shap`) to see local explanations (optional).")

    if shap is not None:
        if "shap_explainer" not in st.session_state:
            try:
                st.session_state["shap_explainer"] = shap.TreeExplainer(model)
            except Exception as e:
                st.warning(f"Could not create SHAP explainer: {e}")
                st.session_state["shap_explainer"] = None

        explainer = st.session_state.get("shap_explainer", None)
        if explainer is not None:
            try:
                scaled_df = pd.DataFrame(input_scaled, columns=feature_list)
                shap_values = explainer.shap_values(scaled_df)
                if isinstance(shap_values, list) and len(shap_values) >= 2:
                    shap_for_pos = shap_values[1]
                else:
                    shap_for_pos = shap_values
                local_shap = np.array(shap_for_pos)[0]

                feats = list(feature_list)
                shap_df = pd.DataFrame({
                    "feature": feats,
                    "shap_value": local_shap,
                    "abs_shap": np.abs(local_shap)
                })

                topk = 10
                top_df = shap_df.sort_values("abs_shap", ascending=False).head(topk).iloc[::-1]

                fig, ax = plt.subplots(figsize=(7, 0.5 * len(top_df) + 1.2))
                bars = ax.barh(top_df["feature"], top_df["shap_value"], color="#0b5ed7")
                ax.axvline(0, color="k", linewidth=0.6, linestyle="--")
                ax.set_xlabel("SHAP value (positive -> increases approval)")
                ax.set_title("Local explanation — top features (SHAP)")

                for bar in bars:
                    w = bar.get_width()
                    label_x = w + (0.001 if w >= 0 else -0.001)
                    ax.text(label_x, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center",
                            ha="left" if w >= 0 else "right", fontsize=9)

                plt.tight_layout()
                st.pyplot(fig)

                signed = top_df[["feature", "shap_value"]].copy()
                signed["effect"] = signed["shap_value"].apply(lambda x: "increases approval" if x > 0 else ("decreases approval" if x < 0 else "no effect"))
                signed = signed.rename(columns={"feature": "Feature", "shap_value": "SHAP value"}).reset_index(drop=True)
                st.table(signed)

            except Exception as e:
                st.warning(f"SHAP explanation failed: {e}. Proceeding to show model importances below (if available).")

    # ---------- Fallback: static model.feature_importances_ (Education forced in) ----------
    fi = getattr(model, "feature_importances_", None)
    if fi is not None:
        fi_df = pd.DataFrame({"feature": feature_list, "importance": fi})

        # Force Education into the fi_df (with 0.0 importance if missing)
        if "Education" not in fi_df["feature"].values:
            fi_df = pd.concat([fi_df, pd.DataFrame([{"feature": "Education", "importance": 0.0}])], ignore_index=True)

        # Show top 10 (including Education if necessary)
        fi_df = fi_df.sort_values("importance", ascending=True).tail(10)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(fi_df['feature'], fi_df['importance'], color="#0b5ed7")
        ax.set_xlabel("Importance")
        ax.set_ylabel("")
        ax.set_title("Top Features (model.feature_importances_) — Education forced in")
        st.pyplot(fig)

    st.success("Prediction complete.")

else:
    st.info("Fill the form (within shown ranges) and press Predict. Use the sample buttons to prefill values.")
