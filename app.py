import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image

st.set_page_config(page_title="Complaint Prediction Tool", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');
.stApp { background-color: #f0f7ff; font-family: 'Roboto', sans-serif; }
.header {
    background: linear-gradient(90deg, #153647 0%, #1a4d64 100%);
    padding: 5px 20px;
    border-radius: 0 0 15px 15px;
    margin-bottom: 20px;
    color: white;
    box-shadow: 0 6px 15px rgba(21, 54, 71, 0.4);
    text-align: center;
    display: flex;
    align-items: center;
    justify-content: center;
}
.header-title { font-size: 36px; font-weight: 700; letter-spacing: 1px; margin: 0; }
.subtitle-text {
    text-align: center;
    color: #16d49b;
    font-size: 20px;
    margin-top: 15px;
    margin-bottom: 30px;
    font-weight: 500;
}
.stFileUploader > div > div {
    background-color: rgba(255, 255, 255, 0.95);
    padding: 25px;
    border-radius: 15px;
    border: 2px dashed #16d49b;
    box-shadow: inset 0 0 10px rgba(22, 212, 155, 0.1);
}
.stButton > button {
    background-color: #16d49b;
    color: white;
    border: none;
    padding: 12px 24px;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.3s;
    width: 100%;
    box-shadow: 0 4px 6px rgba(22, 212, 155, 0.2);
}
.stButton > button:hover {
    background-color: #12b585;
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(22, 212, 155, 0.4);
}
.stDownloadButton > button {
    background-color: #153647;
    color: white;
    box-shadow: 0 4px 6px rgba(21, 54, 71, 0.2);
}
.stDownloadButton > button:hover {
    background-color: #0f2a38;
    box-shadow: 0 6px 12px rgba(21, 54, 71, 0.4);
}
.metric-card {
    background: none;
    border: 2px solid #153647;
    color: #153647;
    padding: 10px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(21, 54, 71, 0.1);
}
.metric-title { font-size: 16px; font-weight: 400; margin-bottom: 5px; opacity: 0.9; }
.metric-value { font-size: 24px; font-weight: 700; }
.stDataFrame table th { background-color: #153647; color: white; }
.logo-container {
    text-align: center;
    margin-bottom: 20px;
    padding: 15px;
    background-color: white;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(21, 54, 71, 0.1);
}
.logo-img { max-width: 100%; height: auto; }
</style>
""", unsafe_allow_html=True)


with st.sidebar:
    st.markdown('<div class="logo-container"><h3 style="color:#153647;text-align:center;margin:0;">Complaint Predictor</h3></div>', unsafe_allow_html=True)
    st.markdown("### About This Tool")
    st.write("This tool predicts the likelihood of a case being a complaint using an Isolation Forest model.")
    st.markdown("#### How to Use")
    st.write("1. Upload CSV/XLSX file")
    st.write("2. The tool applies same preprocessing as training")
    st.write("3. View predictions")
    st.write("4. Download results")

col1, col2, col3 = st.columns([0.1, 1, 0.1])
with col2:
    st.markdown('<div class="header"><h1 class="header-title">Complaint Prediction Tool</h1></div>', unsafe_allow_html=True)

st.markdown('<p class="subtitle-text">Upload your data and get predicted complaints.</p>', unsafe_allow_html=True)

uploaded = st.file_uploader("Upload Customer Inquiry Data", type=["csv", "xlsx"], label_visibility="collapsed")


@st.cache_resource
def load_artifacts():
    artifact = joblib.load("complaint_prediction_model.pkl")
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    encoders = artifact["label_encoders"]

    proc_lookup = pd.read_pickle("process_name_dist.pkl")
    user_lookup = pd.read_pickle("users_distribution.pkl")

    return model, feature_cols, encoders, proc_lookup, user_lookup


model, feature_cols, encoders, proc_lookup, user_lookup = load_artifacts()

if uploaded:

    df = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
    original_df = df.copy()

    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    if "Case Id" not in df.columns:
        st.error("'Case Id' column is missing. Please include it.")
        st.stop()

    required_raw_cols = [
        "Region", "Processing Team", "Scheme", "Process Name", "Process Category",
        "Failed Process Target", "Fee Count", "Current Activity", "Current Activity User",
        "Failed Activity SLA", "Pend Case", "AVC", "Mercer Days",
        "Pend Days (Clock off)", "Member Initiated Event", "Contact Method",
        "Days To Target"
    ]

    missing_raw = [c for c in required_raw_cols if c not in df.columns]
    if missing_raw:
        st.error(f"Uploaded file is missing required columns: {missing_raw}")
        st.stop()

    df["Process Category"] = (
        df["Process Category"]
        .astype(str)
        .str.strip()
        .str.lower()
        .apply(lambda x: 1 if x == "complaint" else 0)
    )

    drop_cols = [
        "Assigned To","Date Disclosure Letter Issued","Last Action By","Action Post Pend",
        "Date Due To Unpend","Current Activity Reason","Cash Payment","Event Type",
        "Disclosure Date","Cashflow","Last UnPend Date","Vulnerable Customer",
        "Event Date","Mbr Location","Mbr Class","Closed Date","Prematurely Closed",
        "Current Activity SLA","Current Activity Start Date","Process Target Date",
        "Process SLA Date","Start Date","Regulated Death Claim","Payroll Tax Month",
        "Case Data","Optional/Payrun Date","Disclosure Deadline missed","Parent Case",
        "Pend SLA Clock On","Overseas Arrangement","Pend Reason","Case Indicator",
        "Benefit Type","Unique Identifier (NINO Encrypted)","GOC","Title",
        "Team","Location","Process Type"
    ]
    df = df.drop(columns=drop_cols, errors="ignore")

   
    df["Days_Until_Target"] = df["Days To Target"].apply(lambda x: x if x >= 0 else 0)
    df["Days_Overdue"] = df["Days To Target"].apply(lambda x: -x if x < 0 else 0)
    df.drop(columns=["Days To Target"], inplace=True)

    df = df.merge(
        user_lookup[["user_total", "user_complaint_rate"]],
        left_on="Current Activity User",
        right_index=True,
        how="left"
    ).fillna({"user_total": 0, "user_complaint_rate": 0})

    df = df.merge(
        proc_lookup[["proc_total", "proc_complaint_rate"]],
        left_on="Process Name",
        right_index=True,
        how="left"
    ).fillna({"proc_total": 0, "proc_complaint_rate": 0})


    # 4. ROBUST ENCODING (The Fix)
    for col, encoder in encoders.items():
        if col in df.columns:
            # Handle NaN values
            df[col] = df[col].fillna("Unknown").astype(str)
            
            # Handle Unseen values: if the value isn't in encoder.classes_, replace with first known class
            valid_classes = set(encoder.classes_)
            default_val = encoder.classes_[0]
            df[col] = df[col].apply(lambda x: x if x in valid_classes else default_val)
            
            df[col] = encoder.transform(df[col])

    # 5. Final Alignment & Prediction
    df_model_input = df.reindex(columns=feature_cols, fill_value=0)
    df_model_input = df_model_input.replace([np.inf, -np.inf], 0).fillna(0)

    df_model_input = df.reindex(columns=feature_cols, fill_value=0)
    df_model_input = df_model_input.replace([np.inf, -np.inf], np.nan).fillna(0)


    scores = model.decision_function(df_model_input.values)
    anomaly = model.predict(df_model_input.values)   

    df["Prediction"] = np.where(
        (df["Process Category"] == 1) & (anomaly == -1),
        1,  # complaint
        0   # normal
    )

    df["Prediction_Label"] = df["Prediction"].apply(lambda x: "Complaint" if x == 1 else "Normal")
    df["Complaint_Score"] = scores

    total_cases = len(df)
    complaint_cases = df[df["Prediction"] == 1].shape[0]
    rate = (complaint_cases / total_cases) * 100

    st.subheader("Prediction Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Cases", total_cases)
    c2.metric("Predicted Complaints", complaint_cases)
    c3.metric("Complaint Rate", f"{rate:.2f}%")

    st.subheader("Predicted Complaints")

    complaints_only = df[df["Prediction"] == 1][["Case Id", "Prediction_Label"]]
    st.dataframe(complaints_only, use_container_width=True)

    csv_complaints = complaints_only.to_csv(index=False).encode()
    st.download_button("Download Complaint Cases CSV",
        data=csv_complaints,
        file_name="complaint_cases.csv",
        mime="text/csv"
    )

    full_output = original_df.copy()
    full_output["Prediction_Label"] = df["Prediction_Label"]
    full_output["Complaint_Score"] = df["Complaint_Score"]

    csv_full = full_output.to_csv(index=False).encode()
    st.download_button("Download Full Predictions CSV",
        data=csv_full,
        file_name="complaint_predictions.csv",
        mime="text/csv"
    )




