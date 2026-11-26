from io import BytesIO
from pathlib import Path
import json

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Salary Insights", page_icon="💼", layout="wide")
ROOT = Path(__file__).resolve().parent

st.markdown("""
<style>
.block-container {max-width: 1320px; padding-top: 1.6rem; padding-bottom: 3rem;}
.hero {padding: 24px 28px; border-radius: 16px; background: linear-gradient(115deg,#102a43,#23627e); color: white; margin-bottom: 18px;}
.hero p {color: #d9e7ef; margin: 0;}
[data-testid="stMetric"] {background: #f5f8fb; border: 1px solid #e7edf3; padding: 14px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Salary Insights</h1><p>Explore salary patterns and estimate total pay.</p></div>', unsafe_allow_html=True)

MODEL_PATHS = [ROOT / "salary_prediction_model (1).joblib", ROOT / "salary_prediction_model.joblib", ROOT.parent / "salary_prediction_model (1).joblib"]
WEIGHT_PATHS = [ROOT / "salary_model_weights (1).json", ROOT / "salary_model_weights.json", ROOT.parent / "salary_model_weights (1).json", ROOT.parent / "salary_model_weights.json"]
DATA_PATHS = [ROOT / "Salaries.csv", ROOT / "Salaries.csv.zip", ROOT.parent / "Salaries.csv", ROOT.parent / "Salaries.csv.zip"]
model_path = next((p for p in MODEL_PATHS if p.is_file()), None)
weights_path = next((p for p in WEIGHT_PATHS if p.is_file()), None)
data_path = next((p for p in DATA_PATHS if p.is_file()), None)
loaded_model = None
model_load_note = "Model file not found."
if model_path:
    try:
        import joblib

        loaded_model = joblib.load(model_path)
        model_load_note = f"Model loaded ({getattr(loaded_model, 'n_features_in_', 'unknown')} input features)."
    except Exception as exc:
        model_load_note = f"Model file found, but could not load it: {exc.__class__.__name__}."


def numeric_series(frame, column):
    if column not in frame.columns:
        return pd.Series(float("nan"), index=frame.index)
    return pd.to_numeric(frame[column].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="coerce")


def load_dataset(source):
    if isinstance(source, (str, Path)):
        return pd.read_csv(source, low_memory=False)
    raw = source.getvalue()
    name = source.name.lower()
    if name.endswith(".zip"):
        return pd.read_csv(BytesIO(raw), compression="zip", low_memory=False)
    return pd.read_csv(BytesIO(raw), low_memory=False)


def prepare_data(frame):
    df = frame.copy()
    for col in ("TotalPay", "BasePay", "OvertimePay", "OtherPay", "Benefits", "Year"):
        if col in df:
            df[col] = numeric_series(df, col)
    if "TotalPay" not in df and all(c in df for c in ("BasePay", "OvertimePay", "OtherPay")):
        df["TotalPay"] = df[["BasePay", "OvertimePay", "OtherPay"]].fillna(0).sum(axis=1)
    return df


uploaded = None
with st.sidebar:
    st.header("Data and filters")
    if data_path:
        st.caption(f"Using local dataset: {data_path.name}")
    else:
        uploaded = st.file_uploader("Upload salary dataset (CSV or ZIP)", type=["csv", "zip"])
    st.divider()
    st.caption(model_load_note)
    st.caption(f"Saved scaler: Not found")

source = uploaded if uploaded is not None else data_path
df = None
load_error = None
if source is not None:
    try:
        df = prepare_data(load_dataset(source))
    except Exception as exc:
        load_error = str(exc)

tabs = st.tabs(["Overview", "Explore data", "Predict salary"])

with tabs[0]:
    st.subheader("Salary overview")
    if load_error:
        st.error(f"Could not load the dataset: {load_error}")
    elif df is None:
        st.info("The notebook references `Salaries.csv.zip`, but the dataset file is not in this project folder. Upload the CSV or ZIP in the sidebar to enable dataset KPIs, charts, and filters.")
        st.metric("Saved model artifact", "Available" if model_path else "Not found")
    else:
        filtered = df.copy()
        # Sidebar controls adapt to the columns available in the uploaded dataset.
        if "Year" in filtered and filtered["Year"].notna().any():
            years = sorted(filtered["Year"].dropna().astype(int).unique())
            if years:
                selected_years = st.sidebar.multiselect("Year", years, default=years, key="year_filter")
                filtered = filtered[filtered["Year"].isin(selected_years)]
        for col in ("Agency", "JobTitle", "Status"):
            if col in filtered and filtered[col].notna().any():
                options = sorted(filtered[col].dropna().astype(str).unique())
                chosen = st.sidebar.selectbox(col, ["All"] + options, key=f"filter_{col}")
                if chosen != "All":
                    filtered = filtered[filtered[col].astype(str) == chosen]
        pay = filtered["TotalPay"].dropna() if "TotalPay" in filtered else pd.Series(dtype=float)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Employees", f"{len(filtered):,}")
        k2.metric("Average total pay", f"${pay.mean():,.0f}" if not pay.empty else "—")
        k3.metric("Median total pay", f"${pay.median():,.0f}" if not pay.empty else "—")
        k4.metric("Highest total pay", f"${pay.max():,.0f}" if not pay.empty else "—")
        chart1, chart2 = st.columns(2)
        with chart1:
            st.markdown("#### Total pay distribution")
            if not pay.empty:
                hist = pd.cut(pay, bins=20).value_counts().sort_index()
                hist.index = hist.index.astype(str)
                st.bar_chart(hist.rename("Employees"), height=300)
            else:
                st.caption("No usable TotalPay values in this selection.")
        with chart2:
            st.markdown("#### Highest paying job titles")
            if "JobTitle" in filtered and not pay.empty:
                top = filtered.groupby("JobTitle", dropna=True)["TotalPay"].mean().nlargest(12).sort_values()
                st.bar_chart(top, height=300)
            else:
                st.caption("JobTitle and TotalPay columns are needed for this chart.")
        if "Year" in filtered and not pay.empty:
            st.markdown("#### Average pay by year")
            year_avg = filtered.groupby("Year")["TotalPay"].mean().sort_index()
            st.line_chart(year_avg, height=260)

with tabs[1]:
    st.subheader("Explore the data")
    if df is None:
        st.info("Upload a CSV or ZIP in the sidebar to see the dataset preview and descriptive statistics.")
    else:
        st.write(f"{len(df):,} rows · {len(df.columns):,} columns")
        st.dataframe(df.head(100), width="stretch", hide_index=True)
        with st.expander("Numeric summary"):
            st.dataframe(df.describe(include="number").T, width="stretch")

with tabs[2]:
    st.subheader("Predict total pay")
    st.write("The training notebook defines TotalPay as BasePay + OvertimePay + OtherPay.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        base = c1.number_input("Base pay ($)", min_value=0.0, value=85000.0, step=1000.0)
        overtime = c2.number_input("Overtime pay ($)", min_value=0.0, value=5000.0, step=500.0)
        other = c3.number_input("Other pay ($)", min_value=0.0, value=2500.0, step=500.0)
        predict = st.form_submit_button("Estimate total pay", type="primary")
    if predict:
        estimate = base + overtime + other
        st.success("Estimated total pay")
        st.metric("Total pay", f"${estimate:,.2f}")
        components = pd.Series({"Base pay": base, "Overtime pay": overtime, "Other pay": other})
        st.bar_chart(components, height=280)
    st.caption("This estimate follows the target formula used in the supplied notebook. The Joblib artifact expects 2,125 preprocessed features; its fitted scaler and encoding schema were not saved, so direct model inference from these raw inputs is unavailable.")

if weights_path:
    try:
        with weights_path.open(encoding="utf-8") as f:
            model_weights = json.load(f)
        st.sidebar.caption(f"Model weights available: {len(model_weights.get('coefficients', [])):,} coefficients")
    except (OSError, json.JSONDecodeError, TypeError):
        pass
