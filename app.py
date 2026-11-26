from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Salary Dashboard", page_icon="💼", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA_CANDIDATES = [ROOT / "Salaries.csv", ROOT / "Salaries.csv.zip"]
MODEL_CANDIDATES = [ROOT / "salary_prediction_model (1).joblib", ROOT / "salary_prediction_model.joblib"]

st.markdown("""
<style>
.block-container {max-width: 1400px; padding-top: 1.7rem; padding-bottom: 3rem;}
.hero {padding: 1.5rem 1.8rem; border-radius: 14px; background: linear-gradient(110deg,#102a43,#24627a); color: white; margin-bottom: 1.25rem;}
.hero p {color: #dbe8ef; margin: 0;}
[data-testid="stMetric"] {background: #f6f8fa; border: 1px solid #e6ebf0; padding: 12px 16px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Salary Dashboard</h1><p>Explore compensation patterns and estimate total pay.</p></div>', unsafe_allow_html=True)


def load_csv(source):
    if isinstance(source, Path):
        return pd.read_csv(source, compression="zip" if source.suffix.lower() == ".zip" else "infer", low_memory=False)
    content = source.getvalue()
    return pd.read_csv(BytesIO(content), compression="zip" if source.name.lower().endswith(".zip") else "infer", low_memory=False)


def prepare(frame):
    frame = frame.copy()
    for column in ("TotalPay", "BasePay", "OvertimePay", "OtherPay", "Benefits", "Year"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column].astype(str).str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="coerce")
    if "TotalPay" not in frame and {"BasePay", "OvertimePay", "OtherPay"}.issubset(frame.columns):
        frame["TotalPay"] = frame[["BasePay", "OvertimePay", "OtherPay"]].fillna(0).sum(axis=1)
    return frame


with st.sidebar:
    st.header("Data and filters")
    local_data = next((path for path in DATA_CANDIDATES if path.is_file()), None)
    upload = st.file_uploader("Upload salary data (CSV or ZIP)", type=["csv", "zip"])
    model_file = next((path for path in MODEL_CANDIDATES if path.is_file()), None)
    st.caption(f"Saved Joblib model: {'found' if model_file else 'not found'}")
    if not local_data and not upload:
        st.info("Add Salaries.csv(.zip) beside app.py or upload it here.")

source = upload if upload is not None else local_data
data = None
if source is not None:
    try:
        data = prepare(load_csv(source))
    except Exception as error:
        st.error(f"Could not read this dataset: {error}")

if data is None:
    st.info("Upload the dataset to view salary KPIs, charts, filters, and predictions.")
else:
    filtered = data.copy()
    with st.sidebar:
        if "Year" in filtered and filtered["Year"].notna().any():
            years = sorted(filtered["Year"].dropna().unique().tolist())
            chosen_years = st.multiselect("Year", years, default=years)
            filtered = filtered[filtered["Year"].isin(chosen_years)]
        for column in ("Agency", "JobTitle", "Status"):
            if column in filtered and filtered[column].notna().any():
                choices = sorted(filtered[column].dropna().astype(str).unique().tolist())
                chosen = st.selectbox(column, ["All", *choices])
                if chosen != "All":
                    filtered = filtered[filtered[column].astype(str) == chosen]

    pay = filtered["TotalPay"].dropna() if "TotalPay" in filtered else pd.Series(dtype=float)
    kpis = st.columns(4)
    kpis[0].metric("Employees", f"{len(filtered):,}")
    kpis[1].metric("Average salary", f"${pay.mean():,.0f}" if not pay.empty else "—")
    kpis[2].metric("Median salary", f"${pay.median():,.0f}" if not pay.empty else "—")
    kpis[3].metric("Highest salary", f"${pay.max():,.0f}" if not pay.empty else "—")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Salary distribution")
        if not pay.empty:
            bins = pd.cut(pay, bins=20).value_counts().sort_index()
            bins.index = bins.index.astype(str)
            st.bar_chart(bins.rename("Employees"), height=320)
        else:
            st.caption("No usable TotalPay values in the current selection.")
    with chart_right:
        st.subheader("Top job titles by average salary")
        if "JobTitle" in filtered and not pay.empty:
            top = filtered.groupby("JobTitle", dropna=True)["TotalPay"].mean().nlargest(12).sort_values()
            st.bar_chart(top, height=320)
        else:
            st.caption("JobTitle and TotalPay columns are needed for this chart.")
    if "Year" in filtered and not pay.empty:
        st.subheader("Average salary by year")
        st.line_chart(filtered.groupby("Year")["TotalPay"].mean().sort_index(), height=260)

    with st.expander("Explore dataset"):
        st.caption(f"{len(data):,} rows · {len(data.columns):,} columns")
        st.dataframe(data.head(100), use_container_width=True, hide_index=True)
        st.dataframe(data.describe(include="number").T, use_container_width=True)

    st.subheader("Estimate total pay")
    st.caption("The supplied notebook defines TotalPay as BasePay + OvertimePay + OtherPay. Its Joblib artifact was trained on a separately encoded and scaled 2,125-column matrix; the fitted scaler and category mapping were not saved, so this form uses the notebook's explicit target formula.")
    with st.form("predict_salary"):
        c1, c2, c3 = st.columns(3)
        base = c1.number_input("Base pay ($)", min_value=0.0, value=85000.0, step=1000.0)
        overtime = c2.number_input("Overtime pay ($)", min_value=0.0, value=5000.0, step=500.0)
        other = c3.number_input("Other pay ($)", min_value=0.0, value=2500.0, step=500.0)
        submitted = st.form_submit_button("Estimate total pay", type="primary")
    if submitted:
        estimate = base + overtime + other
        st.metric("Estimated total pay", f"${estimate:,.2f}")
        st.bar_chart(pd.Series({"Base pay": base, "Overtime pay": overtime, "Other pay": other}), height=240)
