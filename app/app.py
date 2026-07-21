"""
Streamlit app: browse a subject's immune cell population trends over time,
and get a live treatment-response prediction from the trained sklearn model.

Run: streamlit run app/app.py
(run db/load_to_db.py and src/train_sklearn.py first so the DB and model exist)
"""
from pathlib import Path
import sqlite3
import pandas as pd
import joblib
import streamlit as st

ROOT = Path(__file__).parent.parent
DB_PATH = ROOT / "cell_count.db"
MODEL_PATH = ROOT / "sklearn_model.joblib"
CELL_COLUMNS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]

st.set_page_config(page_title="Cell Count Explorer", layout="wide")
st.title("Immune Cell Count Explorer")


@st.cache_resource
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


@st.cache_resource
def get_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def main():
    if not DB_PATH.exists():
        st.error("Database not found. Run `python db/load_to_db.py` first.")
        return

    conn = get_connection()
    model = get_model()

    subjects = pd.read_sql("SELECT * FROM subjects ORDER BY subject", conn)

    with st.sidebar:
        st.header("Filters")
        condition = st.selectbox("Condition", ["all"] + sorted(subjects["condition"].unique()))
        filtered = subjects if condition == "all" else subjects[subjects["condition"] == condition]
        subject_id = st.selectbox("Subject", filtered["subject"].tolist())

    subject_row = subjects[subjects["subject"] == subject_id].iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Condition", subject_row["condition"])
    col2.metric("Age", int(subject_row["age"]))
    col3.metric("Sex", subject_row["sex"])
    col4.metric("Treatment", subject_row["treatment"])

    samples = pd.read_sql(
        "SELECT * FROM samples WHERE subject = ? ORDER BY time_from_treatment_start",
        conn,
        params=(subject_id,),
    )

    st.subheader("Cell population trend over time")
    if samples.empty:
        st.info("No samples for this subject.")
    else:
        chart_df = samples.set_index("time_from_treatment_start")[CELL_COLUMNS]
        st.line_chart(chart_df)

        st.subheader("Raw samples")
        st.dataframe(samples, use_container_width=True)

        if model is not None and samples["response"].notna().any():
            st.subheader("Model prediction")
            latest = samples.iloc[-1]
            X = latest[CELL_COLUMNS].to_frame().T
            proba = model.predict_proba(X)[0, 1]
            st.write(f"Predicted probability of response (`yes`): **{proba:.2%}**")
            if pd.notna(latest["response"]):
                st.caption(f"Actual recorded response: {latest['response']}")


if __name__ == "__main__":
    main()
