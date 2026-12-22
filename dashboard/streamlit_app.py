"""EvalOps Streamlit dashboard."""

import sqlite3

import pandas as pd
import streamlit as st

st.set_page_config(page_title="EvalOps", layout="wide")


def load_runs(path: str) -> pd.DataFrame:
    try:
        with sqlite3.connect(path) as connection:
            return pd.read_sql_query(
                "SELECT id, experiment, git_commit, dataset_version, created_at FROM runs",
                connection,
            )
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame(
            columns=["id", "experiment", "git_commit", "dataset_version", "created_at"]
        )


st.title("EvalOps")
db_path = st.sidebar.text_input("SQLite database", "evals.db")
runs = load_runs(db_path)
st.subheader("Runs")
st.dataframe(runs, use_container_width=True)
