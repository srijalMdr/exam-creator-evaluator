"""Streamlit multipage entry: AI Answer Evaluator (student-first)."""

import streamlit as st

from src.ui.evaluation_ui import render_evaluation_app


st.set_page_config(
    page_title="AI Answer Evaluator",
    page_icon="✅",
    layout="wide",
)

st.title("AI Answer Evaluator")
st.write(
    "Register or select a student first, then enter or upload answers for a saved exam, "
    "grade the attempt, review the report, and export results."
)

render_evaluation_app()
