import os
import sys

# Allow importing from the src/ folder in the project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from about import render_about
from api import check_and_retrain_if_stale, get_model_status, retrain_pipeline
from main_ui import render_main_ui
from tech_stack import render_tech_stack

st.set_page_config(page_title="Weekly Gold Price Forecaster", layout="wide")

# Auto-check once per session on startup
if "retrain_checked" not in st.session_state:
    status = get_model_status()
    if status["is_stale"]:
        with st.spinner("Model is over 30 days old. Fetching fresh data and retraining..."):
            check_and_retrain_if_stale()
        st.toast("Model automatically retrained with the latest market data!")
    st.session_state["retrain_checked"] = True

# Sidebar Navigation
page = st.sidebar.radio("Navigation", ["Forecast Dashboard", "Tech Stack", "About"])

# Sidebar Model Health & Manual Retrain
st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
status = get_model_status()

if status["exists"]:
    st.sidebar.write(f"**Last Trained:** {status['last_trained']}")
    st.sidebar.write(f"**Next Auto-Retrain:** in {status['days_left']} days")
else:
    st.sidebar.warning("No trained model found.")

if st.sidebar.button("Force Retrain Now"):
    with st.spinner("Fetching latest data and re-benchmarking models..."):
        retrain_pipeline()
    st.sidebar.success("Model retrained!")
    st.rerun()

# Page Routing
if page == "Forecast Dashboard":
    render_main_ui()
elif page == "Tech Stack":
    render_tech_stack()
else:
    render_about()