import os
import sys

# quick fix for ModuleNotFoundError when running streamlit from app folder
parent_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_folder not in sys.path:
    sys.path.append(parent_folder)

import streamlit as st
from about import show_about_page
from api import check_model_info, retrain_if_needed, run_retrain
from main_ui import show_dashboard
from tech_stack import show_tech_stack

st.set_page_config(page_title="Weekly Gold Price Forecaster", layout="wide")

# run auto-check only 1 time when session starts
if "retrain_checked" not in st.session_state:
    model_info = check_model_info()
    if model_info["is_stale"] == True:
        with st.spinner("Model is over 30 days old, fetching new data and retraining..."):
            retrain_if_needed()
        st.toast("Model updated with latest data!")
    st.session_state["retrain_checked"] = True


selected_page = st.sidebar.radio("Navigation", ["Forecast Dashboard", "Tech Stack", "About"])

st.sidebar.markdown("---")
st.sidebar.subheader("Model Status")
model_info = check_model_info()
# st.sidebar.write("Debug age:", model_info["age_days"])

if model_info["exists"] == True:
    st.sidebar.write(f"**Last Trained:** {model_info['last_trained']}")
    st.sidebar.write(f"**Next Auto-Retrain:** in {model_info['days_left']} days")
else:
    st.sidebar.warning("No trained model found.")

if st.sidebar.button("Force Retrain Now"):
    with st.spinner("Downloading latest data and retraining..."):
        run_retrain()
    st.sidebar.success("Done! Model retrained.")
    st.rerun()


if selected_page == "Forecast Dashboard":
    show_dashboard()
elif selected_page == "Tech Stack":
    show_tech_stack()
else:
    show_about_page()
