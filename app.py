"""SentiScope: bilingual product-review sentiment analysis."""
from __future__ import annotations

import streamlit as st

from core.models import available_models
from core.ui import apply_global_styles, render_sidebar

st.set_page_config(page_title="SentiScope · Review intelligence", layout="wide", initial_sidebar_state="auto")
apply_global_styles()
if "history" not in st.session_state:
    st.session_state.history = []
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "dataset_result" not in st.session_state:
    st.session_state.dataset_result = None

render_sidebar()

st.markdown("<div class='ss-eyebrow'>REVIEW INTELLIGENCE · ENGLISH + ARABIC</div>", unsafe_allow_html=True)
st.title("SentiScope")
st.markdown("Understand what customers really think — across languages, models, and thousands of reviews.")
st.divider()
cols = st.columns(3, gap="medium")
for col, label, title, description, page in [
    (cols[0], "SINGLE", "Analyze a review", "Read the sentiment and confidence behind one customer review.", "pages/1_Analyze.py"),
    (cols[1], "BATCH", "Explore a dataset", "Turn a file of reviews into a filterable sentiment dashboard.", "pages/2_Dataset.py"),
    (cols[2], "COMPARE", "Compare models", "See where models agree — and where their predictions diverge.", "pages/3_Compare.py"),
]:
    with col:
        st.markdown(f"<div class='ss-card'><div class='ss-card-index'>{label}</div><h3>{title}</h3><p>{description}</p></div>", unsafe_allow_html=True)
        st.page_link(page, label=f"Open {title.lower()}")
st.markdown("<div class='ss-home-note'><strong>Start with a single review</strong><span>Open any workspace from a card above or use the sidebar navigation.</span></div>", unsafe_allow_html=True)
st.caption(f"{len(available_models())} model options · Arabic-aware · Demo mode ready")
