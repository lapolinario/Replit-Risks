import streamlit as st
import pandas as pd
import numpy as np
from utils.data_manager import DataManager
from utils.visualizations import create_summary_charts

# Configure page
st.set_page_config(
    page_title="Construction Contingency Predictor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

# Main page header
st.title("🏗️ Construction Contingency Predictor")
st.markdown("---")

# Introduction
st.markdown("""
## Welcome to the Construction Contingency Predictor

This application uses AI-powered predictive analysis to forecast contingency usage return in construction projects.

### Key Features:
- **Data Input Interface**: Enter project parameters and historical data
- **Historical Analysis**: Analyze trends and patterns in contingency usage
- **AI Predictions**: Generate forecasts using Gemini AI
- **Risk Factor Analysis**: Identify key variables affecting contingency requirements
- **Scenario Modeling**: Test different project parameters and their impact

### Navigation:
Use the sidebar to navigate between different sections of the application.
""")

# Quick overview section
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Projects Analyzed",
        value=len(st.session_state.data_manager.get_historical_data()),
        delta="Active projects in system"
    )

with col2:
    if len(st.session_state.data_manager.get_historical_data()) > 0:
        avg_contingency = st.session_state.data_manager.get_historical_data()['contingency_used_percent'].mean()
        st.metric(
            label="Average Contingency Used",
            value=f"{avg_contingency:.1f}%",
            delta="Historical average"
        )
    else:
        st.metric(
            label="Average Contingency Used",
            value="No data",
            delta="Add data to see metrics"
        )

with col3:
    st.metric(
        label="Prediction Models",
        value="Gemini AI",
        delta="Advanced ML prediction"
    )

# Quick actions
st.markdown("### Quick Actions")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📊 Start Data Input", use_container_width=True):
        st.switch_page("pages/1_Data_Input.py")

with col2:
    if st.button("🤖 Generate Predictions", use_container_width=True):
        st.switch_page("pages/3_AI_Predictions.py")

with col3:
    if st.button("📈 View Analytics", use_container_width=True):
        st.switch_page("pages/2_Historical_Analysis.py")

# Display summary charts if data exists
if len(st.session_state.data_manager.get_historical_data()) > 0:
    st.markdown("### Data Overview")
    fig = create_summary_charts(st.session_state.data_manager.get_historical_data())
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("📝 Add project data using the Data Input page to see overview charts and analytics.")

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit and powered by Gemini AI*")
