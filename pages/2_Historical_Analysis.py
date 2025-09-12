import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.data_manager import DataManager
from utils.visualizations import create_trend_analysis, create_correlation_matrix, create_distribution_charts

st.set_page_config(page_title="Historical Analysis", page_icon="📈", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

st.title("📈 Historical Contingency Data Analysis")
st.markdown("Statistical summaries and trend visualization of historical project data.")

# Get data
data = st.session_state.data_manager.get_historical_data()

if len(data) == 0:
    st.warning("⚠️ No historical data available. Please add project data first.")
    if st.button("📊 Go to Data Input"):
        st.switch_page("pages/1_Data_Input.py")
    st.stop()

# Sidebar filters
st.sidebar.markdown("### Filters")
project_types = st.sidebar.multiselect("Project Types", data['project_type'].unique(), default=data['project_type'].unique())
project_statuses = st.sidebar.multiselect("Project Status", data['project_status'].unique(), default=data['project_status'].unique())

# Budget range filter
min_budget = max(0.1, float(data['total_budget'].min()/1000000))
max_budget = max(min_budget + 0.1, float(data['total_budget'].max()/1000000))
budget_range = st.sidebar.slider(
    "Total Budget Range ($M)",
    min_value=min_budget,
    max_value=max_budget,
    value=(min_budget, max_budget),
    step=0.1
)

# Filter data
filtered_data = data[
    (data['project_type'].isin(project_types)) &
    (data['project_status'].isin(project_statuses)) &
    (data['total_budget'] >= budget_range[0] * 1000000) &
    (data['total_budget'] <= budget_range[1] * 1000000)
]

if len(filtered_data) == 0:
    st.error("No data matches the selected filters. Please adjust your filters.")
    st.stop()

# Main analysis sections
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trends", "🔗 Correlations", "📋 Statistical Summary"])

with tab1:
    st.markdown("### Key Metrics Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_contingency = filtered_data['contingency_used_percent'].mean()
        st.metric("Average Contingency Used", f"{avg_contingency:.1f}%")
    
    with col2:
        median_contingency = filtered_data['contingency_used_percent'].median()
        st.metric("Median Contingency Used", f"{median_contingency:.1f}%")
    
    with col3:
        std_contingency = filtered_data['contingency_used_percent'].std()
        st.metric("Standard Deviation", f"{std_contingency:.1f}%")
    
    with col4:
        max_contingency = filtered_data['contingency_used_percent'].max()
        st.metric("Maximum Used", f"{max_contingency:.1f}%")
    
    # Distribution charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Contingency usage distribution
        fig_hist = px.histogram(
            filtered_data, 
            x='contingency_used_percent',
            nbins=20,
            title='Distribution of Contingency Usage (%)',
            labels={'contingency_used_percent': 'Contingency Used (%)', 'count': 'Number of Projects'}
        )
        fig_hist.add_vline(x=avg_contingency, line_dash="dash", line_color="red", 
                          annotation_text=f"Mean: {avg_contingency:.1f}%")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        # Project type breakdown
        type_counts = filtered_data['project_type'].value_counts()
        fig_pie = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title='Project Types Distribution'
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Budget vs Contingency scatter
    fig_scatter = px.scatter(
        filtered_data,
        x='total_budget',
        y='contingency_used_percent',
        color='project_type',
        size='team_size',
        hover_data=['project_name', 'planned_duration'],
        title='Total Budget vs Contingency Usage',
        labels={
            'total_budget': 'Total Budget ($)',
            'contingency_used_percent': 'Contingency Used (%)'
        }
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.markdown("### Trend Analysis")
    
    # Time series analysis if we have date data
    if 'created_date' in filtered_data.columns:
        filtered_data['month'] = pd.to_datetime(filtered_data['created_date']).dt.to_period('M')
        monthly_avg = filtered_data.groupby('month')['contingency_used_percent'].mean().reset_index()
        monthly_avg['month'] = monthly_avg['month'].astype(str)
        
        fig_trend = px.line(
            monthly_avg,
            x='month',
            y='contingency_used_percent',
            title='Average Contingency Usage Trend Over Time',
            labels={'contingency_used_percent': 'Average Contingency Used (%)'}
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    
    # Trends by project characteristics
    col1, col2 = st.columns(2)
    
    with col1:
        # By project type
        type_avg = filtered_data.groupby('project_type')['contingency_used_percent'].agg(['mean', 'std']).reset_index()
        fig_type = px.bar(
            type_avg,
            x='project_type',
            y='mean',
            error_y='std',
            title='Average Contingency Usage by Project Type',
            labels={'mean': 'Average Contingency Used (%)'}
        )
        st.plotly_chart(fig_type, use_container_width=True)
    
    with col2:
        # By team size ranges
        filtered_data['team_size_range'] = pd.cut(
            filtered_data['team_size'],
            bins=[0, 5, 10, 20, float('inf')],
            labels=['1-5', '6-10', '11-20', '20+']
        )
        team_avg = filtered_data.groupby('team_size_range')['contingency_used_percent'].mean().reset_index()
        fig_team = px.bar(
            team_avg,
            x='team_size_range',
            y='contingency_used_percent',
            title='Average Contingency Usage by Team Size',
            labels={'contingency_used_percent': 'Average Contingency Used (%)'}
        )
        st.plotly_chart(fig_team, use_container_width=True)

with tab3:
    st.markdown("### Correlation Analysis")
    
    # Select numeric columns for correlation
    numeric_cols = [
        'total_budget', 'contingency_budget', 'contingency_used_percent',
        'planned_duration', 'actual_duration', 'team_size',
        'weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk'
    ]
    
    # Create correlation matrix
    corr_data = filtered_data[numeric_cols].corr()
    
    fig_corr = px.imshow(
        corr_data,
        title='Correlation Matrix of Project Variables',
        color_continuous_scale='RdBu_r',
        aspect='auto'
    )
    fig_corr.update_layout(height=600)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Key correlations with contingency usage
    st.markdown("### Key Correlations with Contingency Usage")
    contingency_corrs = corr_data['contingency_used_percent'].abs().sort_values(ascending=False)[1:]  # Exclude self-correlation
    
    for var, corr_val in contingency_corrs.head(5).items():
        direction = "Positive" if corr_data['contingency_used_percent'][var] > 0 else "Negative"
        st.metric(
            label=var.replace('_', ' ').title(),
            value=f"{corr_val:.3f}",
            delta=direction
        )

with tab4:
    st.markdown("### Statistical Summary")
    
    # Descriptive statistics
    st.markdown("#### Descriptive Statistics")
    desc_stats = filtered_data[numeric_cols].describe()
    st.dataframe(desc_stats, use_container_width=True)
    
    # Risk factor analysis
    st.markdown("#### Risk Factor Analysis")
    risk_cols = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Average risk scores
        risk_avg = filtered_data[risk_cols].mean()
        fig_risk = px.bar(
            x=risk_avg.index,
            y=risk_avg.values,
            title='Average Risk Scores',
            labels={'x': 'Risk Factor', 'y': 'Average Score (1-10)'}
        )
        st.plotly_chart(fig_risk, use_container_width=True)
    
    with col2:
        # Risk vs contingency usage
        risk_impact = {}
        for risk in risk_cols:
            high_risk = filtered_data[filtered_data[risk] >= 7]['contingency_used_percent'].mean()
            low_risk = filtered_data[filtered_data[risk] <= 4]['contingency_used_percent'].mean()
            risk_impact[risk] = high_risk - low_risk
        
        fig_impact = px.bar(
            x=list(risk_impact.keys()),
            y=list(risk_impact.values()),
            title='Risk Impact on Contingency Usage',
            labels={'x': 'Risk Factor', 'y': 'Difference in Contingency Usage (%)'}
        )
        st.plotly_chart(fig_impact, use_container_width=True)
    
    # Project performance metrics
    st.markdown("#### Project Performance Metrics")
    
    perf_metrics = pd.DataFrame({
        'Metric': [
            'On-time completion rate',
            'Budget overrun rate',
            'Average schedule overrun',
            'Projects using >50% contingency',
            'Projects using <10% contingency'
        ],
        'Value': [
            f"{len(filtered_data[filtered_data['actual_duration'] <= filtered_data['planned_duration']]) / len(filtered_data) * 100:.1f}%",
            f"{len(filtered_data[filtered_data['actual_duration'] > filtered_data['planned_duration']]) / len(filtered_data) * 100:.1f}%",
            f"{(filtered_data['actual_duration'] - filtered_data['planned_duration']).mean():.1f} months",
            f"{len(filtered_data[filtered_data['contingency_used_percent'] > 50]) / len(filtered_data) * 100:.1f}%",
            f"{len(filtered_data[filtered_data['contingency_used_percent'] < 10]) / len(filtered_data) * 100:.1f}%"
        ]
    })
    st.dataframe(perf_metrics, use_container_width=True, hide_index=True)

# Navigation
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🏠 Back to Home"):
        st.switch_page("app.py")
with col2:
    if st.button("🤖 AI Predictions"):
        st.switch_page("pages/3_AI_Predictions.py")
with col3:
    if st.button("⚠️ Risk Analysis"):
        st.switch_page("pages/4_Risk_Analysis.py")
