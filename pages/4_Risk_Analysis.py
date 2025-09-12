import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.data_manager import DataManager
from utils.risk_analyzer import RiskAnalyzer

st.set_page_config(page_title="Risk Analysis", page_icon="⚠️", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

if 'risk_analyzer' not in st.session_state:
    st.session_state.risk_analyzer = RiskAnalyzer()

st.title("⚠️ Risk Factor Analysis")
st.markdown("Identify key variables affecting contingency requirements and assess project risks.")

# Get historical data
historical_data = st.session_state.data_manager.get_historical_data()

if len(historical_data) == 0:
    st.warning("⚠️ No historical data available for risk analysis. Please add project data first.")
    if st.button("📊 Go to Data Input"):
        st.switch_page("pages/1_Data_Input.py")
    st.stop()

# Tabs for different risk analysis views
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Risk Factors", "📊 Risk Scoring", "🔍 Detailed Analysis", "📈 Risk Trends"])

with tab1:
    st.markdown("### Key Risk Factors Impact Analysis")
    
    # Calculate risk factor impacts
    risk_factors = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk factor correlation with contingency usage
        correlations = []
        for factor in risk_factors:
            corr = historical_data[factor].corr(historical_data['contingency_used_percent'])
            correlations.append({
                'Risk Factor': factor.replace('_', ' ').title(),
                'Correlation': corr,
                'Impact Level': 'High' if abs(corr) > 0.5 else 'Medium' if abs(corr) > 0.3 else 'Low'
            })
        
        corr_df = pd.DataFrame(correlations)
        
        fig_corr = px.bar(
            corr_df,
            x='Risk Factor',
            y='Correlation',
            color='Impact Level',
            title='Risk Factor Correlation with Contingency Usage',
            color_discrete_map={'High': 'red', 'Medium': 'orange', 'Low': 'green'}
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Display correlation table
        st.dataframe(corr_df, use_container_width=True, hide_index=True)
    
    with col2:
        # Risk impact by levels
        risk_impact_data = []
        
        for factor in risk_factors:
            high_risk_avg = historical_data[historical_data[factor] >= 7]['contingency_used_percent'].mean()
            low_risk_avg = historical_data[historical_data[factor] <= 3]['contingency_used_percent'].mean()
            
            risk_impact_data.append({
                'Risk Factor': factor.replace('_', ' ').title(),
                'High Risk (7-10)': high_risk_avg,
                'Low Risk (1-3)': low_risk_avg,
                'Difference': high_risk_avg - low_risk_avg
            })
        
        impact_df = pd.DataFrame(risk_impact_data)
        
        fig_impact = px.bar(
            impact_df,
            x='Risk Factor',
            y='Difference',
            title='Risk Level Impact on Contingency Usage',
            labels={'Difference': 'Difference in Contingency Usage (%)'},
            color='Difference',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_impact, use_container_width=True)
        
        st.dataframe(impact_df, use_container_width=True, hide_index=True)
    
    # Multi-factor risk analysis
    st.markdown("### Multi-Factor Risk Analysis")
    
    # Create combined risk scores
    historical_data['combined_risk_score'] = (
        historical_data['weather_risk'] + 
        historical_data['complexity_risk'] + 
        historical_data['client_changes'] + 
        historical_data['supplier_risk']
    ) / 4
    
    # Risk level categories
    historical_data['risk_category'] = pd.cut(
        historical_data['combined_risk_score'],
        bins=[0, 3, 6, 8, 10],
        labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
    )
    
    # Box plot showing contingency usage by risk category
    fig_box = px.box(
        historical_data,
        x='risk_category',
        y='contingency_used_percent',
        title='Contingency Usage Distribution by Risk Category',
        labels={'contingency_used_percent': 'Contingency Used (%)'}
    )
    st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.markdown("### Project Risk Scoring")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### Calculate Risk Score for New Project")
        
        with st.form("risk_scoring_form"):
            st.markdown("**Risk Assessment (1-10 scale)**")
            weather_risk = st.slider("Weather Risk", 1, 10, 5, help="Consider seasonal weather patterns, climate risks")
            complexity_risk = st.slider("Technical Complexity", 1, 10, 5, help="Design complexity, technical challenges")
            client_changes = st.slider("Client Change Frequency", 1, 10, 5, help="Expected frequency of client changes")
            supplier_risk = st.slider("Supplier Risk", 1, 10, 5, help="Supplier reliability and availability")
            
            st.markdown("**Project Characteristics**")
            project_type = st.selectbox("Project Type", [
                "Commercial", "Residential", "Infrastructure", "Industrial",
                "Healthcare", "Educational", "Mixed-use", "Other"
            ])
            project_size = st.selectbox("Project Size", ["Small (<$1M)", "Medium ($1M-$10M)", "Large (>$10M)"])
            timeline_pressure = st.slider("Timeline Pressure", 1, 10, 5, help="How tight is the schedule?")
            
            calculate_risk = st.form_submit_button("Calculate Risk Score", use_container_width=True)
    
    with col2:
        st.markdown("#### Risk Score Results")
        
        if calculate_risk:
            # Calculate composite risk score
            risk_scores = {
                'weather_risk': weather_risk,
                'complexity_risk': complexity_risk,
                'client_changes': client_changes,
                'supplier_risk': supplier_risk,
                'timeline_pressure': timeline_pressure
            }
            
            overall_risk = np.mean(list(risk_scores.values()))
            
            # Determine risk level and color
            if overall_risk >= 8:
                risk_level = "Very High"
                risk_color = "red"
            elif overall_risk >= 6:
                risk_level = "High"
                risk_color = "orange"
            elif overall_risk >= 4:
                risk_level = "Medium"
                risk_color = "yellow"
            else:
                risk_level = "Low"
                risk_color = "green"
            
            # Display risk score
            st.metric(
                label="Overall Risk Score",
                value=f"{overall_risk:.1f}/10",
                delta=risk_level
            )
            
            # Risk gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = overall_risk,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Risk Level"},
                gauge = {
                    'axis': {'range': [None, 10]},
                    'bar': {'color': risk_color},
                    'steps': [
                        {'range': [0, 3], 'color': "lightgray"},
                        {'range': [3, 6], 'color': "lightblue"},
                        {'range': [6, 8], 'color': "lightyellow"},
                        {'range': [8, 10], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 8
                    }
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Individual risk factor breakdown
            st.markdown("#### Risk Factor Breakdown")
            factor_names = [name.replace('_', ' ').title() for name in risk_scores.keys()]
            fig_radar = go.Figure()
            
            fig_radar.add_trace(go.Scatterpolar(
                r=list(risk_scores.values()),
                theta=factor_names,
                fill='toself',
                name='Risk Profile'
            ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 10]
                    )),
                showlegend=False,
                title="Risk Profile Radar Chart"
            )
            st.plotly_chart(fig_radar, use_container_width=True)
            
            # Predicted contingency usage based on risk
            similar_projects = historical_data[
                (abs(historical_data['combined_risk_score'] - overall_risk) <= 1)
            ]
            
            if len(similar_projects) > 0:
                avg_contingency = similar_projects['contingency_used_percent'].mean()
                st.metric(
                    label="Expected Contingency Usage",
                    value=f"{avg_contingency:.1f}%",
                    delta=f"Based on {len(similar_projects)} similar projects"
                )
            else:
                st.info("No similar risk profile projects found in historical data.")

with tab3:
    st.markdown("### Detailed Risk Analysis by Project Characteristics")
    
    # Risk analysis by project type
    st.markdown("#### Risk Analysis by Project Type")
    
    type_risk_analysis = historical_data.groupby('project_type').agg({
        'contingency_used_percent': ['mean', 'std', 'count'],
        'weather_risk': 'mean',
        'complexity_risk': 'mean',
        'client_changes': 'mean',
        'supplier_risk': 'mean'
    }).round(2)
    
    type_risk_analysis.columns = [
        'Avg Contingency (%)', 'Std Dev (%)', 'Project Count',
        'Avg Weather Risk', 'Avg Complexity Risk', 'Avg Client Changes', 'Avg Supplier Risk'
    ]
    
    st.dataframe(type_risk_analysis, use_container_width=True)
    
    # Heatmap of risk factors by project type
    risk_by_type = historical_data.groupby('project_type')[risk_factors].mean()
    
    fig_heatmap = px.imshow(
        risk_by_type.T,
        title='Average Risk Factors by Project Type',
        labels=dict(x="Project Type", y="Risk Factor"),
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Budget vs Risk analysis
    st.markdown("#### Budget Impact on Risk Factors")
    
    # Create budget categories
    historical_data['budget_category'] = pd.cut(
        historical_data['total_budget'],
        bins=3,
        labels=['Small Budget', 'Medium Budget', 'Large Budget']
    )
    
    budget_risk_analysis = historical_data.groupby('budget_category').agg({
        'contingency_used_percent': 'mean',
        'weather_risk': 'mean',
        'complexity_risk': 'mean',
        'client_changes': 'mean',
        'supplier_risk': 'mean'
    }).round(2)
    
    fig_budget_risk = px.bar(
        budget_risk_analysis.reset_index(),
        x='budget_category',
        y=['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk'],
        title='Average Risk Factors by Budget Category',
        barmode='group'
    )
    st.plotly_chart(fig_budget_risk, use_container_width=True)

with tab4:
    st.markdown("### Risk Trends and Patterns")
    
    # Time-based risk analysis if date data available
    if 'created_date' in historical_data.columns:
        historical_data['year_month'] = pd.to_datetime(historical_data['created_date']).dt.to_period('M')
        
        monthly_trends = historical_data.groupby('year_month').agg({
            'contingency_used_percent': 'mean',
            'weather_risk': 'mean',
            'complexity_risk': 'mean',
            'client_changes': 'mean',
            'supplier_risk': 'mean'
        }).reset_index()
        
        monthly_trends['year_month'] = monthly_trends['year_month'].astype(str)
        
        # Trend lines
        fig_trends = px.line(
            monthly_trends,
            x='year_month',
            y=['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk'],
            title='Risk Factor Trends Over Time',
            labels={'value': 'Average Risk Score', 'year_month': 'Month'}
        )
        st.plotly_chart(fig_trends, use_container_width=True)
    
    # Risk factor distribution analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution of risk scores
        fig_dist = px.histogram(
            historical_data,
            x='combined_risk_score',
            nbins=20,
            title='Distribution of Combined Risk Scores',
            labels={'combined_risk_score': 'Combined Risk Score', 'count': 'Number of Projects'}
        )
        st.plotly_chart(fig_dist, use_container_width=True)
    
    with col2:
        # Risk vs actual outcome scatter
        fig_outcome = px.scatter(
            historical_data,
            x='combined_risk_score',
            y='contingency_used_percent',
            color='project_type',
            title='Risk Score vs Actual Contingency Usage',
            labels={
                'combined_risk_score': 'Combined Risk Score',
                'contingency_used_percent': 'Contingency Used (%)'
            }
        )
        st.plotly_chart(fig_outcome, use_container_width=True)
    
    # Risk prediction accuracy analysis
    st.markdown("#### Risk Prediction Performance")
    
    # Calculate risk-based predictions vs actuals
    risk_predictions = []
    for _, row in historical_data.iterrows():
        risk_level = row['combined_risk_score']
        if risk_level >= 8:
            predicted = 60  # High risk projects expected to use 60% contingency
        elif risk_level >= 6:
            predicted = 40  # Medium risk projects expected to use 40%
        elif risk_level >= 4:
            predicted = 25  # Low-medium risk projects expected to use 25%
        else:
            predicted = 15  # Low risk projects expected to use 15%
        
        risk_predictions.append({
            'actual': row['contingency_used_percent'],
            'predicted': predicted,
            'error': abs(row['contingency_used_percent'] - predicted),
            'risk_score': risk_level
        })
    
    pred_df = pd.DataFrame(risk_predictions)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        mae = pred_df['error'].mean()
        st.metric("Mean Absolute Error", f"{mae:.1f}%")
    with col2:
        accuracy_15 = len(pred_df[pred_df['error'] <= 15]) / len(pred_df) * 100
        st.metric("Predictions within 15%", f"{accuracy_15:.1f}%")
    with col3:
        rmse = np.sqrt((pred_df['error'] ** 2).mean())
        st.metric("RMSE", f"{rmse:.1f}%")
    
    # Prediction accuracy scatter
    fig_acc = px.scatter(
        pred_df,
        x='actual',
        y='predicted',
        color='risk_score',
        title='Risk-Based Prediction Accuracy',
        labels={'actual': 'Actual Contingency (%)', 'predicted': 'Predicted Contingency (%)'}
    )
    
    # Add perfect prediction line
    fig_acc.add_trace(go.Scatter(
        x=[pred_df['actual'].min(), pred_df['actual'].max()],
        y=[pred_df['actual'].min(), pred_df['actual'].max()],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    st.plotly_chart(fig_acc, use_container_width=True)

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
    if st.button("🎛️ Scenario Modeling"):
        st.switch_page("pages/5_Scenario_Modeling.py")
