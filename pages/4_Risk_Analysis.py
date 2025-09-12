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

# Calculate risk metrics from detailed risk register data
risk_analysis_results = st.session_state.risk_analyzer.analyze_risk_correlations(historical_data)

# Tabs for different risk analysis views
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Risk Register Analysis", "📊 Risk Categories", "🔍 Detailed Analysis", "📈 Risk Trends"])

with tab1:
    st.markdown("### Risk Register Impact Analysis")
    
    if not risk_analysis_results:
        st.warning("⚠️ No risk register data found in historical projects. Risk analysis requires detailed risk register entries.")
        st.info("💡 Add projects with detailed risk registers in the Data Input page to enable comprehensive risk analysis.")
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Risk Metric Correlations with Contingency Usage")
            
            # Display correlation analysis
            correlations = risk_analysis_results.get('metric_correlations', {})
            if correlations:
                corr_data = []
                for metric, corr in correlations.items():
                    display_name = metric.replace('_', ' ').title()
                    corr_data.append({
                        'Risk Metric': display_name,
                        'Correlation': corr,
                        'Impact Level': 'High' if abs(corr) > 0.5 else 'Medium' if abs(corr) > 0.3 else 'Low'
                    })
                
                corr_df = pd.DataFrame(corr_data)
                
                fig_corr = px.bar(
                    corr_df,
                    x='Risk Metric',
                    y='Correlation',
                    color='Impact Level',
                    title='Risk Metrics Correlation with Contingency Usage',
                    color_discrete_map={'High': 'red', 'Medium': 'orange', 'Low': 'green'}
                )
                fig_corr.update_xaxes(tickangle=45)
                st.plotly_chart(fig_corr, use_container_width=True)
                
                st.dataframe(corr_df, use_container_width=True, hide_index=True)
            else:
                st.info("No correlation data available.")
        
        with col2:
            st.markdown("#### Risk Summary Statistics")
            
            # Calculate project-level risk metrics
            project_metrics = []
            for _, project in historical_data.iterrows():
                metrics = st.session_state.risk_analyzer.calculate_composite_risk_score(project.to_dict())
                metrics['project_name'] = project.get('project_name', 'Unknown')
                metrics['contingency_used_percent'] = project.get('contingency_used_percent', 0)
                project_metrics.append(metrics)
            
            metrics_df = pd.DataFrame(project_metrics)
            
            if len(metrics_df) > 0:
                # Summary statistics
                col2a, col2b = st.columns(2)
                with col2a:
                    st.metric("Average Risk Score", f"{metrics_df['composite_risk_score'].mean():.1f}/10")
                    st.metric("High Risk Projects", f"{len(metrics_df[metrics_df['composite_risk_score'] >= 7])}")
                with col2b:
                    st.metric("Total Cost Exposure", f"${metrics_df['total_cost_exposure'].sum():,.0f}")
                    st.metric("Average Open Risks", f"{metrics_df['open_risk_count'].mean():.1f}")
                
                # Risk score distribution
                fig_dist = px.histogram(
                    metrics_df,
                    x='composite_risk_score',
                    nbins=10,
                    title='Distribution of Composite Risk Scores',
                    labels={'composite_risk_score': 'Composite Risk Score (1-10)', 'count': 'Number of Projects'}
                )
                st.plotly_chart(fig_dist, use_container_width=True)
    
    # Risk Level Categories Analysis
    if risk_analysis_results:
        st.markdown("### Risk Level Impact Analysis")
        
        # Create risk categories based on composite scores
        if len(metrics_df) > 0:
            metrics_df['risk_category'] = pd.cut(
                metrics_df['composite_risk_score'],
                bins=[0, 3, 6, 8, 10],
                labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']
            )
            
            # Box plot showing contingency usage by risk category
            fig_box = px.box(
                metrics_df,
                x='risk_category',
                y='contingency_used_percent',
                title='Contingency Usage Distribution by Risk Category',
                labels={'contingency_used_percent': 'Contingency Used (%)'}
            )
            st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.markdown("### Risk Category Analysis")
    
    if not risk_analysis_results or 'category_analysis' not in risk_analysis_results:
        st.warning("⚠️ No risk category data available. Add projects with detailed risk registers to enable category analysis.")
    else:
        category_analysis = risk_analysis_results['category_analysis']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Risk Distribution by Category")
            
            # Create category distribution data
            category_data = []
            total_risks = sum(category_analysis.values())
            
            for category, count in category_analysis.items():
                percentage = (count / total_risks * 100) if total_risks > 0 else 0
                category_data.append({
                    'Category': category,
                    'Count': count,
                    'Percentage': percentage
                })
            
            category_df = pd.DataFrame(category_data)
            
            # Pie chart of risk categories
            fig_pie = px.pie(
                category_df,
                values='Count',
                names='Category',
                title='Risk Distribution by Category'
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Category table
            st.dataframe(category_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("#### Cost and Schedule Exposure by Category")
            
            # Calculate exposure by category
            exposure_data = []
            for _, project in historical_data.iterrows():
                project_risks = project.get('project_risks', [])
                if isinstance(project_risks, list):
                    for risk in project_risks:
                        if isinstance(risk, dict) and risk.get('risk_status') == 'Open':
                            exposure_data.append({
                                'Category': risk.get('risk_category', 'Other'),
                                'Cost_Exposure': risk.get('cost_exposure', 0),
                                'Schedule_Exposure': risk.get('schedule_exposure', 0),
                                'Risk_Score': risk.get('probability_score', 3) * risk.get('impact_score', 3)
                            })
            
            if exposure_data:
                exposure_df = pd.DataFrame(exposure_data)
                
                # Cost exposure by category
                cost_by_category = exposure_df.groupby('Category')['Cost_Exposure'].sum().reset_index()
                fig_cost = px.bar(
                    cost_by_category,
                    x='Category',
                    y='Cost_Exposure',
                    title='Total Cost Exposure by Risk Category',
                    labels={'Cost_Exposure': 'Cost Exposure ($)'}
                )
                fig_cost.update_xaxes(tickangle=45)
                st.plotly_chart(fig_cost, use_container_width=True)
                
                # Schedule exposure by category
                schedule_by_category = exposure_df.groupby('Category')['Schedule_Exposure'].sum().reset_index()
                fig_schedule = px.bar(
                    schedule_by_category,
                    x='Category',
                    y='Schedule_Exposure',
                    title='Total Schedule Exposure by Risk Category',
                    labels={'Schedule_Exposure': 'Schedule Exposure (days)'}
                )
                fig_schedule.update_xaxes(tickangle=45)
                st.plotly_chart(fig_schedule, use_container_width=True)
            else:
                st.info("No risk exposure data available.")
    
    # Risk scoring for new projects
    st.markdown("### Quick Risk Assessment Tool")
    st.info("💡 For comprehensive risk management, use the detailed Risk Register in the Data Input page.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### Project Characteristics")
        
        project_type = st.selectbox("Project Type", [
            "Commercial", "Residential", "Infrastructure", "Industrial",
            "Healthcare", "Educational", "Mixed-use", "Other"
        ])
        project_budget = st.number_input("Project Budget ($)", min_value=0, value=1000000, step=50000)
        team_size = st.number_input("Team Size", min_value=1, value=10, step=1)
        project_duration = st.number_input("Planned Duration (months)", min_value=1, value=12, step=1)
        
        if st.button("🔍 Find Similar Projects", use_container_width=True):
            # Find similar projects based on characteristics
            similar_mask = (
                (historical_data['project_type'] == project_type) |
                (abs(historical_data['total_budget'] - project_budget) / project_budget <= 0.5)
            )
            similar_projects = historical_data[similar_mask]
            
            if len(similar_projects) > 0:
                st.session_state.similar_projects = similar_projects
                st.success(f"Found {len(similar_projects)} similar projects!")
            else:
                st.warning("No similar projects found in historical data.")
    
    with col2:
        st.markdown("#### Similar Projects Analysis")
        
        if 'similar_projects' in st.session_state and len(st.session_state.similar_projects) > 0:
            similar_projects = st.session_state.similar_projects
            
            # Calculate metrics for similar projects
            similar_metrics = []
            for _, project in similar_projects.iterrows():
                metrics = st.session_state.risk_analyzer.calculate_composite_risk_score(project.to_dict())
                metrics['contingency_used_percent'] = project.get('contingency_used_percent', 0)
                similar_metrics.append(metrics)
            
            similar_metrics_df = pd.DataFrame(similar_metrics)
            
            if len(similar_metrics_df) > 0:
                avg_risk_score = similar_metrics_df['composite_risk_score'].mean()
                avg_contingency = similar_metrics_df['contingency_used_percent'].mean()
                avg_cost_exposure = similar_metrics_df['total_cost_exposure'].mean()
                
                st.metric("Average Risk Score", f"{avg_risk_score:.1f}/10")
                st.metric("Average Contingency Used", f"{avg_contingency:.1f}%")
                st.metric("Average Cost Exposure", f"${avg_cost_exposure:,.0f}")
                
                # Risk vs contingency scatter for similar projects
                fig_similar = px.scatter(
                    similar_metrics_df,
                    x='composite_risk_score',
                    y='contingency_used_percent',
                    title='Risk Score vs Contingency Usage (Similar Projects)',
                    labels={
                        'composite_risk_score': 'Composite Risk Score',
                        'contingency_used_percent': 'Contingency Used (%)'
                    }
                )
                st.plotly_chart(fig_similar, use_container_width=True)
        else:
            st.info("Use the 'Find Similar Projects' button to see analysis of comparable projects.")

with tab3:
    st.markdown("### Detailed Risk Analysis")
    
    if len(historical_data) == 0:
        st.warning("No historical data available for detailed analysis.")
    else:
        # Calculate project-level risk metrics for all projects
        detailed_metrics = []
        for _, project in historical_data.iterrows():
            metrics = st.session_state.risk_analyzer.calculate_composite_risk_score(project.to_dict())
            metrics.update({
                'project_name': project.get('project_name', 'Unknown'),
                'project_type': project.get('project_type', 'Other'),
                'total_budget': project.get('total_budget', 0),
                'contingency_used_percent': project.get('contingency_used_percent', 0),
                'team_size': project.get('team_size', 0),
                'planned_duration': project.get('planned_duration', 0)
            })
            detailed_metrics.append(metrics)
        
        detailed_df = pd.DataFrame(detailed_metrics)
        
        # Risk analysis by project type
        st.markdown("#### Risk Analysis by Project Type")
        
        if len(detailed_df) > 0:
            type_analysis = detailed_df.groupby('project_type').agg({
                'contingency_used_percent': ['mean', 'std', 'count'],
                'composite_risk_score': 'mean',
                'total_cost_exposure': 'sum',
                'total_schedule_exposure': 'sum',
                'high_risk_count': 'mean',
                'open_risk_count': 'mean'
            }).round(2)
            
            type_analysis.columns = [
                'Avg Contingency (%)', 'Std Dev (%)', 'Project Count',
                'Avg Risk Score', 'Total Cost Exposure', 'Total Schedule Exposure',
                'Avg High Risks', 'Avg Open Risks'
            ]
            
            st.dataframe(type_analysis, use_container_width=True)
            
            # Risk metrics heatmap by project type
            risk_metrics_by_type = detailed_df.groupby('project_type')[[
                'composite_risk_score', 'total_cost_exposure', 'total_schedule_exposure', 
                'high_risk_count', 'open_risk_count'
            ]].mean()
            
            # Normalize for better visualization
            normalized_data = risk_metrics_by_type.copy()
            for col in normalized_data.columns:
                if normalized_data[col].max() > 0:
                    normalized_data[col] = normalized_data[col] / normalized_data[col].max() * 10
            
            fig_heatmap = px.imshow(
                normalized_data.T,
                title='Risk Metrics by Project Type (Normalized)',
                labels=dict(x="Project Type", y="Risk Metric"),
                color_continuous_scale='Reds',
                aspect='auto'
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Budget vs Risk analysis
        st.markdown("#### Budget Impact on Risk Profile")
        
        if len(detailed_df) > 0:
            # Create budget categories
            detailed_df['budget_category'] = pd.cut(
                detailed_df['total_budget'],
                bins=3,
                labels=['Small Budget', 'Medium Budget', 'Large Budget']
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Budget vs composite risk score
                fig_budget_risk = px.box(
                    detailed_df,
                    x='budget_category',
                    y='composite_risk_score',
                    title='Risk Score Distribution by Budget Category'
                )
                st.plotly_chart(fig_budget_risk, use_container_width=True)
            
            with col2:
                # Budget vs cost exposure
                budget_exposure = detailed_df.groupby('budget_category').agg({
                    'total_cost_exposure': 'sum',
                    'total_schedule_exposure': 'sum'
                }).reset_index()
                
                fig_exposure = px.bar(
                    budget_exposure,
                    x='budget_category',
                    y=['total_cost_exposure', 'total_schedule_exposure'],
                    title='Risk Exposure by Budget Category',
                    barmode='group'
                )
                st.plotly_chart(fig_exposure, use_container_width=True)
        
        # Individual project risk deep dive
        st.markdown("#### Individual Project Risk Analysis")
        
        if len(detailed_df) > 0:
            selected_project = st.selectbox(
                "Select Project for Detailed Analysis:",
                options=detailed_df['project_name'].tolist(),
                index=0
            )
            
            project_data = historical_data[historical_data['project_name'] == selected_project].iloc[0]
            project_risks = project_data.get('project_risks', [])
            
            if isinstance(project_risks, list) and len(project_risks) > 0:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Risk Register for {selected_project}**")
                    
                    risk_summary = []
                    for risk in project_risks:
                        if isinstance(risk, dict):
                            risk_score = risk.get('probability_score', 3) * risk.get('impact_score', 3)
                            risk_summary.append({
                                'Risk ID': risk.get('risk_id', 'N/A'),
                                'Description': risk.get('risk_description', 'N/A')[:50] + '...',
                                'Category': risk.get('risk_category', 'Other'),
                                'Risk Score': f"{risk_score}/25",
                                'Status': risk.get('risk_status', 'Open'),
                                'Cost Exposure': f"${risk.get('cost_exposure', 0):,.0f}"
                            })
                    
                    risk_df = pd.DataFrame(risk_summary)
                    st.dataframe(risk_df, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown(f"**Risk Visualization for {selected_project}**")
                    
                    # Risk category distribution for this project
                    category_counts = {}
                    for risk in project_risks:
                        if isinstance(risk, dict):
                            category = risk.get('risk_category', 'Other')
                            category_counts[category] = category_counts.get(category, 0) + 1
                    
                    if category_counts:
                        fig_project_pie = px.pie(
                            values=list(category_counts.values()),
                            names=list(category_counts.keys()),
                            title=f'Risk Categories - {selected_project}'
                        )
                        st.plotly_chart(fig_project_pie, use_container_width=True)
            else:
                st.info(f"No detailed risk register data available for {selected_project}")

with tab4:
    st.markdown("### Risk Trends and Patterns")
    
    if len(historical_data) == 0:
        st.warning("No historical data available for trend analysis.")
    else:
        # Recalculate detailed metrics for trend analysis
        trend_metrics = []
        for _, project in historical_data.iterrows():
            metrics = st.session_state.risk_analyzer.calculate_composite_risk_score(project.to_dict())
            metrics.update({
                'project_name': project.get('project_name', 'Unknown'),
                'project_type': project.get('project_type', 'Other'),
                'contingency_used_percent': project.get('contingency_used_percent', 0),
                'created_date': project.get('created_date', None)
            })
            trend_metrics.append(metrics)
        
        trend_df = pd.DataFrame(trend_metrics)
        
        # Time-based risk analysis if date data available
        if 'created_date' in trend_df.columns and trend_df['created_date'].notna().any():
            st.markdown("#### Risk Trends Over Time")
            
            trend_df['created_date'] = pd.to_datetime(trend_df['created_date'], errors='coerce')
            trend_df = trend_df.dropna(subset=['created_date'])
            
            if len(trend_df) > 0:
                trend_df['year_month'] = trend_df['created_date'].dt.to_period('M')
                
                monthly_trends = trend_df.groupby('year_month').agg({
                    'contingency_used_percent': 'mean',
                    'composite_risk_score': 'mean',
                    'total_cost_exposure': 'sum',
                    'total_schedule_exposure': 'sum',
                    'open_risk_count': 'mean'
                }).reset_index()
                
                monthly_trends['year_month'] = monthly_trends['year_month'].astype(str)
                
                # Trend lines for risk metrics
                fig_trends = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=['Risk Score Trends', 'Contingency Usage Trends', 
                                  'Cost Exposure Trends', 'Schedule Exposure Trends']
                )
                
                # Risk score trends
                fig_trends.add_trace(
                    go.Scatter(x=monthly_trends['year_month'], y=monthly_trends['composite_risk_score'],
                             mode='lines+markers', name='Risk Score'),
                    row=1, col=1
                )
                
                # Contingency trends
                fig_trends.add_trace(
                    go.Scatter(x=monthly_trends['year_month'], y=monthly_trends['contingency_used_percent'],
                             mode='lines+markers', name='Contingency %'),
                    row=1, col=2
                )
                
                # Cost exposure trends
                fig_trends.add_trace(
                    go.Scatter(x=monthly_trends['year_month'], y=monthly_trends['total_cost_exposure'],
                             mode='lines+markers', name='Cost Exposure'),
                    row=2, col=1
                )
                
                # Schedule exposure trends
                fig_trends.add_trace(
                    go.Scatter(x=monthly_trends['year_month'], y=monthly_trends['total_schedule_exposure'],
                             mode='lines+markers', name='Schedule Exposure'),
                    row=2, col=2
                )
                
                fig_trends.update_layout(title_text="Risk Metrics Trends Over Time", showlegend=False)
                st.plotly_chart(fig_trends, use_container_width=True)
        
        # Risk pattern analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Risk Score Distribution")
            
            if len(trend_df) > 0:
                # Distribution of composite risk scores
                fig_dist = px.histogram(
                    trend_df,
                    x='composite_risk_score',
                    nbins=15,
                    title='Distribution of Composite Risk Scores',
                    labels={'composite_risk_score': 'Composite Risk Score (1-10)', 'count': 'Number of Projects'}
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                
                # Risk score statistics
                col1a, col1b, col1c = st.columns(3)
                with col1a:
                    st.metric("Mean Risk Score", f"{trend_df['composite_risk_score'].mean():.1f}")
                with col1b:
                    st.metric("Median Risk Score", f"{trend_df['composite_risk_score'].median():.1f}")
                with col1c:
                    st.metric("High Risk Projects", f"{len(trend_df[trend_df['composite_risk_score'] >= 7])}")
        
        with col2:
            st.markdown("#### Risk vs Outcome Analysis")
            
            if len(trend_df) > 0:
                # Risk score vs actual contingency usage
                fig_outcome = px.scatter(
                    trend_df,
                    x='composite_risk_score',
                    y='contingency_used_percent',
                    color='project_type',
                    size='total_cost_exposure',
                    title='Risk Score vs Actual Contingency Usage',
                    labels={
                        'composite_risk_score': 'Composite Risk Score',
                        'contingency_used_percent': 'Contingency Used (%)'
                    }
                )
                st.plotly_chart(fig_outcome, use_container_width=True)
        
        # Risk prediction performance analysis
        st.markdown("#### Risk Prediction Model Performance")
        
        if len(trend_df) > 0:
            # Calculate risk-based predictions using composite scores
            risk_predictions = []
            for _, row in trend_df.iterrows():
                risk_score = row['composite_risk_score']
                
                # Updated prediction model based on composite risk scores
                if risk_score >= 8:
                    predicted = 65  # Very high risk projects
                elif risk_score >= 6:
                    predicted = 45  # High risk projects
                elif risk_score >= 4:
                    predicted = 30  # Medium risk projects
                else:
                    predicted = 20  # Low risk projects
                
                actual = row['contingency_used_percent']
                error = abs(actual - predicted)
                
                risk_predictions.append({
                    'actual': actual,
                    'predicted': predicted,
                    'error': error,
                    'risk_score': risk_score,
                    'project_type': row['project_type']
                })
            
            pred_df = pd.DataFrame(risk_predictions)
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                mae = pred_df['error'].mean()
                st.metric("Mean Absolute Error", f"{mae:.1f}%")
            with col2:
                accuracy_20 = len(pred_df[pred_df['error'] <= 20]) / len(pred_df) * 100
                st.metric("Predictions within 20%", f"{accuracy_20:.1f}%")
            with col3:
                rmse = np.sqrt((pred_df['error'] ** 2).mean())
                st.metric("RMSE", f"{rmse:.1f}%")
            with col4:
                r_squared = np.corrcoef(pred_df['actual'], pred_df['predicted'])[0, 1] ** 2
                st.metric("R-squared", f"{r_squared:.3f}")
            
            # Prediction accuracy visualization
            fig_acc = px.scatter(
                pred_df,
                x='actual',
                y='predicted',
                color='project_type',
                title='Risk-Based Prediction Accuracy',
                labels={'actual': 'Actual Contingency (%)', 'predicted': 'Predicted Contingency (%)'}
            )
            
            # Add perfect prediction line
            min_val = min(pred_df['actual'].min(), pred_df['predicted'].min())
            max_val = max(pred_df['actual'].max(), pred_df['predicted'].max())
            
            fig_acc.add_trace(go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(color='red', dash='dash')
            ))
            
            st.plotly_chart(fig_acc, use_container_width=True)
        else:
            st.info("No data available for prediction analysis.")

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
