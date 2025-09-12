import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.data_manager import DataManager
from utils.ai_predictor import AIPredictor

st.set_page_config(page_title="Scenario Modeling", page_icon="🎛️", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

if 'ai_predictor' not in st.session_state:
    st.session_state.ai_predictor = AIPredictor()

if 'scenarios' not in st.session_state:
    st.session_state.scenarios = []

st.title("🎛️ Scenario Modeling")
st.markdown("Test different project parameters and analyze their impact on contingency predictions.")

# Get historical data
historical_data = st.session_state.data_manager.get_historical_data()

if len(historical_data) == 0:
    st.warning("⚠️ No historical data available for scenario modeling. Please add project data first.")
    if st.button("📊 Go to Data Input"):
        st.switch_page("pages/1_Data_Input.py")
    st.stop()

# Tabs for different scenario modeling approaches
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Single Parameter", "🔄 What-If Analysis", "📊 Scenario Comparison", "📈 Sensitivity Analysis"])

with tab1:
    st.markdown("### Single Parameter Impact Analysis")
    st.info("Adjust one parameter at a time to see its impact on contingency predictions.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Base Project Parameters")
        
        # Base project setup
        base_project_type = st.selectbox("Project Type", [
            "Commercial", "Residential", "Infrastructure", "Industrial",
            "Healthcare", "Educational", "Mixed-use", "Other"
        ])
        base_budget = st.number_input("Base Budget ($)", min_value=0, value=2000000, step=100000)
        base_contingency = st.number_input("Base Contingency Budget ($)", min_value=0, value=int(base_budget * 0.1))
        base_duration = st.number_input("Base Duration (months)", min_value=1, value=12)
        base_team_size = st.number_input("Base Team Size", min_value=1, value=15)
        
        # Base risk factors
        st.markdown("#### Base Risk Factors")
        base_weather = st.slider("Base Weather Risk", 1, 10, 5)
        base_complexity = st.slider("Base Complexity Risk", 1, 10, 6)
        base_client = st.slider("Base Client Changes", 1, 10, 4)
        base_supplier = st.slider("Base Supplier Risk", 1, 10, 5)
        
        # Parameter to analyze
        st.markdown("#### Parameter to Analyze")
        analyze_param = st.selectbox("Select Parameter", [
            "Budget", "Duration", "Team Size", "Weather Risk", 
            "Complexity Risk", "Client Changes", "Supplier Risk"
        ])
    
    with col2:
        st.markdown("#### Parameter Impact Analysis")
        
        if st.button("🔍 Analyze Parameter Impact", use_container_width=True):
            with st.spinner(f"Analyzing {analyze_param} impact..."):
                # Create base project
                base_params = {
                    'project_type': base_project_type,
                    'total_budget': base_budget,
                    'contingency_budget': base_contingency,
                    'planned_duration': base_duration,
                    'team_size': base_team_size,
                    'weather_risk': base_weather,
                    'complexity_risk': base_complexity,
                    'client_changes': base_client,
                    'supplier_risk': base_supplier,
                    'location': ''
                }
                
                # Generate variations of the selected parameter
                param_values = None
                param_key = None
                
                if analyze_param == "Budget":
                    param_values = np.linspace(base_budget * 0.5, base_budget * 2, 10)
                    param_key = 'total_budget'
                elif analyze_param == "Duration":
                    param_values = np.linspace(max(1, base_duration - 6), base_duration + 12, 10)
                    param_key = 'planned_duration'
                elif analyze_param == "Team Size":
                    param_values = np.linspace(max(1, base_team_size - 10), base_team_size + 20, 10)
                    param_key = 'team_size'
                elif analyze_param == "Weather Risk":
                    param_values = np.linspace(1, 10, 10)
                    param_key = 'weather_risk'
                elif analyze_param == "Complexity Risk":
                    param_values = np.linspace(1, 10, 10)
                    param_key = 'complexity_risk'
                elif analyze_param == "Client Changes":
                    param_values = np.linspace(1, 10, 10)
                    param_key = 'client_changes'
                elif analyze_param == "Supplier Risk":
                    param_values = np.linspace(1, 10, 10)
                    param_key = 'supplier_risk'
                
                if param_values is None or param_key is None:
                    st.error("Invalid parameter selected")
                    st.stop()
                
                # Calculate predictions for each parameter value
                results = []
                for value in param_values:
                    test_params = base_params.copy()
                    test_params[param_key] = value
                    
                    try:
                        prediction = st.session_state.ai_predictor.predict_contingency_usage(
                            test_params, historical_data
                        )
                        if prediction:
                            results.append({
                                'parameter_value': value,
                                'predicted_percentage': prediction['predicted_percentage'],
                                'confidence': prediction['confidence_score']
                            })
                    except:
                        continue
                
                if results:
                    results_df = pd.DataFrame(results)
                    
                    # Create impact visualization
                    fig = make_subplots(
                        rows=2, cols=1,
                        subplot_titles=('Predicted Contingency Usage', 'Prediction Confidence'),
                        vertical_spacing=0.1
                    )
                    
                    # Contingency prediction line
                    fig.add_trace(
                        go.Scatter(
                            x=results_df['parameter_value'],
                            y=results_df['predicted_percentage'],
                            mode='lines+markers',
                            name='Predicted Contingency (%)',
                            line=dict(color='blue')
                        ),
                        row=1, col=1
                    )
                    
                    # Confidence line
                    fig.add_trace(
                        go.Scatter(
                            x=results_df['parameter_value'],
                            y=results_df['confidence'],
                            mode='lines+markers',
                            name='Confidence Score (%)',
                            line=dict(color='green')
                        ),
                        row=2, col=1
                    )
                    
                    fig.update_xaxes(title_text=analyze_param, row=2, col=1)
                    fig.update_yaxes(title_text="Contingency (%)", row=1, col=1)
                    fig.update_yaxes(title_text="Confidence (%)", row=2, col=1)
                    fig.update_layout(height=600, title=f"Impact of {analyze_param} on Contingency Predictions")
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Summary statistics
                    min_pred = results_df['predicted_percentage'].min()
                    max_pred = results_df['predicted_percentage'].max()
                    range_impact = max_pred - min_pred
                    
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("Minimum Prediction", f"{min_pred:.1f}%")
                    with col_b:
                        st.metric("Maximum Prediction", f"{max_pred:.1f}%")
                    with col_c:
                        st.metric("Range Impact", f"{range_impact:.1f}%")
                
                else:
                    st.error("❌ Could not generate parameter impact analysis.")

with tab2:
    st.markdown("### What-If Analysis")
    st.info("Create and compare multiple project scenarios with different parameter combinations.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Create New Scenario")
        
        with st.form("scenario_form"):
            scenario_name = st.text_input("Scenario Name", placeholder="e.g., High Risk Scenario")
            
            # Project parameters
            project_type = st.selectbox("Project Type", [
                "Commercial", "Residential", "Infrastructure", "Industrial",
                "Healthcare", "Educational", "Mixed-use", "Other"
            ], key="scenario_type")
            
            total_budget = st.number_input("Total Budget ($)", min_value=0, value=1500000, step=50000, key="scenario_budget")
            contingency_budget = st.number_input("Contingency Budget ($)", min_value=0, value=int(total_budget * 0.1), key="scenario_contingency")
            planned_duration = st.number_input("Duration (months)", min_value=1, value=10, key="scenario_duration")
            team_size = st.number_input("Team Size", min_value=1, value=12, key="scenario_team")
            
            # Risk factors
            st.markdown("**Risk Factors**")
            weather_risk = st.slider("Weather Risk", 1, 10, 6, key="scenario_weather")
            complexity_risk = st.slider("Complexity Risk", 1, 10, 7, key="scenario_complexity")
            client_changes = st.slider("Client Changes", 1, 10, 5, key="scenario_client")
            supplier_risk = st.slider("Supplier Risk", 1, 10, 4, key="scenario_supplier")
            
            add_scenario = st.form_submit_button("➕ Add Scenario", use_container_width=True)
            
            if add_scenario and scenario_name:
                scenario_params = {
                    'name': scenario_name,
                    'project_type': project_type,
                    'total_budget': total_budget,
                    'contingency_budget': contingency_budget,
                    'planned_duration': planned_duration,
                    'team_size': team_size,
                    'weather_risk': weather_risk,
                    'complexity_risk': complexity_risk,
                    'client_changes': client_changes,
                    'supplier_risk': supplier_risk,
                    'location': ''
                }
                
                # Generate prediction for scenario
                try:
                    prediction = st.session_state.ai_predictor.predict_contingency_usage(
                        scenario_params, historical_data
                    )
                    if prediction:
                        scenario_params['predicted_percentage'] = prediction['predicted_percentage']
                        scenario_params['predicted_amount'] = prediction['predicted_amount']
                        scenario_params['confidence'] = prediction['confidence_score']
                    else:
                        scenario_params['predicted_percentage'] = None
                        scenario_params['predicted_amount'] = None
                        scenario_params['confidence'] = None
                except:
                    scenario_params['predicted_percentage'] = None
                    scenario_params['predicted_amount'] = None
                    scenario_params['confidence'] = None
                
                st.session_state.scenarios.append(scenario_params)
                st.success(f"✅ Added scenario: {scenario_name}")
                st.rerun()
    
    with col2:
        st.markdown("#### Current Scenarios")
        
        if st.session_state.scenarios:
            # Display scenarios in a table
            scenarios_df = pd.DataFrame(st.session_state.scenarios)
            
            # Select columns to display
            display_cols = [
                'name', 'project_type', 'total_budget', 'predicted_percentage', 
                'predicted_amount', 'confidence'
            ]
            display_df = scenarios_df[display_cols].copy()
            display_df.columns = [
                'Scenario', 'Type', 'Budget ($)', 'Predicted %', 
                'Predicted Amount ($)', 'Confidence %'
            ]
            
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # Scenario comparison chart
            if len(st.session_state.scenarios) > 1:
                fig_compare = px.bar(
                    scenarios_df,
                    x='name',
                    y='predicted_percentage',
                    color='confidence',
                    title='Scenario Comparison - Predicted Contingency Usage',
                    labels={'predicted_percentage': 'Predicted Contingency (%)', 'name': 'Scenario'}
                )
                st.plotly_chart(fig_compare, use_container_width=True)
                
                # Risk comparison radar chart
                risk_cols = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
                
                fig_radar = go.Figure()
                
                for i, scenario in enumerate(st.session_state.scenarios):
                    fig_radar.add_trace(go.Scatterpolar(
                        r=[scenario[col] for col in risk_cols],
                        theta=[col.replace('_', ' ').title() for col in risk_cols],
                        fill='toself',
                        name=scenario['name']
                    ))
                
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 10]
                        )),
                    title="Risk Profile Comparison"
                )
                st.plotly_chart(fig_radar, use_container_width=True)
            
            # Clear scenarios button
            if st.button("🗑️ Clear All Scenarios"):
                st.session_state.scenarios = []
                st.rerun()
        
        else:
            st.info("No scenarios created yet. Add scenarios using the form on the left.")

with tab3:
    st.markdown("### Scenario Comparison Analysis")
    
    if not st.session_state.scenarios:
        st.info("Create scenarios in the What-If Analysis tab to compare them here.")
    else:
        scenarios_df = pd.DataFrame(st.session_state.scenarios)
        
        # Detailed comparison metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Financial Impact Comparison")
            
            # Budget vs predicted amount
            fig_budget = px.scatter(
                scenarios_df,
                x='total_budget',
                y='predicted_amount',
                color='name',
                size='confidence',
                title='Total Budget vs Predicted Contingency Amount',
                labels={
                    'total_budget': 'Total Budget ($)',
                    'predicted_amount': 'Predicted Contingency Amount ($)'
                }
            )
            st.plotly_chart(fig_budget, use_container_width=True)
            
            # ROI impact analysis
            scenarios_df['remaining_contingency'] = scenarios_df['contingency_budget'] - scenarios_df['predicted_amount']
            scenarios_df['utilization_rate'] = scenarios_df['predicted_amount'] / scenarios_df['contingency_budget'] * 100
            
            fig_util = px.bar(
                scenarios_df,
                x='name',
                y='utilization_rate',
                title='Contingency Utilization Rate by Scenario',
                labels={'utilization_rate': 'Utilization Rate (%)'}
            )
            st.plotly_chart(fig_util, use_container_width=True)
        
        with col2:
            st.markdown("#### Risk Profile Comparison")
            
            # Calculate composite risk scores
            risk_cols = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
            scenarios_df['composite_risk'] = scenarios_df[risk_cols].mean(axis=1)
            
            # Risk vs prediction scatter
            fig_risk_pred = px.scatter(
                scenarios_df,
                x='composite_risk',
                y='predicted_percentage',
                color='name',
                size='team_size',
                title='Composite Risk Score vs Predicted Contingency Usage',
                labels={
                    'composite_risk': 'Composite Risk Score',
                    'predicted_percentage': 'Predicted Contingency (%)'
                }
            )
            st.plotly_chart(fig_risk_pred, use_container_width=True)
            
            # Risk distribution by scenario
            risk_melted = scenarios_df.melt(
                id_vars=['name'],
                value_vars=risk_cols,
                var_name='risk_factor',
                value_name='risk_score'
            )
            
            fig_risk_dist = px.box(
                risk_melted,
                x='risk_factor',
                y='risk_score',
                color='name',
                title='Risk Factor Distribution by Scenario'
            )
            st.plotly_chart(fig_risk_dist, use_container_width=True)
        
        # Summary statistics table
        st.markdown("#### Scenario Summary Statistics")
        
        summary_stats = scenarios_df.groupby('name').agg({
            'predicted_percentage': 'first',
            'predicted_amount': 'first',
            'confidence': 'first',
            'composite_risk': 'first',
            'utilization_rate': 'first'
        }).round(2)
        
        summary_stats.columns = [
            'Predicted %', 'Predicted Amount ($)', 'Confidence %', 
            'Composite Risk', 'Utilization Rate (%)'
        ]
        
        st.dataframe(summary_stats, use_container_width=True)
        
        # Ranking analysis
        st.markdown("#### Scenario Ranking")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Lowest Risk Scenarios**")
            lowest_risk = scenarios_df.nsmallest(3, 'composite_risk')[['name', 'composite_risk']]
            for _, row in lowest_risk.iterrows():
                st.success(f"🟢 {row['name']}: {row['composite_risk']:.1f}")
        
        with col2:
            st.markdown("**Most Efficient Contingency Use**")
            best_efficiency = scenarios_df.nsmallest(3, 'predicted_percentage')[['name', 'predicted_percentage']]
            for _, row in best_efficiency.iterrows():
                st.success(f"📊 {row['name']}: {row['predicted_percentage']:.1f}%")
        
        with col3:
            st.markdown("**Highest Confidence Predictions**")
            highest_confidence = scenarios_df.nlargest(3, 'confidence')[['name', 'confidence']]
            for _, row in highest_confidence.iterrows():
                st.success(f"🎯 {row['name']}: {row['confidence']:.1f}%")

with tab4:
    st.markdown("### Sensitivity Analysis")
    st.info("Analyze how sensitive predictions are to changes in individual parameters.")
    
    if not st.session_state.scenarios:
        st.warning("Create at least one scenario in the What-If Analysis tab to perform sensitivity analysis.")
    else:
        # Select scenario for sensitivity analysis
        scenario_names = [s['name'] for s in st.session_state.scenarios]
        selected_scenario = st.selectbox("Select Scenario for Sensitivity Analysis", scenario_names)
        
        if selected_scenario:
            base_scenario = next(s for s in st.session_state.scenarios if s['name'] == selected_scenario)
            
            if st.button("🔬 Perform Sensitivity Analysis"):
                with st.spinner("Performing sensitivity analysis..."):
                    
                    sensitivity_results = {}
                    parameters = {
                        'total_budget': ('Budget', 0.5, 1.5, '$'),
                        'planned_duration': ('Duration', 0.7, 1.5, ' months'),
                        'team_size': ('Team Size', 0.5, 2.0, ' people'),
                        'weather_risk': ('Weather Risk', 1, 10, ''),
                        'complexity_risk': ('Complexity Risk', 1, 10, ''),
                        'client_changes': ('Client Changes', 1, 10, ''),
                        'supplier_risk': ('Supplier Risk', 1, 10, '')
                    }
                    
                    for param_key, (param_name, min_mult, max_mult, unit) in parameters.items():
                        param_results = []
                        
                        base_value = base_scenario[param_key]
                        
                        if param_key in ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']:
                            test_values = np.linspace(min_mult, max_mult, 11)
                        else:
                            test_values = np.linspace(base_value * min_mult, base_value * max_mult, 11)
                        
                        for value in test_values:
                            test_scenario = base_scenario.copy()
                            test_scenario[param_key] = value
                            
                            try:
                                prediction = st.session_state.ai_predictor.predict_contingency_usage(
                                    test_scenario, historical_data
                                )
                                if prediction:
                                    param_results.append({
                                        'parameter_value': value,
                                        'predicted_percentage': prediction['predicted_percentage']
                                    })
                            except:
                                continue
                        
                        if param_results:
                            param_df = pd.DataFrame(param_results)
                            
                            # Calculate sensitivity metrics
                            min_pred = param_df['predicted_percentage'].min()
                            max_pred = param_df['predicted_percentage'].max()
                            range_sensitivity = max_pred - min_pred
                            
                            sensitivity_results[param_name] = {
                                'range': range_sensitivity,
                                'data': param_df,
                                'unit': unit
                            }
                    
                    if sensitivity_results:
                        # Create sensitivity comparison chart
                        sensitivity_summary = pd.DataFrame([
                            {'Parameter': name, 'Sensitivity Range (%)': data['range']}
                            for name, data in sensitivity_results.items()
                        ]).sort_values('Sensitivity Range (%)', ascending=False)
                        
                        fig_sensitivity = px.bar(
                            sensitivity_summary,
                            x='Parameter',
                            y='Sensitivity Range (%)',
                            title='Parameter Sensitivity Rankings',
                            labels={'Sensitivity Range (%)': 'Prediction Range (%)'}
                        )
                        st.plotly_chart(fig_sensitivity, use_container_width=True)
                        
                        # Display sensitivity analysis results
                        st.markdown("#### Detailed Sensitivity Analysis")
                        
                        # Create subplot for each parameter
                        n_params = len(sensitivity_results)
                        n_cols = 2
                        n_rows = (n_params + 1) // 2
                        
                        fig_details = make_subplots(
                            rows=n_rows,
                            cols=n_cols,
                            subplot_titles=list(sensitivity_results.keys()),
                            vertical_spacing=0.1
                        )
                        
                        for i, (param_name, data) in enumerate(sensitivity_results.items()):
                            row = i // n_cols + 1
                            col = i % n_cols + 1
                            
                            fig_details.add_trace(
                                go.Scatter(
                                    x=data['data']['parameter_value'],
                                    y=data['data']['predicted_percentage'],
                                    mode='lines+markers',
                                    name=param_name,
                                    showlegend=False
                                ),
                                row=row, col=col
                            )
                        
                        fig_details.update_layout(height=300 * n_rows, title="Parameter Sensitivity Curves")
                        st.plotly_chart(fig_details, use_container_width=True)
                        
                        # Sensitivity insights
                        st.markdown("#### Sensitivity Insights")
                        
                        most_sensitive = sensitivity_summary.iloc[0]
                        least_sensitive = sensitivity_summary.iloc[-1]
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric(
                                "Most Sensitive Parameter",
                                most_sensitive['Parameter'],
                                delta=f"{most_sensitive['Sensitivity Range (%)']:.1f}% range"
                            )
                        
                        with col2:
                            st.metric(
                                "Least Sensitive Parameter",
                                least_sensitive['Parameter'],
                                delta=f"{least_sensitive['Sensitivity Range (%)']:.1f}% range"
                            )
                        
                        with col3:
                            avg_sensitivity = sensitivity_summary['Sensitivity Range (%)'].mean()
                            st.metric(
                                "Average Sensitivity",
                                f"{avg_sensitivity:.1f}%",
                                delta="Across all parameters"
                            )
                        
                        # Recommendations based on sensitivity
                        st.markdown("#### Recommendations")
                        
                        high_sensitivity = sensitivity_summary[sensitivity_summary['Sensitivity Range (%)'] > avg_sensitivity]
                        
                        if len(high_sensitivity) > 0:
                            st.warning("**High Sensitivity Parameters** - Focus on accurate estimation:")
                            for _, param in high_sensitivity.iterrows():
                                st.write(f"- **{param['Parameter']}**: {param['Sensitivity Range (%)']:.1f}% prediction range")
                        
                        low_sensitivity = sensitivity_summary[sensitivity_summary['Sensitivity Range (%)'] <= avg_sensitivity]
                        
                        if len(low_sensitivity) > 0:
                            st.info("**Low Sensitivity Parameters** - Less critical for prediction accuracy:")
                            for _, param in low_sensitivity.iterrows():
                                st.write(f"- **{param['Parameter']}**: {param['Sensitivity Range (%)']:.1f}% prediction range")
                    
                    else:
                        st.error("❌ Could not perform sensitivity analysis. Please check your scenario data.")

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
