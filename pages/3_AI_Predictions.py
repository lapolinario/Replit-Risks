import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from utils.data_manager import DataManager
from utils.ai_predictor import AIPredictor

st.set_page_config(page_title="AI Predictions", page_icon="🤖", layout="wide")

# Initialize session state
if 'data_manager' not in st.session_state:
    st.session_state.data_manager = DataManager()

if 'ai_predictor' not in st.session_state:
    st.session_state.ai_predictor = AIPredictor()

st.title("🤖 AI-Powered Contingency Predictions")
st.markdown("Generate forecasts using Gemini AI based on project parameters and historical data.")

# Get historical data
historical_data = st.session_state.data_manager.get_historical_data()

if len(historical_data) == 0:
    st.warning("⚠️ No historical data available for training predictions. Please add project data first.")
    if st.button("📊 Go to Data Input"):
        st.switch_page("pages/1_Data_Input.py")
    st.stop()

# Tabs for different prediction modes
tab1, tab2, tab3 = st.tabs(["🎯 Single Project Prediction", "📊 Batch Predictions", "📈 Model Performance"])

with tab1:
    st.markdown("### Single Project Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("#### Project Parameters")
        
        # Input form for new project prediction
        with st.form("prediction_form"):
            project_type = st.selectbox("Project Type", [
                "Commercial", "Residential", "Infrastructure", "Industrial",
                "Healthcare", "Educational", "Mixed-use", "Other"
            ])
            
            total_budget = st.number_input("Total Budget ($)", min_value=0, value=1000000, step=50000)
            contingency_budget = st.number_input("Contingency Budget ($)", min_value=0, value=int(total_budget * 0.1), step=10000)
            planned_duration = st.number_input("Planned Duration (months)", min_value=1, value=12, step=1)
            team_size = st.number_input("Team Size", min_value=1, value=10, step=1)
            
            st.markdown("#### Risk Assessment")
            weather_risk = st.slider("Weather Risk (1-10)", 1, 10, 5)
            complexity_risk = st.slider("Project Complexity (1-10)", 1, 10, 5)
            client_changes = st.slider("Client Change Frequency (1-10)", 1, 10, 5)
            supplier_risk = st.slider("Supplier Risk (1-10)", 1, 10, 5)
            
            location = st.text_input("Location (optional)", placeholder="City, State")
            
            predict_button = st.form_submit_button("🤖 Generate Prediction", use_container_width=True)
    
    with col2:
        st.markdown("#### Prediction Results")
        
        if predict_button:
            # Create project data for prediction
            project_params = {
                'project_type': project_type,
                'total_budget': total_budget,
                'contingency_budget': contingency_budget,
                'planned_duration': planned_duration,
                'team_size': team_size,
                'weather_risk': weather_risk,
                'complexity_risk': complexity_risk,
                'client_changes': client_changes,
                'supplier_risk': supplier_risk,
                'location': location
            }
            
            with st.spinner("Generating AI prediction..."):
                try:
                    prediction_result = st.session_state.ai_predictor.predict_contingency_usage(
                        project_params, historical_data
                    )
                    
                    if prediction_result:
                        # Display prediction results
                        st.success("✅ Prediction Generated Successfully!")
                        
                        # Main prediction metrics
                        pred_percentage = prediction_result['predicted_percentage']
                        pred_amount = prediction_result['predicted_amount']
                        confidence = prediction_result['confidence_score']
                        
                        # Metrics display
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.metric("Predicted Contingency Usage", f"{pred_percentage:.1f}%")
                            st.metric("Predicted Amount", f"${pred_amount:,.0f}")
                        with col_b:
                            st.metric("Confidence Score", f"{confidence:.1f}%")
                            risk_level = "High" if pred_percentage > 50 else "Medium" if pred_percentage > 25 else "Low"
                            st.metric("Risk Level", risk_level)
                        
                        # Confidence intervals
                        if 'confidence_intervals' in prediction_result:
                            intervals = prediction_result['confidence_intervals']
                            st.markdown("#### Confidence Intervals")
                            
                            fig_ci = go.Figure()
                            fig_ci.add_trace(go.Bar(
                                x=['Lower (25%)', 'Predicted', 'Upper (75%)'],
                                y=[intervals['lower'], pred_percentage, intervals['upper']],
                                marker_color=['lightcoral', 'steelblue', 'lightcoral'],
                                text=[f"{intervals['lower']:.1f}%", f"{pred_percentage:.1f}%", f"{intervals['upper']:.1f}%"],
                                textposition='auto'
                            ))
                            fig_ci.update_layout(
                                title="Prediction Confidence Intervals",
                                yaxis_title="Contingency Usage (%)",
                                showlegend=False
                            )
                            st.plotly_chart(fig_ci, use_container_width=True)
                        
                        # Key factors analysis
                        if 'key_factors' in prediction_result:
                            st.markdown("#### Key Influencing Factors")
                            factors = prediction_result['key_factors']
                            for factor, impact in factors.items():
                                impact_color = "green" if "positive" in impact.lower() else "red" if "negative" in impact.lower() else "gray"
                                st.markdown(f"- **{factor}**: :{impact_color}[{impact}]")
                        
                        # Recommendations
                        if 'recommendations' in prediction_result:
                            st.markdown("#### AI Recommendations")
                            for rec in prediction_result['recommendations']:
                                st.info(f"💡 {rec}")
                    
                    else:
                        st.error("❌ Failed to generate prediction. Please check your inputs and try again.")
                
                except Exception as e:
                    st.error(f"❌ Error generating prediction: {str(e)}")

with tab2:
    st.markdown("### Batch Predictions")
    st.info("Upload multiple projects for batch prediction analysis.")
    
    # File upload for batch predictions
    uploaded_file = st.file_uploader("Choose CSV file with project parameters", type="csv")
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded successfully! Found {len(batch_df)} projects.")
            
            # Preview data
            st.markdown("### Data Preview")
            st.dataframe(batch_df.head())
            
            if st.button("🤖 Generate Batch Predictions", type="primary"):
                progress_bar = st.progress(0)
                results = []
                
                for idx, row in batch_df.iterrows():
                    progress_bar.progress((idx + 1) / len(batch_df))
                    
                    project_params = {
                        'project_type': row.get('project_type', 'Other'),
                        'total_budget': row.get('total_budget', 1000000),
                        'contingency_budget': row.get('contingency_budget', 100000),
                        'planned_duration': row.get('planned_duration', 12),
                        'team_size': row.get('team_size', 10),
                        'weather_risk': row.get('weather_risk', 5),
                        'complexity_risk': row.get('complexity_risk', 5),
                        'client_changes': row.get('client_changes', 5),
                        'supplier_risk': row.get('supplier_risk', 5),
                        'location': row.get('location', '')
                    }
                    
                    try:
                        prediction = st.session_state.ai_predictor.predict_contingency_usage(
                            project_params, historical_data
                        )
                        if prediction:
                            results.append({
                                'project_index': idx,
                                'predicted_percentage': prediction['predicted_percentage'],
                                'predicted_amount': prediction['predicted_amount'],
                                'confidence_score': prediction['confidence_score']
                            })
                        else:
                            results.append({
                                'project_index': idx,
                                'predicted_percentage': None,
                                'predicted_amount': None,
                                'confidence_score': None
                            })
                    except:
                        results.append({
                            'project_index': idx,
                            'predicted_percentage': None,
                            'predicted_amount': None,
                            'confidence_score': None
                        })
                
                # Display results
                results_df = pd.DataFrame(results)
                combined_df = pd.concat([batch_df, results_df.set_index('project_index')], axis=1)
                
                st.markdown("### Batch Prediction Results")
                st.dataframe(combined_df, use_container_width=True)
                
                # Summary statistics
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_prediction = combined_df['predicted_percentage'].mean()
                    st.metric("Average Predicted Usage", f"{avg_prediction:.1f}%")
                with col2:
                    high_risk_count = len(combined_df[combined_df['predicted_percentage'] > 50])
                    st.metric("High Risk Projects", high_risk_count)
                with col3:
                    avg_confidence = combined_df['confidence_score'].mean()
                    st.metric("Average Confidence", f"{avg_confidence:.1f}%")
                
                # Download results
                csv = combined_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results",
                    data=csv,
                    file_name="batch_predictions.csv",
                    mime="text/csv"
                )
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")

with tab3:
    st.markdown("### Model Performance Analysis")
    
    # Model validation on historical data
    if st.button("🔍 Validate Model on Historical Data"):
        with st.spinner("Validating model performance..."):
            validation_results = []
            
            # Use historical data for validation
            progress_bar = st.progress(0)
            
            for idx, row in historical_data.iterrows():
                progress_bar.progress((idx + 1) / len(historical_data))
                
                project_params = {
                    'project_type': row['project_type'],
                    'total_budget': row['total_budget'],
                    'contingency_budget': row['contingency_budget'],
                    'planned_duration': row['planned_duration'],
                    'team_size': row['team_size'],
                    'weather_risk': row['weather_risk'],
                    'complexity_risk': row['complexity_risk'],
                    'client_changes': row['client_changes'],
                    'supplier_risk': row['supplier_risk'],
                    'location': row.get('location', '')
                }
                
                try:
                    # Exclude current project from historical data for prediction
                    train_data = historical_data.drop(idx)
                    prediction = st.session_state.ai_predictor.predict_contingency_usage(
                        project_params, train_data
                    )
                    
                    if prediction:
                        validation_results.append({
                            'actual': row['contingency_used_percent'],
                            'predicted': prediction['predicted_percentage'],
                            'error': abs(row['contingency_used_percent'] - prediction['predicted_percentage']),
                            'confidence': prediction['confidence_score']
                        })
                except:
                    continue
            
            if validation_results:
                val_df = pd.DataFrame(validation_results)
                
                # Performance metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    mae = val_df['error'].mean()
                    st.metric("Mean Absolute Error", f"{mae:.2f}%")
                with col2:
                    rmse = np.sqrt((val_df['error'] ** 2).mean())
                    st.metric("RMSE", f"{rmse:.2f}%")
                with col3:
                    avg_confidence = val_df['confidence'].mean()
                    st.metric("Average Confidence", f"{avg_confidence:.1f}%")
                with col4:
                    accuracy_10 = len(val_df[val_df['error'] <= 10]) / len(val_df) * 100
                    st.metric("Predictions within 10%", f"{accuracy_10:.1f}%")
                
                # Actual vs Predicted scatter plot
                fig_scatter = px.scatter(
                    val_df,
                    x='actual',
                    y='predicted',
                    color='confidence',
                    title='Actual vs Predicted Contingency Usage',
                    labels={
                        'actual': 'Actual Contingency Used (%)',
                        'predicted': 'Predicted Contingency Used (%)'
                    }
                )
                
                # Add perfect prediction line
                fig_scatter.add_trace(go.Scatter(
                    x=[val_df['actual'].min(), val_df['actual'].max()],
                    y=[val_df['actual'].min(), val_df['actual'].max()],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(color='red', dash='dash')
                ))
                
                st.plotly_chart(fig_scatter, use_container_width=True)
                
                # Error distribution
                fig_hist = px.histogram(
                    val_df,
                    x='error',
                    title='Prediction Error Distribution',
                    labels={'error': 'Absolute Error (%)', 'count': 'Frequency'}
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            
            else:
                st.error("❌ Could not validate model - insufficient data or prediction errors.")
    
    # Model insights and limitations
    st.markdown("### Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Model Features")
        st.info("""
        **AI Model**: Gemini 2.5 Flash
        
        **Input Features**:
        - Project type and characteristics
        - Budget and financial parameters
        - Timeline and team information
        - Risk factor assessments
        - Historical project patterns
        
        **Output**:
        - Contingency usage percentage
        - Confidence intervals
        - Risk assessments
        - Actionable recommendations
        """)
    
    with col2:
        st.markdown("#### Model Limitations")
        st.warning("""
        **Important Considerations**:
        - Predictions based on historical patterns
        - External factors may not be captured
        - Market conditions can change
        - Human judgment still required
        - Regular model updates recommended
        
        **Best Practices**:
        - Use predictions as guidance
        - Combine with expert knowledge
        - Monitor actual vs predicted
        - Update historical data regularly
        """)

# Navigation
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🏠 Back to Home"):
        st.switch_page("app.py")
with col2:
    if st.button("⚠️ Risk Analysis"):
        st.switch_page("pages/4_Risk_Analysis.py")
with col3:
    if st.button("🎛️ Scenario Modeling"):
        st.switch_page("pages/5_Scenario_Modeling.py")
