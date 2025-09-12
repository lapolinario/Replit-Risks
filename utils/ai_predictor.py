import os
import json
import logging
import pandas as pd
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel
from typing import Dict, Any, Optional, List

class ContingencyPrediction(BaseModel):
    predicted_percentage: float
    predicted_amount: float
    confidence_score: float
    confidence_intervals: Dict[str, float]
    key_factors: Dict[str, str]
    recommendations: List[str]

class AIPredictor:
    """AI-powered predictor for construction project contingency usage using Gemini."""
    
    def __init__(self):
        """Initialize the AI predictor with Gemini client."""
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "default_key"))
        self.model_name = "gemini-2.5-flash"
        
    def predict_contingency_usage(self, project_params: Dict[str, Any], historical_data: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """
        Predict contingency usage for a construction project using AI.
        
        Args:
            project_params (dict): Project parameters
            historical_data (pd.DataFrame): Historical project data for context
            
        Returns:
            dict: Prediction results or None if prediction fails
        """
        try:
            # Prepare historical context
            historical_context = self._prepare_historical_context(historical_data)
            
            # Create prediction prompt
            prediction_prompt = self._create_prediction_prompt(project_params, historical_context)
            
            # Generate prediction using Gemini
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[types.Content(role="user", parts=[types.Part(text=prediction_prompt)])],
                config=types.GenerateContentConfig(
                    temperature=0.2,  # Lower temperature for more consistent predictions
                    response_mime_type="application/json",
                    response_schema=ContingencyPrediction,
                ),
            )
            
            if response.text:
                result = json.loads(response.text)
                
                # Validate and process the prediction
                processed_result = self._process_prediction_result(result, project_params)
                return processed_result
            else:
                logging.error("Empty response from Gemini")
                return None
                
        except Exception as e:
            logging.error(f"Error in contingency prediction: {str(e)}")
            # Fallback to statistical prediction
            return self._fallback_prediction(project_params, historical_data)
    
    def _prepare_historical_context(self, historical_data: pd.DataFrame) -> str:
        """
        Prepare historical data context for the AI model.
        
        Args:
            historical_data (pd.DataFrame): Historical project data
            
        Returns:
            str: Formatted historical context
        """
        if len(historical_data) == 0:
            return "No historical data available."
        
        # Calculate key statistics
        stats = {
            'total_projects': len(historical_data),
            'avg_contingency_used': historical_data['contingency_used_percent'].mean(),
            'median_contingency_used': historical_data['contingency_used_percent'].median(),
            'std_contingency_used': historical_data['contingency_used_percent'].std(),
            'min_contingency_used': historical_data['contingency_used_percent'].min(),
            'max_contingency_used': historical_data['contingency_used_percent'].max(),
        }
        
        # Project type analysis
        type_stats = historical_data.groupby('project_type')['contingency_used_percent'].agg(['mean', 'count']).to_dict()
        
        # Risk register analysis
        from utils.risk_analyzer import RiskAnalyzer
        risk_analyzer = RiskAnalyzer()
        
        # Calculate risk metrics for each project
        risk_metrics = []
        for _, project in historical_data.iterrows():
            metrics = risk_analyzer.calculate_composite_risk_score(project.to_dict())
            risk_metrics.append(metrics)
        
        if risk_metrics:
            risk_df = pd.DataFrame(risk_metrics)
            # Ensure both series have the same length and proper alignment
            min_len = min(len(risk_df), len(historical_data))
            if min_len > 1:
                correlations = {
                    'composite_risk_score': risk_df['composite_risk_score'].iloc[:min_len].corr(historical_data['contingency_used_percent'].iloc[:min_len]),
                    'total_cost_exposure': risk_df['total_cost_exposure'].iloc[:min_len].corr(historical_data['contingency_used_percent'].iloc[:min_len]),
                    'total_schedule_exposure': risk_df['total_schedule_exposure'].iloc[:min_len].corr(historical_data['contingency_used_percent'].iloc[:min_len]),
                    'high_risk_count': risk_df['high_risk_count'].iloc[:min_len].corr(historical_data['contingency_used_percent'].iloc[:min_len]),
                    'risk_density': risk_df['risk_density'].iloc[:min_len].corr(historical_data['contingency_used_percent'].iloc[:min_len])
                }
            else:
                correlations = {
                    'composite_risk_score': 0.0,
                    'total_cost_exposure': 0.0,
                    'total_schedule_exposure': 0.0,
                    'high_risk_count': 0.0,
                    'risk_density': 0.0
                }
            
            # Risk category analysis
            category_analysis = risk_analyzer.analyze_risk_by_category(historical_data)
        else:
            correlations = {}
            category_analysis = {}
        
        context = f"""
        Historical Project Data Analysis:
        
        Dataset Overview:
        - Total projects: {stats['total_projects']}
        - Average contingency used: {stats['avg_contingency_used']:.1f}%
        - Median contingency used: {stats['median_contingency_used']:.1f}%
        - Standard deviation: {stats['std_contingency_used']:.1f}%
        - Range: {stats['min_contingency_used']:.1f}% to {stats['max_contingency_used']:.1f}%
        
        Project Type Patterns:
        {json.dumps(type_stats, indent=2)}
        
        Risk Register Correlations with Contingency Usage:
        {json.dumps(correlations, indent=2)}
        
        Risk Category Analysis:
        {json.dumps(category_analysis, indent=2)}
        
        Key Insights:
        - Projects with higher composite risk scores tend to use more contingency
        - Cost exposure levels strongly correlate with contingency consumption  
        - Schedule exposure impacts often drive significant cost overruns
        - High-risk count is a leading indicator of contingency usage
        - Risk density (risks per project value) affects budget variance
        """
        
        return context
    
    def _create_prediction_prompt(self, project_params: Dict[str, Any], historical_context: str) -> str:
        """
        Create a comprehensive prompt for contingency prediction.
        
        Args:
            project_params (dict): Current project parameters
            historical_context (str): Historical data context
            
        Returns:
            str: Formatted prediction prompt
        """
        prompt = f"""
        You are an expert construction project analyst specializing in contingency usage prediction. 
        Based on the historical data and current project parameters, provide a detailed contingency usage forecast.
        
        {historical_context}
        
        Current Project Parameters:
        - Project Type: {project_params.get('project_type', 'Unknown')}
        - Total Budget: ${project_params.get('total_budget', 0):,.0f}
        - Contingency Budget: ${project_params.get('contingency_budget', 0):,.0f}
        - Planned Duration: {project_params.get('planned_duration', 0)} months
        - Team Size: {project_params.get('team_size', 0)} people
        
        Risk Register Analysis:
        {self._format_project_risk_register(project_params)}
        - Location: {project_params.get('location', 'Not specified')}
        
        Please provide a comprehensive contingency usage prediction with the following structure:
        
        1. **predicted_percentage**: The predicted percentage of contingency budget that will be used (0-100)
        2. **predicted_amount**: The predicted dollar amount of contingency that will be used
        3. **confidence_score**: Your confidence in this prediction (0-100)
        4. **confidence_intervals**: Lower (25th percentile) and upper (75th percentile) bounds
        5. **key_factors**: The most influential factors affecting this prediction and their impact
        6. **recommendations**: Specific actionable recommendations to optimize contingency usage
        
        Analysis Guidelines:
        - Consider historical patterns from similar projects
        - Weight risk factors appropriately based on historical correlations
        - Account for project size, complexity, and timeline
        - Provide realistic confidence intervals
        - Focus on actionable insights and recommendations
        
        Respond ONLY with valid JSON matching the ContingencyPrediction schema.
        """
        
        return prompt
    
    def _format_project_risk_register(self, project_params: Dict[str, Any]) -> str:
        """
        Format the project's risk register for AI analysis.
        
        Args:
            project_params (dict): Project parameters including risk register
            
        Returns:
            str: Formatted risk register analysis
        """
        project_risks = project_params.get('project_risks', [])
        
        if not project_risks or not isinstance(project_risks, list):
            return "No risk register data available for this project."
        
        # Import risk analyzer for metrics calculation
        from utils.risk_analyzer import RiskAnalyzer
        risk_analyzer = RiskAnalyzer()
        risk_metrics = risk_analyzer.calculate_composite_risk_score(project_params)
        
        # Format individual risks
        risk_details = []
        for i, risk in enumerate(project_risks[:10]):  # Limit to top 10 risks for prompt
            if isinstance(risk, dict):
                risk_score = risk.get('probability_score', 3) * risk.get('impact_score', 3)
                risk_details.append(f"""
        Risk {i+1}: {risk.get('risk_id', f'R{i+1:03d}')} - {risk.get('risk_description', 'Unknown')[:100]}
        - Category: {risk.get('risk_category', 'Other')}
        - Owner: {risk.get('risk_owner', 'Unassigned')}
        - Cost Exposure: ${risk.get('cost_exposure', 0):,.0f}
        - Schedule Impact: {risk.get('schedule_exposure', 0)} days
        - Probability: {risk.get('probability_score', 3)}/5
        - Impact: {risk.get('impact_score', 3)}/5
        - Risk Score: {risk_score}/25
        - Status: {risk.get('risk_status', 'Open')}
        - Mitigation: {risk.get('mitigation_actions', 'None specified')[:100]}""")
        
        risk_summary = f"""
        Risk Register Summary:
        - Total Risks: {risk_metrics.get('total_risks', 0)}
        - Open Risks: {risk_metrics.get('open_risk_count', 0)}
        - High Risks (Score ≥20): {risk_metrics.get('high_risk_count', 0)}
        - Total Cost Exposure: ${risk_metrics.get('total_cost_exposure', 0):,.0f}
        - Total Schedule Exposure: {risk_metrics.get('total_schedule_exposure', 0)} days
        - Composite Risk Score: {risk_metrics.get('composite_risk_score', 5.0):.1f}/10
        - Risk Density: {risk_metrics.get('risk_density', 0):.2f} risks per $1M
        
        Individual Risk Details:
        {''.join(risk_details)}
        
        Risk Analysis Insights:
        - Cost exposure represents {(risk_metrics.get('total_cost_exposure', 0) / project_params.get('total_budget', 1) * 100):.1f}% of total project budget
        - Schedule exposure could impact project timeline significantly
        - Focus on {risk_metrics.get('open_risk_count', 0)} open risks requiring active management
        """
        
        return risk_summary
    
    def _process_prediction_result(self, result: Dict[str, Any], project_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process and validate the AI prediction result.
        
        Args:
            result (dict): Raw prediction result from AI
            project_params (dict): Original project parameters
            
        Returns:
            dict: Processed prediction result
        """
        # Ensure predicted amount matches percentage
        contingency_budget = project_params.get('contingency_budget', 0)
        predicted_percentage = result.get('predicted_percentage', 0)
        
        if contingency_budget > 0:
            result['predicted_amount'] = (predicted_percentage / 100) * contingency_budget
        else:
            result['predicted_amount'] = 0
        
        # Validate confidence intervals
        if 'confidence_intervals' not in result:
            result['confidence_intervals'] = {
                'lower': max(0, predicted_percentage - 15),
                'upper': min(100, predicted_percentage + 15)
            }
        
        # Ensure key factors exist
        if 'key_factors' not in result:
            result['key_factors'] = {
                'Risk Assessment': 'Medium impact based on project parameters',
                'Project Complexity': 'Standard complexity level',
                'Historical Patterns': 'Based on similar projects'
            }
        
        # Ensure recommendations exist
        if 'recommendations' not in result:
            result['recommendations'] = [
                'Monitor risk factors closely throughout project execution',
                'Implement regular budget reviews and variance analysis',
                'Maintain contingency reserve for unforeseen circumstances'
            ]
        
        return result
    
    def _fallback_prediction(self, project_params: Dict[str, Any], historical_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Provide a statistical fallback prediction when AI prediction fails.
        
        Args:
            project_params (dict): Project parameters
            historical_data (pd.DataFrame): Historical data
            
        Returns:
            dict: Fallback prediction
        """
        try:
            # Use historical averages and risk factors for fallback
            if len(historical_data) > 0:
                # Base prediction on historical average
                base_prediction = historical_data['contingency_used_percent'].mean()
                
                # Adjust based on risk factors
                risk_adjustment = 0
                # Calculate risk metrics for current project
                from utils.risk_analyzer import RiskAnalyzer
                risk_analyzer = RiskAnalyzer()
                current_metrics = risk_analyzer.calculate_composite_risk_score(project_params)
                
                # Adjust prediction based on risk register metrics
                risk_adjustment = 0
                
                # Composite risk score adjustment
                composite_risk = current_metrics.get('composite_risk_score', 5.0)
                if composite_risk > 7:
                    risk_adjustment += 10  # High risk projects
                elif composite_risk > 5:
                    risk_adjustment += 5   # Medium risk projects
                
                # Cost exposure adjustment
                cost_exposure = current_metrics.get('total_cost_exposure', 0)
                total_budget = project_params.get('total_budget', 1)
                cost_exposure_ratio = cost_exposure / total_budget if total_budget > 0 else 0
                
                if cost_exposure_ratio > 0.2:
                    risk_adjustment += 15  # High cost exposure
                elif cost_exposure_ratio > 0.1:
                    risk_adjustment += 8   # Medium cost exposure
                
                # High risk count adjustment
                high_risk_count = current_metrics.get('high_risk_count', 0)
                if high_risk_count > 3:
                    risk_adjustment += 12
                elif high_risk_count > 1:
                    risk_adjustment += 6
                
                # Apply project type adjustment
                project_type = project_params.get('project_type', 'Other')
                if project_type in historical_data['project_type'].values:
                    type_avg = historical_data[historical_data['project_type'] == project_type]['contingency_used_percent'].mean()
                    type_adjustment = type_avg - base_prediction
                else:
                    type_adjustment = 0
                
                # Calculate final prediction
                predicted_percentage = max(0, min(100, base_prediction + risk_adjustment + type_adjustment))
                
            else:
                # No historical data - use risk-based estimation
                avg_risk = np.mean([project_params.get(factor, 5) for factor in ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']])
                
                # Base prediction on average risk score
                predicted_percentage = min(100.0, max(5.0, float(avg_risk) * 8.0))  # Scale risk to percentage
            
            # Define risk factors for consistent use
            risk_factors = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
            contingency_budget = project_params.get('contingency_budget', 0)
            predicted_amount = (predicted_percentage / 100) * contingency_budget
            
            return {
                'predicted_percentage': round(predicted_percentage, 1),
                'predicted_amount': round(predicted_amount, 0),
                'confidence_score': 60.0,  # Lower confidence for fallback
                'confidence_intervals': {
                    'lower': max(0, predicted_percentage - 20),
                    'upper': min(100, predicted_percentage + 20)
                },
                'key_factors': {
                    'Statistical Model': 'Based on historical averages and risk assessment',
                    'Risk Factors': f'Average risk score: {np.mean([project_params.get(factor, 5) for factor in risk_factors]):.1f}',
                    'Prediction Method': 'Fallback statistical model'
                },
                'recommendations': [
                    'AI prediction unavailable - using statistical fallback',
                    'Consider manual review of risk factors',
                    'Update predictions as more data becomes available',
                    'Monitor actual usage closely for model improvement'
                ]
            }
            
        except Exception as e:
            logging.error(f"Fallback prediction failed: {str(e)}")
            # Final fallback - return conservative estimate
            return {
                'predicted_percentage': 30.0,
                'predicted_amount': project_params.get('contingency_budget', 0) * 0.3,
                'confidence_score': 30.0,
                'confidence_intervals': {'lower': 15.0, 'upper': 45.0},
                'key_factors': {'Error': 'Prediction system unavailable'},
                'recommendations': ['Manual assessment recommended', 'System requires attention']
            }
    
    def batch_predict(self, projects: List[Dict[str, Any]], historical_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Predict contingency usage for multiple projects.
        
        Args:
            projects (list): List of project parameter dictionaries
            historical_data (pd.DataFrame): Historical data for context
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        for project in projects:
            prediction = self.predict_contingency_usage(project, historical_data)
            results.append({
                'project': project,
                'prediction': prediction
            })
        
        return results
    
    def validate_prediction(self, prediction: Dict[str, Any], actual_usage: float) -> Dict[str, Any]:
        """
        Validate a prediction against actual usage.
        
        Args:
            prediction (dict): Original prediction
            actual_usage (float): Actual contingency usage percentage
            
        Returns:
            dict: Validation metrics
        """
        if prediction is None:
            return {'error': 'No prediction to validate'}
        
        predicted_percentage = prediction.get('predicted_percentage', 0)
        confidence_score = prediction.get('confidence_score', 0)
        
        # Calculate accuracy metrics
        absolute_error = abs(predicted_percentage - actual_usage)
        relative_error = absolute_error / actual_usage if actual_usage != 0 else float('inf')
        
        # Check if actual falls within confidence intervals
        intervals = prediction.get('confidence_intervals', {})
        within_intervals = (
            intervals.get('lower', 0) <= actual_usage <= intervals.get('upper', 100)
        )
        
        return {
            'absolute_error': absolute_error,
            'relative_error': relative_error,
            'predicted': predicted_percentage,
            'actual': actual_usage,
            'confidence_score': confidence_score,
            'within_confidence_intervals': within_intervals,
            'accuracy_rating': self._calculate_accuracy_rating(absolute_error)
        }
    
    def _calculate_accuracy_rating(self, absolute_error: float) -> str:
        """
        Calculate a qualitative accuracy rating based on absolute error.
        
        Args:
            absolute_error (float): Absolute error in percentage points
            
        Returns:
            str: Accuracy rating
        """
        if absolute_error <= 5:
            return 'Excellent'
        elif absolute_error <= 10:
            return 'Good'
        elif absolute_error <= 20:
            return 'Fair'
        else:
            return 'Poor'
