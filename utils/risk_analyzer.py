import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
from typing import Dict, List, Tuple, Any
import streamlit as st

class RiskAnalyzer:
    """Comprehensive risk analysis for construction projects."""
    
    def __init__(self):
        """Initialize the risk analyzer."""
        self.risk_factors = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
        self.risk_weights = {
            'weather_risk': 0.2,
            'complexity_risk': 0.3,
            'client_changes': 0.3,
            'supplier_risk': 0.2
        }
    
    def calculate_composite_risk_score(self, project_data: Dict[str, Any]) -> float:
        """
        Calculate a weighted composite risk score for a project.
        
        Args:
            project_data (dict): Project data containing risk factors
            
        Returns:
            float: Composite risk score (1-10)
        """
        composite_score = 0
        total_weight = 0
        
        for factor, weight in self.risk_weights.items():
            if factor in project_data and project_data[factor] is not None:
                composite_score += project_data[factor] * weight
                total_weight += weight
        
        if total_weight > 0:
            return composite_score / total_weight
        else:
            return 5.0  # Default middle score if no risk data
    
    def analyze_risk_correlations(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Analyze correlations between risk factors and contingency usage.
        
        Args:
            data (pd.DataFrame): Historical project data
            
        Returns:
            dict: Risk factor correlations with contingency usage
        """
        if len(data) == 0:
            return {}
        
        correlations = {}
        target_column = 'contingency_used_percent'
        
        if target_column not in data.columns:
            return {}
        
        for factor in self.risk_factors:
            if factor in data.columns:
                # Calculate Pearson correlation
                corr_coef = data[factor].corr(data[target_column])
                if not np.isnan(corr_coef):
                    correlations[factor] = corr_coef
        
        return correlations
    
    def perform_risk_clustering(self, data: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
        """
        Perform clustering analysis on projects based on risk profiles.
        
        Args:
            data (pd.DataFrame): Historical project data
            n_clusters (int): Number of clusters to create
            
        Returns:
            pd.DataFrame: Data with cluster assignments
        """
        if len(data) == 0 or len(data) < n_clusters:
            return data
        
        # Prepare risk factor data
        risk_data = data[self.risk_factors].copy()
        
        # Check if all risk factors exist
        missing_factors = [factor for factor in self.risk_factors if factor not in risk_data.columns]
        if missing_factors:
            return data
        
        # Handle missing values
        risk_data = risk_data.fillna(5)  # Fill with middle risk score
        
        # Standardize the data
        scaler = StandardScaler()
        risk_scaled = scaler.fit_transform(risk_data)
        
        # Perform K-means clustering
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(risk_scaled)
            
            # Add cluster labels to data
            data_with_clusters = data.copy()
            data_with_clusters['risk_cluster'] = cluster_labels
            
            # Calculate cluster characteristics
            cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
            cluster_names = []
            
            for i, center in enumerate(cluster_centers):
                avg_risk = np.mean(center)
                if avg_risk <= 3:
                    cluster_names.append(f"Low Risk (Cluster {i})")
                elif avg_risk <= 6:
                    cluster_names.append(f"Medium Risk (Cluster {i})")
                else:
                    cluster_names.append(f"High Risk (Cluster {i})")
            
            # Map cluster numbers to names
            cluster_mapping = {i: cluster_names[i] for i in range(n_clusters)}
            data_with_clusters['risk_cluster_name'] = data_with_clusters['risk_cluster'].map(cluster_mapping)
            
            return data_with_clusters
            
        except Exception as e:
            # Return original data if clustering fails
            return data
    
    def calculate_risk_impact_matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate risk impact matrix showing impact of different risk levels.
        
        Args:
            data (pd.DataFrame): Historical project data
            
        Returns:
            pd.DataFrame: Risk impact matrix
        """
        if len(data) == 0:
            return pd.DataFrame()
        
        impact_matrix = []
        
        for factor in self.risk_factors:
            if factor not in data.columns:
                continue
            
            factor_analysis = {}
            factor_analysis['risk_factor'] = factor.replace('_', ' ').title()
            
            # Calculate impact at different risk levels
            for level, (min_val, max_val, level_name) in [
                (1, 3, 'Low'),
                (4, 6, 'Medium'), 
                (7, 10, 'High')
            ]:
                level_data = data[
                    (data[factor] >= min_val) & (data[factor] <= max_val)
                ]['contingency_used_percent']
                
                if len(level_data) > 0:
                    factor_analysis[f'{level_name}_Risk_Avg'] = level_data.mean()
                    factor_analysis[f'{level_name}_Risk_Count'] = len(level_data)
                else:
                    factor_analysis[f'{level_name}_Risk_Avg'] = 0
                    factor_analysis[f'{level_name}_Risk_Count'] = 0
            
            # Calculate overall statistics
            factor_analysis['correlation'] = data[factor].corr(data['contingency_used_percent'])
            factor_analysis['high_low_diff'] = factor_analysis['High_Risk_Avg'] - factor_analysis['Low_Risk_Avg']
            
            impact_matrix.append(factor_analysis)
        
        return pd.DataFrame(impact_matrix)
    
    def generate_risk_recommendations(self, project_data: Dict[str, Any], historical_data: pd.DataFrame) -> List[str]:
        """
        Generate risk mitigation recommendations based on project profile.
        
        Args:
            project_data (dict): Current project data
            historical_data (pd.DataFrame): Historical project data
            
        Returns:
            list: Risk mitigation recommendations
        """
        recommendations = []
        
        # Calculate composite risk
        composite_risk = self.calculate_composite_risk_score(project_data)
        
        # General risk level recommendations
        if composite_risk >= 7:
            recommendations.append("⚠️ HIGH RISK PROJECT: Implement enhanced risk monitoring and frequent reviews")
            recommendations.append("💰 Consider increasing contingency budget by 20-30%")
            recommendations.append("👥 Assign experienced project manager and senior team members")
        elif composite_risk >= 5:
            recommendations.append("⚡ MEDIUM RISK PROJECT: Standard risk management protocols apply")
            recommendations.append("📊 Implement regular risk assessment checkpoints")
        else:
            recommendations.append("✅ LOW RISK PROJECT: Standard contingency management sufficient")
        
        # Specific risk factor recommendations
        for factor in self.risk_factors:
            if factor in project_data:
                risk_value = project_data[factor]
                
                if risk_value >= 7:  # High risk
                    if factor == 'weather_risk':
                        recommendations.append("🌦️ Weather: Schedule critical activities during favorable seasons, have weather contingency plans")
                    elif factor == 'complexity_risk':
                        recommendations.append("🔧 Complexity: Invest in detailed planning, consider phased delivery, ensure technical expertise")
                    elif factor == 'client_changes':
                        recommendations.append("📝 Client Changes: Establish strict change control process, educate client on cost impacts")
                    elif factor == 'supplier_risk':
                        recommendations.append("🏭 Suppliers: Identify backup suppliers, negotiate flexible contracts, implement supplier monitoring")
        
        # Historical pattern recommendations
        if len(historical_data) > 0:
            similar_projects = self._find_similar_projects(project_data, historical_data)
            if len(similar_projects) > 0:
                avg_contingency = similar_projects['contingency_used_percent'].mean()
                if avg_contingency > 50:
                    recommendations.append(f"📈 Historical Analysis: Similar projects used {avg_contingency:.1f}% contingency on average - plan accordingly")
                
                # Check for common failure patterns
                high_usage_projects = similar_projects[similar_projects['contingency_used_percent'] > 75]
                if len(high_usage_projects) > 0:
                    recommendations.append("⚠️ Risk Pattern: Similar projects show tendency for high contingency usage - implement strict cost controls")
        
        # Budget-based recommendations
        if 'total_budget' in project_data:
            budget = project_data['total_budget']
            if budget > 10000000:  # Large project
                recommendations.append("🏗️ Large Project: Implement formal risk management framework (ISO 31000)")
                recommendations.append("📋 Consider hiring dedicated risk manager for project duration")
            elif budget < 500000:  # Small project
                recommendations.append("💼 Small Project: Focus on top 3 risks, use simplified risk tracking")
        
        return recommendations[:8]  # Limit to 8 recommendations
    
    def _find_similar_projects(self, target_project: Dict[str, Any], historical_data: pd.DataFrame) -> pd.DataFrame:
        """
        Find historically similar projects based on key characteristics.
        
        Args:
            target_project (dict): Target project data
            historical_data (pd.DataFrame): Historical project data
            
        Returns:
            pd.DataFrame: Similar projects
        """
        similar = historical_data.copy()
        
        # Filter by project type
        if 'project_type' in target_project and 'project_type' in similar.columns:
            similar = similar[similar['project_type'] == target_project['project_type']]
        
        # Filter by budget range (within 2x range)
        if 'total_budget' in target_project and 'total_budget' in similar.columns:
            budget = target_project['total_budget']
            similar = similar[
                (similar['total_budget'] >= budget * 0.5) & 
                (similar['total_budget'] <= budget * 2.0)
            ]
        
        # Filter by similar risk profile (within 2 points)
        target_composite = self.calculate_composite_risk_score(target_project)
        
        if len(similar) > 0:
            similar['composite_risk'] = similar.apply(
                lambda row: self.calculate_composite_risk_score(row.to_dict()), axis=1
            )
            similar = similar[
                abs(similar['composite_risk'] - target_composite) <= 2
            ]
        
        return similar
    
    def perform_monte_carlo_risk_simulation(self, project_data: Dict[str, Any], 
                                          historical_data: pd.DataFrame, 
                                          n_simulations: int = 1000) -> Dict[str, Any]:
        """
        Perform Monte Carlo simulation for risk-based contingency estimation.
        
        Args:
            project_data (dict): Project parameters
            historical_data (pd.DataFrame): Historical data for distribution fitting
            n_simulations (int): Number of simulation runs
            
        Returns:
            dict: Simulation results with statistics
        """
        if len(historical_data) == 0:
            return {}
        
        try:
            # Get similar projects for distribution estimation
            similar_projects = self._find_similar_projects(project_data, historical_data)
            
            if len(similar_projects) < 3:
                similar_projects = historical_data  # Use all data if too few similar projects
            
            # Fit distribution to historical contingency usage
            contingency_values = similar_projects['contingency_used_percent'].dropna()
            
            if len(contingency_values) < 3:
                return {}
            
            # Estimate distribution parameters
            mean_contingency = contingency_values.mean()
            std_contingency = contingency_values.std()
            
            # Adjust mean based on risk factors
            composite_risk = self.calculate_composite_risk_score(project_data)
            risk_adjustment = (composite_risk - 5) * 5  # 5% adjustment per risk point above/below 5
            adjusted_mean = mean_contingency + risk_adjustment
            
            # Generate random samples
            np.random.seed(42)  # For reproducible results
            simulated_values = np.random.normal(adjusted_mean, std_contingency, n_simulations)
            
            # Ensure values are within reasonable bounds
            simulated_values = np.clip(simulated_values, 0, 100)
            
            # Calculate statistics
            results = {
                'mean': np.mean(simulated_values),
                'median': np.median(simulated_values),
                'std': np.std(simulated_values),
                'min': np.min(simulated_values),
                'max': np.max(simulated_values),
                'percentile_5': np.percentile(simulated_values, 5),
                'percentile_25': np.percentile(simulated_values, 25),
                'percentile_75': np.percentile(simulated_values, 75),
                'percentile_95': np.percentile(simulated_values, 95),
                'probability_over_50': np.mean(simulated_values > 50) * 100,
                'probability_over_75': np.mean(simulated_values > 75) * 100,
                'simulated_values': simulated_values,
                'n_simulations': n_simulations,
                'base_mean': mean_contingency,
                'risk_adjustment': risk_adjustment
            }
            
            return results
            
        except Exception as e:
            return {}
    
    def create_risk_assessment_report(self, project_data: Dict[str, Any], 
                                    historical_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Create a comprehensive risk assessment report.
        
        Args:
            project_data (dict): Current project data
            historical_data (pd.DataFrame): Historical project data
            
        Returns:
            dict: Comprehensive risk assessment report
        """
        report = {}
        
        # Basic risk metrics
        report['composite_risk_score'] = self.calculate_composite_risk_score(project_data)
        report['risk_level'] = self._get_risk_level_description(report['composite_risk_score'])
        
        # Individual risk factor analysis
        report['risk_factors'] = {}
        for factor in self.risk_factors:
            if factor in project_data:
                report['risk_factors'][factor] = {
                    'score': project_data[factor],
                    'level': self._get_risk_level_description(project_data[factor]),
                    'weight': self.risk_weights.get(factor, 0.25)
                }
        
        # Historical comparison
        if len(historical_data) > 0:
            similar_projects = self._find_similar_projects(project_data, historical_data)
            
            report['historical_comparison'] = {
                'similar_projects_count': len(similar_projects),
                'avg_contingency_usage': similar_projects['contingency_used_percent'].mean() if len(similar_projects) > 0 else None,
                'avg_risk_score': np.mean([
                    self.calculate_composite_risk_score(row.to_dict()) 
                    for _, row in similar_projects.iterrows()
                ]) if len(similar_projects) > 0 else None
            }
            
            # Risk correlations
            report['risk_correlations'] = self.analyze_risk_correlations(historical_data)
        
        # Monte Carlo simulation
        simulation_results = self.perform_monte_carlo_risk_simulation(project_data, historical_data)
        if simulation_results:
            report['monte_carlo_simulation'] = {
                'expected_contingency': simulation_results['mean'],
                'confidence_interval_90': [
                    simulation_results['percentile_5'],
                    simulation_results['percentile_95']
                ],
                'probability_high_usage': simulation_results['probability_over_50']
            }
        
        # Recommendations
        report['recommendations'] = self.generate_risk_recommendations(project_data, historical_data)
        
        # Risk mitigation priorities
        report['mitigation_priorities'] = self._identify_mitigation_priorities(project_data)
        
        return report
    
    def _get_risk_level_description(self, risk_score: float) -> str:
        """
        Convert numeric risk score to descriptive level.
        
        Args:
            risk_score (float): Risk score (1-10)
            
        Returns:
            str: Risk level description
        """
        if risk_score <= 3:
            return "Low"
        elif risk_score <= 6:
            return "Medium"
        elif risk_score <= 8:
            return "High"
        else:
            return "Very High"
    
    def _identify_mitigation_priorities(self, project_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Identify risk mitigation priorities based on scores and weights.
        
        Args:
            project_data (dict): Project data with risk factors
            
        Returns:
            list: Prioritized risk mitigation actions
        """
        priorities = []
        
        for factor in self.risk_factors:
            if factor in project_data:
                risk_score = project_data[factor]
                weight = self.risk_weights.get(factor, 0.25)
                priority_score = risk_score * weight
                
                priorities.append({
                    'risk_factor': factor.replace('_', ' ').title(),
                    'risk_score': risk_score,
                    'weight': weight,
                    'priority_score': priority_score,
                    'priority_level': 'High' if priority_score > 2.0 else 'Medium' if priority_score > 1.0 else 'Low'
                })
        
        # Sort by priority score
        priorities.sort(key=lambda x: x['priority_score'], reverse=True)
        
        return priorities
    
    def analyze_risk_trends(self, data: pd.DataFrame, date_column: str = 'created_date') -> Dict[str, Any]:
        """
        Analyze trends in risk factors and outcomes over time.
        
        Args:
            data (pd.DataFrame): Historical project data
            date_column (str): Name of the date column
            
        Returns:
            dict: Risk trend analysis results
        """
        if len(data) == 0 or date_column not in data.columns:
            return {}
        
        # Prepare time series data
        data = data.copy()
        data[date_column] = pd.to_datetime(data[date_column])
        data['year_month'] = data[date_column].dt.to_period('M')
        
        # Calculate monthly trends
        monthly_trends = data.groupby('year_month').agg({
            'contingency_used_percent': ['mean', 'std', 'count'],
            **{factor: 'mean' for factor in self.risk_factors if factor in data.columns}
        }).reset_index()
        
        # Flatten column names
        monthly_trends.columns = ['_'.join(col).strip() if col[1] else col[0] for col in monthly_trends.columns.values]
        monthly_trends = monthly_trends.rename(columns={'year_month_': 'year_month'})
        
        # Calculate trend statistics
        trends = {}
        
        # Contingency usage trend
        if 'contingency_used_percent_mean' in monthly_trends.columns:
            contingency_values = monthly_trends['contingency_used_percent_mean'].dropna()
            if len(contingency_values) > 3:
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    range(len(contingency_values)), contingency_values
                )
                trends['contingency_usage'] = {
                    'slope': slope,
                    'r_squared': r_value**2,
                    'p_value': p_value,
                    'trend_direction': 'Increasing' if slope > 0 else 'Decreasing' if slope < 0 else 'Stable'
                }
        
        # Risk factor trends
        trends['risk_factors'] = {}
        for factor in self.risk_factors:
            factor_col = f"{factor}_mean"
            if factor_col in monthly_trends.columns:
                factor_values = monthly_trends[factor_col].dropna()
                if len(factor_values) > 3:
                    slope, intercept, r_value, p_value, std_err = stats.linregress(
                        range(len(factor_values)), factor_values
                    )
                    trends['risk_factors'][factor] = {
                        'slope': slope,
                        'r_squared': r_value**2,
                        'trend_direction': 'Increasing' if slope > 0 else 'Decreasing' if slope < 0 else 'Stable'
                    }
        
        # Seasonal patterns
        if len(data) > 12:
            data['month'] = data[date_column].dt.month
            seasonal_patterns = data.groupby('month')['contingency_used_percent'].mean()
            
            trends['seasonal_patterns'] = {
                'highest_risk_month': seasonal_patterns.idxmax(),
                'lowest_risk_month': seasonal_patterns.idxmin(),
                'seasonal_variation': seasonal_patterns.std()
            }
        
        trends['monthly_data'] = monthly_trends
        
        return trends
    
    def calculate_risk_value_at_risk(self, data: pd.DataFrame, confidence_level: float = 0.95) -> Dict[str, float]:
        """
        Calculate Value at Risk (VaR) for contingency usage at different confidence levels.
        
        Args:
            data (pd.DataFrame): Historical project data
            confidence_level (float): Confidence level for VaR calculation
            
        Returns:
            dict: VaR calculations at different confidence levels
        """
        if len(data) == 0 or 'contingency_used_percent' not in data.columns:
            return {}
        
        contingency_values = data['contingency_used_percent'].dropna()
        
        if len(contingency_values) < 10:
            return {}
        
        var_results = {}
        
        # Calculate VaR at different confidence levels
        confidence_levels = [0.90, 0.95, 0.99]
        
        for conf_level in confidence_levels:
            percentile = conf_level * 100
            var_value = np.percentile(contingency_values, percentile)
            var_results[f'VaR_{int(percentile)}'] = var_value
        
        # Calculate Expected Shortfall (Conditional VaR)
        var_95 = var_results.get('VaR_95', 0)
        tail_losses = contingency_values[contingency_values >= var_95]
        if len(tail_losses) > 0:
            var_results['Expected_Shortfall_95'] = tail_losses.mean()
        
        # Risk metrics
        var_results['mean'] = contingency_values.mean()
        var_results['std'] = contingency_values.std()
        var_results['skewness'] = stats.skew(contingency_values)
        var_results['kurtosis'] = stats.kurtosis(contingency_values)
        
        return var_results
