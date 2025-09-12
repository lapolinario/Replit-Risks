import pandas as pd
import streamlit as st
import numpy as np
from datetime import datetime, date
import json
from io import StringIO

class DataManager:
    """Manages project data storage and retrieval for the application."""
    
    def __init__(self):
        """Initialize the data manager with session state storage."""
        if 'project_data' not in st.session_state:
            st.session_state.project_data = []
    
    def add_project(self, project_data):
        """
        Add a new project to the data storage.
        
        Args:
            project_data (dict): Project information dictionary
        """
        # Ensure all required fields exist
        required_fields = [
            'project_name', 'project_type', 'total_budget', 'contingency_budget',
            'contingency_used', 'contingency_used_percent', 'planned_duration',
            'team_size', 'project_status'
        ]
        
        for field in required_fields:
            if field not in project_data:
                if field.endswith('_percent'):
                    project_data[field] = 0
                elif field in ['team_size', 'planned_duration']:
                    project_data[field] = 1
                elif 'budget' in field or 'used' in field:
                    project_data[field] = 0
                else:
                    project_data[field] = 'Unknown'
        
        # Initialize risk register if not present
        if 'project_risks' not in project_data:
            project_data['project_risks'] = []
        
        # Add timestamp if not present
        if 'created_date' not in project_data:
            project_data['created_date'] = datetime.now()
        
        st.session_state.project_data.append(project_data)
    
    def get_historical_data(self):
        """
        Get all historical project data as a pandas DataFrame.
        
        Returns:
            pd.DataFrame: Historical project data
        """
        if not st.session_state.project_data:
            return pd.DataFrame()
        
        return pd.DataFrame(st.session_state.project_data)
    
    def update_project(self, index, updated_data):
        """
        Update an existing project at the specified index.
        
        Args:
            index (int): Index of project to update
            updated_data (dict): Updated project information
        """
        if 0 <= index < len(st.session_state.project_data):
            st.session_state.project_data[index].update(updated_data)
    
    def delete_project(self, index):
        """
        Delete a project at the specified index.
        
        Args:
            index (int): Index of project to delete
        """
        if 0 <= index < len(st.session_state.project_data):
            del st.session_state.project_data[index]
    
    def clear_data(self):
        """Clear all project data."""
        st.session_state.project_data = []
    
    def get_project_statistics(self):
        """
        Get summary statistics of all projects.
        
        Returns:
            dict: Summary statistics
        """
        data = self.get_historical_data()
        if len(data) == 0:
            return {}
        
        stats = {
            'total_projects': len(data),
            'completed_projects': len(data[data['project_status'] == 'Completed']),
            'total_budget': data['total_budget'].sum(),
            'total_contingency_budget': data['contingency_budget'].sum(),
            'total_contingency_used': data['contingency_used'].sum(),
            'avg_contingency_percent': data['contingency_used_percent'].mean(),
            'median_contingency_percent': data['contingency_used_percent'].median(),
            'std_contingency_percent': data['contingency_used_percent'].std(),
            'avg_team_size': data['team_size'].mean(),
            'avg_duration': data['planned_duration'].mean(),
            'project_types': data['project_type'].value_counts().to_dict(),
            'risk_statistics': self._calculate_risk_statistics(data)
        }
        
        return stats
    
    def filter_projects(self, filters):
        """
        Filter projects based on specified criteria.
        
        Args:
            filters (dict): Filter criteria
            
        Returns:
            pd.DataFrame: Filtered project data
        """
        data = self.get_historical_data()
        if len(data) == 0:
            return data
        
        filtered_data = data.copy()
        
        # Apply filters
        if 'project_types' in filters:
            filtered_data = filtered_data[filtered_data['project_type'].isin(filters['project_types'])]
        
        if 'budget_range' in filters:
            min_budget, max_budget = filters['budget_range']
            filtered_data = filtered_data[
                (filtered_data['total_budget'] >= min_budget) &
                (filtered_data['total_budget'] <= max_budget)
            ]
        
        if 'status' in filters:
            filtered_data = filtered_data[filtered_data['project_status'].isin(filters['status'])]
        
        if 'risk_range' in filters:
            # Calculate composite risk score from risk register
            filtered_data['composite_risk'] = filtered_data.apply(
                lambda row: self._calculate_composite_risk_score(row.get('project_risks', [])), axis=1
            )
            
            min_risk, max_risk = filters['risk_range']
            filtered_data = filtered_data[
                (filtered_data['composite_risk'] >= min_risk) &
                (filtered_data['composite_risk'] <= max_risk)
            ]
        
        return filtered_data
    
    def export_data(self, format='csv'):
        """
        Export project data in specified format.
        
        Args:
            format (str): Export format ('csv', 'json')
            
        Returns:
            str: Exported data as string
        """
        data = self.get_historical_data()
        
        if format == 'csv':
            return data.to_csv(index=False)
        elif format == 'json':
            return data.to_json(orient='records', date_format='iso')
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def import_data(self, data_string, format='csv'):
        """
        Import project data from string.
        
        Args:
            data_string (str): Data to import
            format (str): Data format ('csv', 'json')
        """
        try:
            if format == 'csv':
                df = pd.read_csv(StringIO(data_string))
            elif format == 'json':
                df = pd.read_json(StringIO(data_string))
            else:
                raise ValueError(f"Unsupported import format: {format}")
            
            # Convert DataFrame to list of dictionaries and add to session state
            for _, row in df.iterrows():
                project_data = row.to_dict()
                
                # Ensure required fields and data types
                if 'contingency_used_percent' not in project_data and 'contingency_used' in project_data and 'contingency_budget' in project_data:
                    if project_data['contingency_budget'] > 0:
                        project_data['contingency_used_percent'] = (project_data['contingency_used'] / project_data['contingency_budget']) * 100
                    else:
                        project_data['contingency_used_percent'] = 0
                
                if 'created_date' not in project_data:
                    project_data['created_date'] = datetime.now()
                
                self.add_project(project_data)
                
        except Exception as e:
            raise Exception(f"Error importing data: {str(e)}")
    
    def get_similar_projects(self, target_project, similarity_threshold=0.8):
        """
        Find projects similar to the target project based on key characteristics.
        
        Args:
            target_project (dict): Project to find similarities for
            similarity_threshold (float): Similarity threshold (0-1)
            
        Returns:
            pd.DataFrame: Similar projects
        """
        data = self.get_historical_data()
        if len(data) == 0:
            return pd.DataFrame()
        
        # Define similarity factors
        similar_projects = data.copy()
        
        # Filter by project type
        if 'project_type' in target_project:
            similar_projects = similar_projects[similar_projects['project_type'] == target_project['project_type']]
        
        # Filter by budget range (within 50% of target)
        if 'total_budget' in target_project:
            budget_range = target_project['total_budget'] * 0.5
            similar_projects = similar_projects[
                abs(similar_projects['total_budget'] - target_project['total_budget']) <= budget_range
            ]
        
        # Filter by team size (within 50% of target)
        if 'team_size' in target_project:
            team_range = max(2, target_project['team_size'] * 0.5)
            similar_projects = similar_projects[
                abs(similar_projects['team_size'] - target_project['team_size']) <= team_range
            ]
        
        return similar_projects
    
    def validate_project_data(self, project_data):
        """
        Validate project data for completeness and consistency.
        
        Args:
            project_data (dict): Project data to validate
            
        Returns:
            tuple: (is_valid, error_messages)
        """
        errors = []
        
        # Required fields validation
        required_fields = ['project_name', 'project_type', 'total_budget', 'contingency_budget']
        for field in required_fields:
            if field not in project_data or not project_data[field]:
                errors.append(f"Missing required field: {field}")
        
        # Data type validation
        numeric_fields = ['total_budget', 'contingency_budget', 'contingency_used', 'team_size', 'planned_duration']
        for field in numeric_fields:
            if field in project_data:
                try:
                    float(project_data[field])
                except (ValueError, TypeError):
                    errors.append(f"Invalid numeric value for {field}")
        
        # Business logic validation
        if 'total_budget' in project_data and 'contingency_budget' in project_data:
            if project_data['contingency_budget'] > project_data['total_budget']:
                errors.append("Contingency budget cannot exceed total budget")
        
        if 'contingency_budget' in project_data and 'contingency_used' in project_data:
            if project_data['contingency_used'] > project_data['contingency_budget']:
                errors.append("Contingency used cannot exceed contingency budget")
        
        # Risk register validation
        if 'project_risks' in project_data:
            risk_validation_errors = self._validate_risk_register(project_data['project_risks'])
            errors.extend(risk_validation_errors)
        
        return len(errors) == 0, errors
    
    def add_risk_to_project(self, project_index, risk_data):
        """
        Add a risk to a specific project's risk register.
        
        Args:
            project_index (int): Index of the project
            risk_data (dict): Risk information
        """
        if 0 <= project_index < len(st.session_state.project_data):
            if 'project_risks' not in st.session_state.project_data[project_index]:
                st.session_state.project_data[project_index]['project_risks'] = []
            
            # Ensure risk has required fields
            risk_fields = {
                'risk_id': risk_data.get('risk_id', f"R{len(st.session_state.project_data[project_index]['project_risks']) + 1:03d}"),
                'risk_description': risk_data.get('risk_description', ''),
                'risk_owner': risk_data.get('risk_owner', ''),
                'risk_category': risk_data.get('risk_category', 'Other'),
                'cost_exposure': risk_data.get('cost_exposure', 0),
                'schedule_exposure': risk_data.get('schedule_exposure', 0),
                'probability_score': risk_data.get('probability_score', 3),
                'impact_score': risk_data.get('impact_score', 3),
                'mitigation_actions': risk_data.get('mitigation_actions', ''),
                'risk_status': risk_data.get('risk_status', 'Open'),
                'created_date': datetime.now()
            }
            
            # Calculate overall risk score
            risk_fields['overall_risk_score'] = risk_fields['probability_score'] * risk_fields['impact_score']
            
            st.session_state.project_data[project_index]['project_risks'].append(risk_fields)
    
    def update_risk_in_project(self, project_index, risk_index, updated_risk_data):
        """
        Update a specific risk in a project's risk register.
        
        Args:
            project_index (int): Index of the project
            risk_index (int): Index of the risk
            updated_risk_data (dict): Updated risk information
        """
        if (0 <= project_index < len(st.session_state.project_data) and
            'project_risks' in st.session_state.project_data[project_index] and
            0 <= risk_index < len(st.session_state.project_data[project_index]['project_risks'])):
            
            current_risk = st.session_state.project_data[project_index]['project_risks'][risk_index]
            current_risk.update(updated_risk_data)
            
            # Recalculate overall risk score if probability or impact changed
            if 'probability_score' in updated_risk_data or 'impact_score' in updated_risk_data:
                current_risk['overall_risk_score'] = current_risk['probability_score'] * current_risk['impact_score']
            
            current_risk['last_modified'] = datetime.now()
    
    def delete_risk_from_project(self, project_index, risk_index):
        """
        Delete a specific risk from a project's risk register.
        
        Args:
            project_index (int): Index of the project
            risk_index (int): Index of the risk
        """
        if (0 <= project_index < len(st.session_state.project_data) and
            'project_risks' in st.session_state.project_data[project_index] and
            0 <= risk_index < len(st.session_state.project_data[project_index]['project_risks'])):
            
            del st.session_state.project_data[project_index]['project_risks'][risk_index]
    
    def _calculate_risk_statistics(self, data):
        """
        Calculate risk statistics from project risk registers.
        
        Args:
            data (pd.DataFrame): Project data
            
        Returns:
            dict: Risk statistics
        """
        if len(data) == 0:
            return {}
        
        stats = {
            'total_risks': 0,
            'open_risks': 0,
            'closed_risks': 0,
            'high_risks': 0,
            'medium_risks': 0,
            'low_risks': 0,
            'total_cost_exposure': 0,
            'total_schedule_exposure': 0,
            'avg_probability': 0,
            'avg_impact': 0,
            'risk_categories': {},
            'avg_composite_risk': 0
        }
        
        all_risks = []
        for _, project in data.iterrows():
            project_risks = project.get('project_risks', [])
            if isinstance(project_risks, list):
                all_risks.extend(project_risks)
        
        if not all_risks:
            return stats
        
        stats['total_risks'] = len(all_risks)
        
        # Count by status
        for risk in all_risks:
            if risk.get('risk_status') == 'Open':
                stats['open_risks'] += 1
            elif risk.get('risk_status') == 'Closed':
                stats['closed_risks'] += 1
        
        # Risk level classification (based on overall_risk_score)
        for risk in all_risks:
            score = risk.get('overall_risk_score', 9)  # probability * impact
            if score >= 20:  # High: 4x5, 5x4, 5x5
                stats['high_risks'] += 1
            elif score >= 10:  # Medium: 3x4, 4x3, 3x5, 5x3, etc.
                stats['medium_risks'] += 1
            else:  # Low: everything else
                stats['low_risks'] += 1
        
        # Financial and schedule exposure
        stats['total_cost_exposure'] = sum(risk.get('cost_exposure', 0) for risk in all_risks)
        stats['total_schedule_exposure'] = sum(risk.get('schedule_exposure', 0) for risk in all_risks)
        
        # Average scores
        if all_risks:
            stats['avg_probability'] = sum(risk.get('probability_score', 3) for risk in all_risks) / len(all_risks)
            stats['avg_impact'] = sum(risk.get('impact_score', 3) for risk in all_risks) / len(all_risks)
        
        # Risk categories
        for risk in all_risks:
            category = risk.get('risk_category', 'Other')
            stats['risk_categories'][category] = stats['risk_categories'].get(category, 0) + 1
        
        # Average composite risk per project
        composite_scores = []
        for _, project in data.iterrows():
            composite_score = self._calculate_composite_risk_score(project.get('project_risks', []))
            composite_scores.append(composite_score)
        
        if composite_scores:
            stats['avg_composite_risk'] = sum(composite_scores) / len(composite_scores)
        
        return stats
    
    def _calculate_composite_risk_score(self, project_risks):
        """
        Calculate a composite risk score for a project based on its risk register.
        
        Args:
            project_risks (list): List of project risks
            
        Returns:
            float: Composite risk score (1-25 scale, normalized to 1-10)
        """
        if not project_risks or not isinstance(project_risks, list):
            return 5.0  # Default medium risk
        
        if len(project_risks) == 0:
            return 5.0
        
        # Calculate weighted average based on cost and schedule exposure
        total_weight = 0
        weighted_sum = 0
        
        for risk in project_risks:
            # Only consider open risks
            if risk.get('risk_status', 'Open') != 'Open':
                continue
            
            risk_score = risk.get('overall_risk_score', 9)  # probability * impact (1-25 scale)
            cost_exposure = risk.get('cost_exposure', 0)
            schedule_exposure = risk.get('schedule_exposure', 0)
            
            # Weight by impact (higher cost/schedule exposure = higher weight)
            weight = max(1, cost_exposure / 10000 + schedule_exposure)  # Base weight of 1
            
            weighted_sum += risk_score * weight
            total_weight += weight
        
        if total_weight == 0:
            return 5.0
        
        # Calculate weighted average and normalize to 1-10 scale
        weighted_average = weighted_sum / total_weight
        normalized_score = min(10.0, max(1.0, (weighted_average / 25.0) * 10.0))
        
        return normalized_score
    
    def _validate_risk_register(self, project_risks):
        """
        Validate risk register data.
        
        Args:
            project_risks (list): List of project risks
            
        Returns:
            list: List of validation error messages
        """
        errors = []
        
        if not isinstance(project_risks, list):
            errors.append("Project risks must be a list")
            return errors
        
        required_risk_fields = ['risk_id', 'risk_description', 'risk_category']
        
        for i, risk in enumerate(project_risks):
            if not isinstance(risk, dict):
                errors.append(f"Risk {i+1} must be a dictionary")
                continue
            
            # Check required fields
            for field in required_risk_fields:
                if field not in risk or not risk[field]:
                    errors.append(f"Risk {i+1}: Missing required field '{field}'")
            
            # Validate numeric fields
            numeric_fields = ['cost_exposure', 'schedule_exposure', 'probability_score', 'impact_score']
            for field in numeric_fields:
                if field in risk:
                    try:
                        value = float(risk[field])
                        if field in ['probability_score', 'impact_score'] and not (1 <= value <= 5):
                            errors.append(f"Risk {i+1}: {field} must be between 1 and 5")
                    except (ValueError, TypeError):
                        errors.append(f"Risk {i+1}: Invalid numeric value for {field}")
            
            # Validate status
            valid_statuses = ['Open', 'Closed', 'Mitigating']
            if 'risk_status' in risk and risk['risk_status'] not in valid_statuses:
                errors.append(f"Risk {i+1}: Invalid status. Must be one of {valid_statuses}")
        
        return errors
