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
            'team_size', 'weather_risk', 'complexity_risk', 'client_changes',
            'supplier_risk', 'project_status'
        ]
        
        for field in required_fields:
            if field not in project_data:
                if field.endswith('_risk') or field == 'client_changes':
                    project_data[field] = 5  # Default risk score
                elif field.endswith('_percent'):
                    project_data[field] = 0
                elif field in ['team_size', 'planned_duration']:
                    project_data[field] = 1
                elif 'budget' in field or 'used' in field:
                    project_data[field] = 0
                else:
                    project_data[field] = 'Unknown'
        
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
            'avg_risk_scores': {
                'weather': data['weather_risk'].mean(),
                'complexity': data['complexity_risk'].mean(),
                'client_changes': data['client_changes'].mean(),
                'supplier': data['supplier_risk'].mean()
            }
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
            # Calculate composite risk score
            risk_cols = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
            filtered_data['composite_risk'] = filtered_data[risk_cols].mean(axis=1)
            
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
        
        # Risk score validation
        risk_fields = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
        for field in risk_fields:
            if field in project_data:
                if not (1 <= project_data[field] <= 10):
                    errors.append(f"Risk score {field} must be between 1 and 10")
        
        return len(errors) == 0, errors
