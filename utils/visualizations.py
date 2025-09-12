import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

def create_summary_charts(data: pd.DataFrame):
    """
    Create comprehensive summary charts for project data overview.
    
    Args:
        data (pd.DataFrame): Historical project data
        
    Returns:
        plotly.graph_objects.Figure: Combined summary chart
    """
    if len(data) == 0:
        # Return empty figure if no data
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Contingency Usage Distribution',
            'Project Types',
            'Budget vs Team Size',
            'Risk Factors Overview'
        ),
        specs=[[{"type": "histogram"}, {"type": "pie"}],
               [{"type": "scatter"}, {"type": "bar"}]]
    )
    
    # 1. Contingency usage histogram
    fig.add_trace(
        go.Histogram(
            x=data['contingency_used_percent'],
            nbinsx=15,
            name='Contingency Usage',
            marker_color='lightblue'
        ),
        row=1, col=1
    )
    
    # 2. Project types pie chart
    type_counts = data['project_type'].value_counts()
    fig.add_trace(
        go.Pie(
            labels=type_counts.index,
            values=type_counts.values,
            name='Project Types'
        ),
        row=1, col=2
    )
    
    # 3. Budget vs Team Size scatter
    fig.add_trace(
        go.Scatter(
            x=data['total_budget'],
            y=data['team_size'],
            mode='markers',
            marker=dict(
                size=data['contingency_used_percent'],
                color=data['contingency_used_percent'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Contingency Used (%)")
            ),
            text=data['project_name'],
            name='Projects'
        ),
        row=2, col=1
    )
    
    # 4. Risk factors overview
    risk_cols = ['weather_risk', 'complexity_risk', 'client_changes', 'supplier_risk']
    if all(col in data.columns for col in risk_cols):
        avg_risks = data[risk_cols].mean()
        fig.add_trace(
            go.Bar(
                x=[col.replace('_', ' ').title() for col in risk_cols],
                y=avg_risks.values,
                name='Average Risk Scores',
                marker_color='coral'
            ),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        height=800,
        title_text="Project Data Overview Dashboard",
        showlegend=False
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Contingency Used (%)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Total Budget ($)", row=2, col=1)
    fig.update_yaxes(title_text="Team Size", row=2, col=1)
    fig.update_xaxes(title_text="Risk Factor", row=2, col=2)
    fig.update_yaxes(title_text="Average Score", row=2, col=2)
    
    return fig

def create_trend_analysis(data: pd.DataFrame, date_column: str = 'created_date'):
    """
    Create trend analysis charts showing patterns over time.
    
    Args:
        data (pd.DataFrame): Historical project data
        date_column (str): Name of the date column
        
    Returns:
        plotly.graph_objects.Figure: Trend analysis chart
    """
    if len(data) == 0 or date_column not in data.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No time-series data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Convert to datetime if not already
    data = data.copy()
    data[date_column] = pd.to_datetime(data[date_column])
    
    # Group by month
    data['year_month'] = data[date_column].dt.to_period('M')
    monthly_data = data.groupby('year_month').agg({
        'contingency_used_percent': ['mean', 'std', 'count'],
        'total_budget': 'sum',
        'weather_risk': 'mean',
        'complexity_risk': 'mean'
    }).reset_index()
    
    # Flatten column names
    monthly_data.columns = [
        'year_month', 'avg_contingency', 'std_contingency', 'project_count',
        'total_budget', 'avg_weather_risk', 'avg_complexity_risk'
    ]
    monthly_data['year_month'] = monthly_data['year_month'].astype(str)
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            'Average Contingency Usage Over Time',
            'Project Volume and Budget Trends',
            'Risk Factor Trends'
        ),
        vertical_spacing=0.08
    )
    
    # 1. Contingency usage trend with error bars
    fig.add_trace(
        go.Scatter(
            x=monthly_data['year_month'],
            y=monthly_data['avg_contingency'],
            error_y=dict(array=monthly_data['std_contingency']),
            mode='lines+markers',
            name='Avg Contingency Usage',
            line=dict(color='blue')
        ),
        row=1, col=1
    )
    
    # 2. Project count and budget trends
    fig.add_trace(
        go.Bar(
            x=monthly_data['year_month'],
            y=monthly_data['project_count'],
            name='Project Count',
            yaxis='y2',
            marker_color='lightgreen'
        ),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=monthly_data['year_month'],
            y=monthly_data['total_budget'],
            mode='lines+markers',
            name='Total Budget',
            line=dict(color='red'),
            yaxis='y3'
        ),
        row=2, col=1
    )
    
    # 3. Risk factor trends
    fig.add_trace(
        go.Scatter(
            x=monthly_data['year_month'],
            y=monthly_data['avg_weather_risk'],
            mode='lines+markers',
            name='Weather Risk',
            line=dict(color='orange')
        ),
        row=3, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=monthly_data['year_month'],
            y=monthly_data['avg_complexity_risk'],
            mode='lines+markers',
            name='Complexity Risk',
            line=dict(color='purple')
        ),
        row=3, col=1
    )
    
    # Update layout
    fig.update_layout(height=900, title_text="Time Series Analysis")
    fig.update_xaxes(title_text="Month", row=3, col=1)
    fig.update_yaxes(title_text="Contingency (%)", row=1, col=1)
    fig.update_yaxes(title_text="Count / Budget ($)", row=2, col=1)
    fig.update_yaxes(title_text="Risk Score", row=3, col=1)
    
    return fig

def create_correlation_matrix(data: pd.DataFrame, columns: list = None):
    """
    Create an interactive correlation matrix heatmap.
    
    Args:
        data (pd.DataFrame): Data for correlation analysis
        columns (list): Specific columns to include, if None uses numeric columns
        
    Returns:
        plotly.graph_objects.Figure: Correlation matrix heatmap
    """
    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available for correlation analysis",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Select numeric columns if not specified
    if columns is None:
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        # Remove ID or name columns
        columns = [col for col in numeric_columns if not any(x in col.lower() for x in ['id', 'name', 'date'])]
    
    # Filter existing columns
    columns = [col for col in columns if col in data.columns]
    
    if len(columns) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Insufficient numeric columns for correlation analysis",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Calculate correlation matrix
    corr_matrix = data[columns].corr()
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=[col.replace('_', ' ').title() for col in corr_matrix.columns],
        y=[col.replace('_', ' ').title() for col in corr_matrix.index],
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Correlation Matrix of Project Variables",
        xaxis_title="Variables",
        yaxis_title="Variables",
        height=600
    )
    
    return fig

def create_distribution_charts(data: pd.DataFrame, target_column: str = 'contingency_used_percent'):
    """
    Create distribution analysis charts for the target variable.
    
    Args:
        data (pd.DataFrame): Data for analysis
        target_column (str): Column to analyze distribution for
        
    Returns:
        plotly.graph_objects.Figure: Distribution analysis charts
    """
    if len(data) == 0 or target_column not in data.columns:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No data available for {target_column}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Distribution Histogram',
            'Box Plot by Project Type',
            'Q-Q Plot (Normal Distribution)',
            'Cumulative Distribution'
        ),
        specs=[[{"type": "histogram"}, {"type": "box"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    values = data[target_column].dropna()
    
    # 1. Histogram with normal curve overlay
    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=20,
            name='Distribution',
            histnorm='probability density',
            marker_color='lightblue',
            opacity=0.7
        ),
        row=1, col=1
    )
    
    # Add normal distribution overlay
    x_range = np.linspace(values.min(), values.max(), 100)
    normal_curve = (1/np.sqrt(2*np.pi*values.var())) * np.exp(-0.5*((x_range - values.mean())/values.std())**2)
    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=normal_curve,
            mode='lines',
            name='Normal Distribution',
            line=dict(color='red', dash='dash')
        ),
        row=1, col=1
    )
    
    # 2. Box plot by project type
    if 'project_type' in data.columns:
        for project_type in data['project_type'].unique():
            type_data = data[data['project_type'] == project_type][target_column]
            fig.add_trace(
                go.Box(
                    y=type_data,
                    name=project_type,
                    boxpoints='outliers'
                ),
                row=1, col=2
            )
    
    # 3. Q-Q plot against normal distribution
    sorted_values = np.sort(values)
    n = len(sorted_values)
    theoretical_quantiles = np.sort(np.random.normal(values.mean(), values.std(), n))
    
    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=sorted_values,
            mode='markers',
            name='Q-Q Plot',
            marker=dict(color='green')
        ),
        row=2, col=1
    )
    
    # Add reference line for perfect normal distribution
    min_val = min(theoretical_quantiles.min(), sorted_values.min())
    max_val = max(theoretical_quantiles.max(), sorted_values.max())
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Normal',
            line=dict(color='red', dash='dash')
        ),
        row=2, col=1
    )
    
    # 4. Cumulative distribution
    sorted_values = np.sort(values)
    cumulative_prob = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    
    fig.add_trace(
        go.Scatter(
            x=sorted_values,
            y=cumulative_prob,
            mode='lines',
            name='Empirical CDF',
            line=dict(color='blue')
        ),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        height=800,
        title_text=f"Distribution Analysis: {target_column.replace('_', ' ').title()}",
        showlegend=True
    )
    
    # Update axes
    fig.update_xaxes(title_text=target_column.replace('_', ' ').title(), row=1, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_yaxes(title_text=target_column.replace('_', ' ').title(), row=1, col=2)
    fig.update_xaxes(title_text="Theoretical Quantiles", row=2, col=1)
    fig.update_yaxes(title_text="Sample Quantiles", row=2, col=1)
    fig.update_xaxes(title_text=target_column.replace('_', ' ').title(), row=2, col=2)
    fig.update_yaxes(title_text="Cumulative Probability", row=2, col=2)
    
    return fig

def create_budget_analysis_chart(data: pd.DataFrame):
    """
    Create comprehensive budget analysis visualization.
    
    Args:
        data (pd.DataFrame): Project data with budget information
        
    Returns:
        plotly.graph_objects.Figure: Budget analysis chart
    """
    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="No budget data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Create budget categories
    data = data.copy()
    data['budget_category'] = pd.cut(
        data['total_budget'],
        bins=3,
        labels=['Small Budget', 'Medium Budget', 'Large Budget']
    )
    
    # Calculate budget efficiency metrics
    data['contingency_efficiency'] = (data['contingency_budget'] - data['contingency_used']) / data['contingency_budget'] * 100
    data['budget_utilization'] = data['contingency_used'] / data['contingency_budget'] * 100
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Budget vs Contingency Usage',
            'Budget Efficiency by Category',
            'Contingency Utilization Distribution',
            'Budget Performance Over Time'
        )
    )
    
    # 1. Budget vs Contingency scatter
    fig.add_trace(
        go.Scatter(
            x=data['total_budget'],
            y=data['contingency_used_percent'],
            mode='markers',
            marker=dict(
                size=8,
                color=data['team_size'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Team Size", x=1.1)
            ),
            text=data['project_name'],
            name='Projects'
        ),
        row=1, col=1
    )
    
    # 2. Budget efficiency by category
    budget_efficiency = data.groupby('budget_category')['contingency_efficiency'].mean().reset_index()
    fig.add_trace(
        go.Bar(
            x=budget_efficiency['budget_category'],
            y=budget_efficiency['contingency_efficiency'],
            name='Efficiency %',
            marker_color='lightcoral'
        ),
        row=1, col=2
    )
    
    # 3. Utilization distribution
    fig.add_trace(
        go.Histogram(
            x=data['budget_utilization'],
            nbinsx=15,
            name='Utilization Distribution',
            marker_color='lightgreen'
        ),
        row=2, col=1
    )
    
    # 4. Performance over time (if date column exists)
    if 'created_date' in data.columns:
        data['month'] = pd.to_datetime(data['created_date']).dt.to_period('M')
        monthly_performance = data.groupby('month')['contingency_efficiency'].mean().reset_index()
        monthly_performance['month'] = monthly_performance['month'].astype(str)
        
        fig.add_trace(
            go.Scatter(
                x=monthly_performance['month'],
                y=monthly_performance['contingency_efficiency'],
                mode='lines+markers',
                name='Monthly Efficiency',
                line=dict(color='blue')
            ),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        height=800,
        title_text="Budget Analysis Dashboard",
        showlegend=False
    )
    
    # Update axes
    fig.update_xaxes(title_text="Total Budget ($)", row=1, col=1)
    fig.update_yaxes(title_text="Contingency Used (%)", row=1, col=1)
    fig.update_xaxes(title_text="Budget Category", row=1, col=2)
    fig.update_yaxes(title_text="Efficiency (%)", row=1, col=2)
    fig.update_xaxes(title_text="Utilization (%)", row=2, col=1)
    fig.update_yaxes(title_text="Count", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=2, col=2)
    fig.update_yaxes(title_text="Efficiency (%)", row=2, col=2)
    
    return fig

def create_performance_metrics_chart(data: pd.DataFrame):
    """
    Create a comprehensive performance metrics visualization.
    
    Args:
        data (pd.DataFrame): Project performance data
        
    Returns:
        plotly.graph_objects.Figure: Performance metrics chart
    """
    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="No performance data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, xanchor='center', yanchor='middle',
            showarrow=False, font=dict(size=16)
        )
        return fig
    
    # Calculate performance metrics
    data = data.copy()
    
    # Schedule performance
    if 'actual_duration' in data.columns and 'planned_duration' in data.columns:
        data['schedule_variance'] = ((data['actual_duration'] - data['planned_duration']) / data['planned_duration']) * 100
        data['on_time'] = data['actual_duration'] <= data['planned_duration']
    
    # Cost performance
    data['cost_variance'] = data['contingency_used_percent']
    data['under_budget'] = data['contingency_used_percent'] < 50  # Assuming 50% as threshold
    
    # Create performance dashboard
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Schedule vs Cost Performance',
            'Performance by Project Type',
            'Success Rate Metrics',
            'Performance Trends'
        ),
        specs=[[{"type": "scatter"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "scatter"}]]
    )
    
    # 1. Schedule vs Cost performance scatter
    if 'schedule_variance' in data.columns:
        fig.add_trace(
            go.Scatter(
                x=data['schedule_variance'],
                y=data['cost_variance'],
                mode='markers',
                marker=dict(
                    size=10,
                    color=data['team_size'],
                    colorscale='RdYlGn_r',
                    showscale=True
                ),
                text=data['project_name'],
                name='Projects'
            ),
            row=1, col=1
        )
        
        # Add quadrant lines
        fig.add_hline(y=50, line_dash="dash", line_color="gray", row=1, col=1)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", row=1, col=1)
    
    # 2. Performance by project type
    type_performance = data.groupby('project_type').agg({
        'contingency_used_percent': 'mean',
        'schedule_variance': 'mean' if 'schedule_variance' in data.columns else lambda x: 0
    }).reset_index()
    
    fig.add_trace(
        go.Bar(
            x=type_performance['project_type'],
            y=type_performance['contingency_used_percent'],
            name='Avg Cost Variance',
            marker_color='lightblue'
        ),
        row=1, col=2
    )
    
    # 3. Success rate metrics
    if 'on_time' in data.columns and 'under_budget' in data.columns:
        success_metrics = {
            'On Time': data['on_time'].mean() * 100,
            'Under Budget': data['under_budget'].mean() * 100,
            'Both': (data['on_time'] & data['under_budget']).mean() * 100
        }
        
        fig.add_trace(
            go.Bar(
                x=list(success_metrics.keys()),
                y=list(success_metrics.values()),
                name='Success Rates',
                marker_color=['green', 'blue', 'gold']
            ),
            row=2, col=1
        )
    
    # 4. Performance trends over time
    if 'created_date' in data.columns:
        data['month'] = pd.to_datetime(data['created_date']).dt.to_period('M')
        monthly_trends = data.groupby('month').agg({
            'contingency_used_percent': 'mean',
            'schedule_variance': 'mean' if 'schedule_variance' in data.columns else lambda x: 0
        }).reset_index()
        monthly_trends['month'] = monthly_trends['month'].astype(str)
        
        fig.add_trace(
            go.Scatter(
                x=monthly_trends['month'],
                y=monthly_trends['contingency_used_percent'],
                mode='lines+markers',
                name='Cost Performance',
                line=dict(color='red')
            ),
            row=2, col=2
        )
        
        if 'schedule_variance' in monthly_trends.columns:
            fig.add_trace(
                go.Scatter(
                    x=monthly_trends['month'],
                    y=monthly_trends['schedule_variance'],
                    mode='lines+markers',
                    name='Schedule Performance',
                    line=dict(color='blue'),
                    yaxis='y2'
                ),
                row=2, col=2
            )
    
    # Update layout
    fig.update_layout(
        height=800,
        title_text="Project Performance Dashboard"
    )
    
    # Update axes
    if 'schedule_variance' in data.columns:
        fig.update_xaxes(title_text="Schedule Variance (%)", row=1, col=1)
        fig.update_yaxes(title_text="Cost Variance (%)", row=1, col=1)
    fig.update_xaxes(title_text="Project Type", row=1, col=2)
    fig.update_yaxes(title_text="Average Performance", row=1, col=2)
    fig.update_xaxes(title_text="Metric", row=2, col=1)
    fig.update_yaxes(title_text="Success Rate (%)", row=2, col=1)
    fig.update_xaxes(title_text="Month", row=2, col=2)
    fig.update_yaxes(title_text="Performance Score", row=2, col=2)
    
    return fig
