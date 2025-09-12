# Overview

The Construction Contingency Predictor is a Streamlit-based web application that uses AI-powered analysis to forecast contingency usage returns in construction projects. The application provides comprehensive project data management, historical analysis, AI-driven predictions using Google's Gemini AI, risk assessment, and scenario modeling capabilities to help construction professionals make informed decisions about project contingency planning.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit multi-page application with session-based state management
- **Page Structure**: Main landing page (`app.py`) with five dedicated feature pages using Streamlit's native page routing
- **UI Components**: Form-based data input, interactive charts using Plotly, tabbed interfaces for organized feature access
- **State Management**: Streamlit session state for maintaining data persistence across page navigation

## Backend Architecture
- **Core Logic**: Modular utility classes for specialized functionality (DataManager, AIPredictor, RiskAnalyzer, Visualizations)
- **Data Processing**: Pandas-based data manipulation with NumPy for numerical computations
- **AI Integration**: Google Gemini AI via genai client for contingency predictions with structured response handling using Pydantic models
- **Analytics**: Statistical analysis using SciPy, machine learning clustering with scikit-learn for risk assessment

## Data Management
- **Storage**: In-memory storage using Streamlit session state (no persistent database)
- **Data Models**: Dictionary-based project records with standardized field validation
- **Import/Export**: CSV bulk upload functionality with data validation and error handling
- **Data Structure**: Flat relational structure with project parameters, financial data, timeline information, and risk factors

## Risk Analysis System
- **Risk Scoring**: Weighted composite risk calculation combining weather, complexity, client changes, and supplier factors
- **Correlation Analysis**: Statistical correlation between risk factors and actual contingency usage
- **Clustering**: K-means clustering for project risk categorization
- **Sensitivity Analysis**: Parameter impact assessment for scenario modeling

## Visualization Framework
- **Charting Library**: Plotly for interactive visualizations including histograms, scatter plots, correlation matrices, and trend analysis
- **Dashboard Layout**: Multi-column responsive layouts with metric cards and filtering capabilities
- **Real-time Updates**: Dynamic chart updates based on user input and data filtering

# External Dependencies

## AI Services
- **Google Gemini AI**: Primary AI service for contingency prediction generation via the `genai` Python client
- **API Authentication**: Requires GEMINI_API_KEY environment variable for service access

## Python Libraries
- **Web Framework**: Streamlit for application frontend and routing
- **Data Processing**: Pandas for data manipulation, NumPy for numerical operations
- **Visualization**: Plotly Express and Plotly Graph Objects for interactive charts
- **Machine Learning**: scikit-learn for clustering and preprocessing, SciPy for statistical analysis
- **Data Validation**: Pydantic for structured AI response parsing
- **Utilities**: Standard library modules (datetime, json, logging, io) for core functionality

## Development Environment
- **Runtime**: Python 3.x environment with pip package management
- **Session Management**: Streamlit's built-in session state for temporary data persistence
- **File Handling**: CSV import/export capabilities for bulk data operations

Note: The application currently uses in-memory storage and would benefit from persistent database integration for production deployment.