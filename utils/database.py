"""Database utilities for the construction contingency prediction application."""

import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.postgresql import JSON

# Database setup
DATABASE_URL = os.getenv('DATABASE_URL')
if DATABASE_URL is None:
    raise ValueError("DATABASE_URL environment variable is required")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Project(Base):
    """Project table for storing construction project data."""
    __tablename__ = 'projects'
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    project_type = Column(String(100), nullable=False)
    total_budget = Column(Float, nullable=False)
    contingency_budget = Column(Float, nullable=False)
    timeline_months = Column(Float, nullable=False)
    team_size = Column(Integer, nullable=False)
    location = Column(String(255))
    complexity_score = Column(Float)
    
    # Project status and tracking
    status = Column(String(50), default='active')
    start_date = Column(DateTime)
    expected_end_date = Column(DateTime)
    actual_contingency_used = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    risk_entries = relationship("RiskEntry", back_populates="project", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="project", cascade="all, delete-orphan")

class RiskEntry(Base):
    """Risk register entries for detailed risk tracking."""
    __tablename__ = 'risk_entries'
    
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey('projects.id'), nullable=False)
    risk_id = Column(String(50), nullable=False)  # User-defined risk identifier
    description = Column(Text, nullable=False)
    category = Column(String(100))
    
    # Risk impact assessments
    cost_exposure = Column(Float, nullable=False)
    schedule_exposure = Column(Float, nullable=False)  # in months
    probability = Column(Float, nullable=False)  # 0-1 scale
    impact_score = Column(Float, nullable=False)  # 1-5 scale
    risk_score = Column(Float, nullable=False)  # probability * impact
    
    # Mitigation
    mitigation_strategy = Column(Text)
    mitigation_cost = Column(Float)
    residual_probability = Column(Float)  # after mitigation
    residual_impact = Column(Float)  # after mitigation
    
    # Status tracking
    status = Column(String(50), default='identified')  # identified, mitigated, occurred, closed
    owner = Column(String(255))
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    project = relationship("Project", back_populates="risk_entries")

class Prediction(Base):
    """AI predictions and analysis results."""
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, ForeignKey('projects.id'), nullable=False)
    
    # Prediction results
    predicted_contingency_usage = Column(Float, nullable=False)
    confidence_lower = Column(Float, nullable=False)
    confidence_upper = Column(Float, nullable=False)
    confidence_level = Column(Float, default=0.8)  # 80% confidence interval
    
    # Risk analysis
    key_risk_factors = Column(JSON)  # List of identified risk factors
    risk_impact_analysis = Column(JSON)  # Detailed risk breakdown
    
    # AI model info
    model_version = Column(String(50))
    ai_model_used = Column(String(100), default='gemini')
    prediction_method = Column(String(50))  # 'ai_enhanced', 'statistical', 'hybrid'
    
    # Recommendations
    recommendations = Column(JSON)  # List of actionable recommendations
    mitigation_suggestions = Column(JSON)  # Risk mitigation suggestions
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    is_active = Column(Boolean, default=True)  # Latest prediction for project
    
    # Relationships
    project = relationship("Project", back_populates="predictions")

class HistoricalData(Base):
    """Historical project data for ML training and analysis."""
    __tablename__ = 'historical_data'
    
    id = Column(Integer, primary_key=True, index=True)
    
    # Project information
    project_name = Column(String(255))
    project_type = Column(String(100), nullable=False)
    total_budget = Column(Float, nullable=False)
    contingency_budget = Column(Float, nullable=False)
    actual_contingency_used = Column(Float, nullable=False)
    timeline_months = Column(Float, nullable=False)
    team_size = Column(Integer, nullable=False)
    
    # Additional project characteristics
    location = Column(String(255))
    complexity_score = Column(Float)
    weather_delays = Column(Integer, default=0)
    permit_delays = Column(Integer, default=0)
    material_cost_changes = Column(Float, default=0.0)
    
    # Project outcomes
    project_success = Column(Boolean)  # On time and on budget
    completion_date = Column(DateTime)
    final_cost = Column(Float)
    
    # Risk factors (simplified for historical data)
    risk_factors = Column(JSON)  # Key risk factors that materialized
    
    # Data source and quality
    data_source = Column(String(100))  # 'manual_entry', 'csv_import', 'api_sync'
    data_quality_score = Column(Float, default=1.0)  # 0-1 scale
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    imported_at = Column(DateTime, default=datetime.utcnow)

def init_database():
    """Initialize the database by creating all tables."""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class DatabaseManager:
    """Database manager class for handling CRUD operations."""
    
    def __init__(self):
        self.engine = engine
        self.SessionLocal = SessionLocal
    
    def get_session(self):
        """Get a new database session."""
        return self.SessionLocal()
    
    # Project operations
    def create_project(self, project_data: Dict[str, Any]) -> int:
        """Create a new project and return its ID."""
        with self.get_session() as session:
            project = Project(**project_data)
            session.add(project)
            session.commit()
            session.refresh(project)
            return int(project.id)
    
    def get_project(self, project_id: int) -> Optional[Dict[str, Any]]:
        """Get project by ID."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if project:
                return self._project_to_dict(project)
            return None
    
    def get_all_projects(self) -> List[Dict[str, Any]]:
        """Get all projects."""
        with self.get_session() as session:
            projects = session.query(Project).all()
            return [self._project_to_dict(p) for p in projects]
    
    def update_project(self, project_id: int, updates: Dict[str, Any]) -> bool:
        """Update project data."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if project:
                for key, value in updates.items():
                    if hasattr(project, key):
                        setattr(project, key, value)
                setattr(project, 'updated_at', datetime.utcnow())
                session.commit()
                return True
            return False
    
    # Risk entry operations
    def add_risk_entries(self, project_id: int, risk_entries: List[Dict[str, Any]]) -> List[int]:
        """Add risk entries for a project."""
        with self.get_session() as session:
            risk_ids = []
            for entry_data in risk_entries:
                entry_data['project_id'] = project_id
                risk_entry = RiskEntry(**entry_data)
                session.add(risk_entry)
                session.flush()  # Get the ID
                risk_ids.append(risk_entry.id)
            session.commit()
            return risk_ids
    
    def get_risk_entries(self, project_id: int) -> List[Dict[str, Any]]:
        """Get all risk entries for a project."""
        with self.get_session() as session:
            entries = session.query(RiskEntry).filter(RiskEntry.project_id == project_id).all()
            return [self._risk_entry_to_dict(entry) for entry in entries]
    
    def update_risk_entry(self, entry_id: int, updates: Dict[str, Any]) -> bool:
        """Update a risk entry."""
        with self.get_session() as session:
            entry = session.query(RiskEntry).filter(RiskEntry.id == entry_id).first()
            if entry:
                for key, value in updates.items():
                    if hasattr(entry, key):
                        setattr(entry, key, value)
                setattr(entry, 'updated_at', datetime.utcnow())
                session.commit()
                return True
            return False
    
    # Prediction operations
    def save_prediction(self, project_id: int, prediction_data: Dict[str, Any]) -> int:
        """Save a prediction for a project."""
        with self.get_session() as session:
            # Mark previous predictions as inactive
            session.query(Prediction).filter(
                Prediction.project_id == project_id,
                Prediction.is_active == True
            ).update({'is_active': False})
            
            # Create new prediction
            prediction_data['project_id'] = project_id
            prediction_data['is_active'] = True
            prediction = Prediction(**prediction_data)
            session.add(prediction)
            session.commit()
            session.refresh(prediction)
            return int(prediction.id)
    
    def get_latest_prediction(self, project_id: int) -> Optional[Dict[str, Any]]:
        """Get the latest prediction for a project."""
        with self.get_session() as session:
            prediction = session.query(Prediction).filter(
                Prediction.project_id == project_id,
                Prediction.is_active == True
            ).first()
            if prediction:
                return self._prediction_to_dict(prediction)
            return None
    
    def get_prediction_history(self, project_id: int) -> List[Dict[str, Any]]:
        """Get all predictions for a project."""
        with self.get_session() as session:
            predictions = session.query(Prediction).filter(
                Prediction.project_id == project_id
            ).order_by(Prediction.created_at.desc()).all()
            return [self._prediction_to_dict(p) for p in predictions]
    
    # Historical data operations
    def add_historical_data(self, data_list: List[Dict[str, Any]]) -> List[int]:
        """Add historical data entries."""
        with self.get_session() as session:
            ids = []
            for data in data_list:
                historical = HistoricalData(**data)
                session.add(historical)
                session.flush()
                ids.append(historical.id)
            session.commit()
            return ids
    
    def get_historical_data(self, project_type: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Get historical data, optionally filtered by project type."""
        with self.get_session() as session:
            query = session.query(HistoricalData)
            if project_type:
                query = query.filter(HistoricalData.project_type == project_type)
            if limit:
                query = query.limit(limit)
            
            data = query.all()
            return [self._historical_data_to_dict(d) for d in data]
    
    def get_historical_data_for_training(self) -> pd.DataFrame:
        """Get historical data formatted for ML training."""
        historical_data = self.get_historical_data()
        if not historical_data:
            return pd.DataFrame()
        
        # Convert to DataFrame and prepare for ML
        df = pd.DataFrame(historical_data)
        
        # Calculate contingency usage percentage
        df['contingency_usage_pct'] = (df['actual_contingency_used'] / df['contingency_budget']) * 100
        
        return df
    
    # Helper methods for converting database objects to dictionaries
    def _project_to_dict(self, project: Project) -> Dict[str, Any]:
        """Convert Project object to dictionary."""
        return {
            'id': project.id,
            'name': project.name,
            'project_type': project.project_type,
            'total_budget': project.total_budget,
            'contingency_budget': project.contingency_budget,
            'timeline_months': project.timeline_months,
            'team_size': project.team_size,
            'location': project.location,
            'complexity_score': project.complexity_score,
            'status': project.status,
            'start_date': project.start_date,
            'expected_end_date': project.expected_end_date,
            'actual_contingency_used': project.actual_contingency_used,
            'created_at': project.created_at,
            'updated_at': project.updated_at
        }
    
    def _risk_entry_to_dict(self, entry: RiskEntry) -> Dict[str, Any]:
        """Convert RiskEntry object to dictionary."""
        return {
            'id': entry.id,
            'project_id': entry.project_id,
            'risk_id': entry.risk_id,
            'description': entry.description,
            'category': entry.category,
            'cost_exposure': entry.cost_exposure,
            'schedule_exposure': entry.schedule_exposure,
            'probability': entry.probability,
            'impact_score': entry.impact_score,
            'risk_score': entry.risk_score,
            'mitigation_strategy': entry.mitigation_strategy,
            'mitigation_cost': entry.mitigation_cost,
            'residual_probability': entry.residual_probability,
            'residual_impact': entry.residual_impact,
            'status': entry.status,
            'owner': entry.owner,
            'created_at': entry.created_at,
            'updated_at': entry.updated_at
        }
    
    def _prediction_to_dict(self, prediction: Prediction) -> Dict[str, Any]:
        """Convert Prediction object to dictionary."""
        return {
            'id': prediction.id,
            'project_id': prediction.project_id,
            'predicted_contingency_usage': prediction.predicted_contingency_usage,
            'confidence_lower': prediction.confidence_lower,
            'confidence_upper': prediction.confidence_upper,
            'confidence_level': prediction.confidence_level,
            'key_risk_factors': prediction.key_risk_factors,
            'risk_impact_analysis': prediction.risk_impact_analysis,
            'model_version': prediction.model_version,
            'ai_model_used': prediction.ai_model_used,
            'prediction_method': prediction.prediction_method,
            'recommendations': prediction.recommendations,
            'mitigation_suggestions': prediction.mitigation_suggestions,
            'created_at': prediction.created_at,
            'is_active': prediction.is_active
        }
    
    def _historical_data_to_dict(self, data: HistoricalData) -> Dict[str, Any]:
        """Convert HistoricalData object to dictionary."""
        return {
            'id': data.id,
            'project_name': data.project_name,
            'project_type': data.project_type,
            'total_budget': data.total_budget,
            'contingency_budget': data.contingency_budget,
            'actual_contingency_used': data.actual_contingency_used,
            'timeline_months': data.timeline_months,
            'team_size': data.team_size,
            'location': data.location,
            'complexity_score': data.complexity_score,
            'weather_delays': data.weather_delays,
            'permit_delays': data.permit_delays,
            'material_cost_changes': data.material_cost_changes,
            'project_success': data.project_success,
            'completion_date': data.completion_date,
            'final_cost': data.final_cost,
            'risk_factors': data.risk_factors,
            'data_source': data.data_source,
            'data_quality_score': data.data_quality_score,
            'created_at': data.created_at,
            'imported_at': data.imported_at
        }

# Initialize database when module is imported
try:
    init_database()
    print("Database initialized successfully")
except Exception as e:
    print(f"Database initialization error: {e}")