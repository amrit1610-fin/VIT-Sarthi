# app/db/models.py
import uuid
from datetime import datetime
from sqlalchemy import Column, String, Float, Integer, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from app.db.session import Base

class Student(Base):
    """Core demographic table."""
    __tablename__ = "students"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    state = Column(String, nullable=False)
    board = Column(String, nullable=False)
    school_type = Column(String, nullable=False)
    learning_style = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships mapping to our 4 phases
    phase1_baseline = relationship("Phase1Baseline", back_populates="student", uselist=False)
    phase2_metrics = relationship("Phase2Metrics", back_populates="student")
    phase3_outcomes = relationship("SemesterOutcome", back_populates="student", uselist=False)
    career_guidance = relationship("CareerGuidance", back_populates="student")

class Phase1Baseline(Base):
    """Phase 1: Stores 12th-grade OCR marks and Day 1 risk predictions."""
    __tablename__ = "phase1_baselines"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, ForeignKey("students.id"), unique=True)
    
    # OCR Extracted Features
    math_score = Column(Float, default=0.0)
    physics_score = Column(Float, default=0.0)
    cs_score = Column(Float, default=0.0)
    
    # Model A Predictions
    risk_probability = Column(Float, nullable=False)
    risk_category = Column(String, nullable=False)
    shap_reasoning = Column(JSON, nullable=False) # Stores the 3D SHAP dict
    prescribed_plan = Column(String)
    
    student = relationship("Student", back_populates="phase1_baseline")

class Phase2Metrics(Base):
    """Phase 2: Stores mid-semester collegiate metrics and dynamic risk updates."""
    __tablename__ = "phase2_metrics"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, ForeignKey("students.id"))
    
    # Live Collegiate Behavior
    attendance_pct = Column(Float, nullable=False)
    cat1_score = Column(Float)
    cat2_score = Column(Float)
    
    # Model B Dynamic Predictions
    updated_risk_prob = Column(Float, nullable=False)
    risk_category = Column(String, nullable=False)
    urgent_alert_triggered = Column(Boolean, default=False)
    shap_reasoning = Column(JSON, nullable=False) # Explains which live metric caused the shift
    recorded_at = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="phase2_metrics")

class SemesterOutcome(Base):
    """Phase 3: Stores end-of-semester ground truth for the MLOps RL Pipeline."""
    __tablename__ = "semester_outcomes"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, ForeignKey("students.id"), unique=True)
    
    final_grade = Column(Float, nullable=False)
    actual_failure = Column(Integer, nullable=False) # 1 for fail/dropout, 0 for pass
    
    student = relationship("Student", back_populates="phase3_outcomes")

class CareerGuidance(Base):
    """Phase 4: Stores NLP-generated skill roadmaps."""
    __tablename__ = "career_guidance"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    student_id = Column(String, ForeignKey("students.id"))
    
    base_interest = Column(String, nullable=False)
    trending_skills = Column(JSON, nullable=False) # List of skills extracted via spaCy
    guidance_message = Column(String, nullable=False)
    generated_at = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="career_guidance")