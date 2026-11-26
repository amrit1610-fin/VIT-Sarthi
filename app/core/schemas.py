# app/core/schemas.py
from pydantic import BaseModel, Field, validator
from typing import Dict, Any, Optional, List

class StudentDemographics(BaseModel):
    state: str = Field(..., description="Student's home state")
    board: str = Field(..., description="12th grade educational board (e.g., CBSE, ICSE, State)")
    school_type: str = Field(..., description="Public, Private, etc.")
    learning_style: str = Field(..., description="Visual, Auditory, Reading/Writing, Kinesthetic")

class ExtractedMarks(BaseModel):
    math: float = Field(..., ge=0, le=100)
    physics: float = Field(..., ge=0, le=100)
    chemistry: Optional[float] = Field(None, ge=0, le=100)
    english: Optional[float] = Field(None, ge=0, le=100)
    computer_science: Optional[float] = Field(None, ge=0, le=100)

class RiskPredictionOutput(BaseModel):
    student_id: str
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    risk_category: str = Field(..., description="Safe, Monitor, or At-Risk")
    shap_reasoning: Dict[str, Any] = Field(..., description="Human-readable explanation of risk factors")
    prescribed_plan: str = Field(..., description="Initial Day 1 bridging study plan")


class MidSemesterMetrics(BaseModel):
    attendance_pct: float = Field(..., ge=0.0, le=100.0, description="Current attendance percentage")
    cat1_score: Optional[float] = Field(None, ge=0.0, le=100.0, description="Continuous Assessment Test 1 Score")
    cat2_score: Optional[float] = Field(None, ge=0.0, le=100.0, description="Continuous Assessment Test 2 Score")

class DynamicRiskAlert(BaseModel):
    student_id: str
    previous_risk_category: str = Field(..., description="Phase 1 Risk Category")
    current_risk_category: str = Field(..., description="Phase 2 Risk Category")
    risk_delta: float = Field(..., description="Change in risk probability (+ means higher risk)")
    urgent_alert: bool = Field(..., description="Flag triggered if risk spikes significantly")
    shap_reasoning: Dict[str, Any] = Field(..., description="Explains exactly WHICH live metric caused the shift")


class SemesterGroundTruth(BaseModel):
    student_id: str
    final_grade: float = Field(..., ge=0.0, le=100.0)
    actual_failure: int = Field(..., description="1 if the student failed/dropped out, 0 if passed")
    predicted_risk_prob: float = Field(..., description="The risk probability our model predicted at mid-semester")

class RetrainingReport(BaseModel):
    total_students_evaluated: int
    net_reward_score: float
    true_positives: int
    false_negatives: int
    retraining_status: str


class SkillGuidanceRequest(BaseModel):
    student_id: str
    career_interest: str = Field(..., description="E.g., 'Web Development', 'Data Science', 'Cloud Computing'")

class SkillRoadmap(BaseModel):
    student_id: str
    base_interest: str
    trending_skills: List[str] = Field(..., description="Live skills extracted via NER")
    guidance_message: str = Field(..., description="Dynamic recommendation based on market trends")