# app/api/phase2_monitoring.py
import logging
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from functools import lru_cache

from app.core.schemas import MidSemesterMetrics, DynamicRiskAlert
from app.core.constants import STATE_SEDI_SCORES, BOARD_RIGOR_SCORES, NATIONAL_SEDI_AVG
from app.ml.models import Phase2DynamicModel
from app.db.session import get_db
from app.db.models import Student, Phase1Baseline, Phase2Metrics

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/phase2",
    tags=["Phase 2: Mid-Semester Monitoring"]
)


class Phase2Request(BaseModel):
    student_id: str
    metrics: MidSemesterMetrics


@lru_cache()
def get_dynamic_model() -> Phase2DynamicModel:
    return Phase2DynamicModel()


@router.post("/monitor", response_model=DynamicRiskAlert, status_code=status.HTTP_200_OK)
async def evaluate_mid_semester_risk(
    payload: Phase2Request,
    dynamic_model: Phase2DynamicModel = Depends(get_dynamic_model),
    db: Session = Depends(get_db)
) -> DynamicRiskAlert:
    """
    Phase 2 Workflow:
    1. Fetches Phase 1 static features and demographics from the DB.
    2. Encodes Board Rigor and State SEDI 2025-26 scores.
    3. Fuses with live collegiate behavior (Attendance, CATs) and recalculates risk.
    4. Saves the updated state to the DB and issues an urgent alert if risk spikes.
    """
    student_id = payload.student_id
    metrics = payload.metrics

    # 1. Fetch Demographics and Baseline from Database
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student record not found.")

    baseline = db.query(Phase1Baseline).filter(Phase1Baseline.student_id == student_id).first()
    if not baseline:
        raise HTTPException(status_code=404, detail="Phase 1 baseline not found for this student.")

    # Apply the same continuous SEDI & Board Rigor encoding used in Phase 1
    board_encoded = BOARD_RIGOR_SCORES.get(student.board, 0.70)
    school_type_encoded = 1 if student.school_type.lower() == "private" else 0
    state_sedi_score = STATE_SEDI_SCORES.get(student.state, NATIONAL_SEDI_AVG)

    phase1_features = {
        "math_score": baseline.math_score,
        "physics_score": baseline.physics_score,
        "cs_score": baseline.cs_score,
        "board_encoded": board_encoded,
        "school_type_encoded": school_type_encoded,
        "state_sedi_score": state_sedi_score
    }

    # 2. Predict Updated Risk
    try:
        current_prob, current_cat, risk_delta, urgent, reasoning = dynamic_model.predict_dynamic_risk(
            phase1_features=phase1_features,
            phase1_risk_prob=baseline.risk_probability,
            metrics=metrics
        )
    except Exception as e:
        logger.error(f"Phase 2 Prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dynamic monitoring engine failed."
        )

    # 3. Save Phase 2 Outcomes back to the Database
    phase2_record = Phase2Metrics(
        student_id=student_id,
        attendance_pct=metrics.attendance_pct,
        cat1_score=metrics.cat1_score,
        cat2_score=metrics.cat2_score,
        updated_risk_prob=current_prob,
        risk_category=current_cat,
        urgent_alert_triggered=urgent,
        shap_reasoning=reasoning
    )

    try:
        db.add(phase2_record)
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database commit failed during Phase 2: {e}")
        raise HTTPException(status_code=500, detail="Failed to save monitoring data to database.")

    # 4. Return Alert Schema
    return DynamicRiskAlert(
        student_id=student_id,
        previous_risk_category=baseline.risk_category,
        current_risk_category=current_cat,
        risk_delta=round(risk_delta, 4),
        urgent_alert=urgent,
        shap_reasoning=reasoning
    )