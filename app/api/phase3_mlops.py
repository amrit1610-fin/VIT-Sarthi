# app/api/phase3_mlops.py
import logging
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from typing import List
from functools import lru_cache
from sqlalchemy.orm import Session

from app.core.schemas import SemesterGroundTruth, RetrainingReport
from app.ml.mlops import MLOpsPipeline
from app.db.session import get_db
from app.db.models import Student, Phase1Baseline, Phase2Metrics, SemesterOutcome

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/phase3",
    tags=["Phase 3: Autonomous MLOps"]
)

@lru_cache()
def get_mlops_pipeline() -> MLOpsPipeline:
    return MLOpsPipeline()

@router.post("/evaluate-and-retrain", response_model=RetrainingReport, status_code=status.HTTP_200_OK)
async def trigger_end_of_semester_mlops(
    ground_truth: List[SemesterGroundTruth],
    mlops: MLOpsPipeline = Depends(get_mlops_pipeline),
    db: Session = Depends(get_db)
) -> RetrainingReport:
    """
    Phase 3 Workflow:
    1. Evaluates mid-semester predictions vs actual final grades using an RL reward score.
    2. Persists the ground truth to the SemesterOutcomes table.
    3. Performs an SQL JOIN to build a complete feature dataset (Demographics + Phase 1 + Phase 2).
    4. Triggers .fit() to autonomously update model weights for the next incoming class.
    """
    
    if not ground_truth:
        raise HTTPException(status_code=400, detail="Empty ground truth payload.")

    student_ids = [record.student_id for record in ground_truth]

    # 1. Calculate the Reward Score (Explainability / RL evaluation)
    try:
        report = mlops.evaluate_cohort(ground_truth)
    except Exception as e:
        logger.error(f"Failed to evaluate cohort: {e}")
        raise HTTPException(status_code=500, detail="Evaluation metric calculation failed.")

    # 2. Save Ground Truth to Database
    try:
        for gt in ground_truth:
            # Check if an outcome already exists to prevent duplicate key errors on re-runs
            existing_outcome = db.query(SemesterOutcome).filter(SemesterOutcome.student_id == gt.student_id).first()
            if not existing_outcome:
                outcome_record = SemesterOutcome(
                    student_id=gt.student_id,
                    final_grade=gt.final_grade,
                    actual_failure=gt.actual_failure
                )
                db.add(outcome_record)
        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database commit failed while saving ground truth: {e}")
        raise HTTPException(status_code=500, detail="Failed to save semester outcomes to database.")

    # 3. SQL JOIN: Fetch full historical state for the cohort
    # We join Student -> Phase1Baseline -> Phase2Metrics
    try:
        results = (
            db.query(Student, Phase1Baseline, Phase2Metrics)
            .join(Phase1Baseline, Student.id == Phase1Baseline.student_id)
            .join(Phase2Metrics, Student.id == Phase2Metrics.student_id)
            .filter(Student.id.in_(student_ids))
            .all()
        )
    except Exception as e:
        logger.error(f"Failed to fetch historical feature set from database: {e}")
        raise HTTPException(status_code=500, detail="Database query failed.")

    # 4. Construct the Pandas DataFrame for Scikit-Learn
    data_records = []
    
    # Fast lookup dictionary for ground truth labels
    gt_map = {gt.student_id: gt.actual_failure for gt in ground_truth}

    for student, baseline, metrics in results:
        # Re-apply our categorical encoding logic
        board_encoded = 1 if student.board.upper() == "CBSE" else 0
        school_type_encoded = 1 if student.school_type.lower() == "PRIVATE" else 0
        
        data_records.append({
            "student_id": student.id,
            "math_score": baseline.math_score,
            "physics_score": baseline.physics_score,
            "cs_score": baseline.cs_score,
            "board_encoded": board_encoded,
            "school_type_encoded": school_type_encoded,
            "attendance_pct": metrics.attendance_pct,
            "cat1_score": metrics.cat1_score or 0.0,
            "cat2_score": metrics.cat2_score or 0.0,
            "actual_failure": gt_map.get(student.id, 0)
        })

    features_df = pd.DataFrame(data_records)

    if features_df.empty:
        report.retraining_status = "Skipped Retraining: No complete feature sets found in DB for provided student IDs."
        return report

    # 5. Trigger Autonomous Retraining
    try:
        status_msg = mlops.ingest_and_retrain(features_df, target_column="actual_failure")
        report.retraining_status = status_msg
    except Exception as e:
        logger.error(f"Retraining pipeline failed: {e}")
        report.retraining_status = f"Retraining Failed: {str(e)}"
        # We catch instead of raising 500 so the user still receives the reward score output

    return report