# app/api/phase1_enrollment.py
import json
import logging
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException, status
from pydantic import ValidationError
from sqlalchemy.orm import Session
from functools import lru_cache

from app.core.schemas import StudentDemographics, RiskPredictionOutput
from app.cv.ocr_engine import MarksheetExtractor
from app.ml.models import Phase1RiskModel
from app.db.session import get_db
from app.db.models import Student, Phase1Baseline

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/phase1",
    tags=["Phase 1: Cold-Start Enrollment"]
)


@lru_cache()
def get_ocr_engine() -> MarksheetExtractor:
    """Caches the OCR engine instance in memory."""
    return MarksheetExtractor()


@lru_cache()
def get_risk_model() -> Phase1RiskModel:
    """Caches the ML model and SHAP explainer in memory for fast inference."""
    return Phase1RiskModel()


@router.post("/enroll", response_model=RiskPredictionOutput, status_code=status.HTTP_200_OK)
async def enroll_student(
    student_id: str = Form(..., description="Unique identifier for the incoming student"),
    demographics_json: str = Form(..., description="JSON string of StudentDemographics"),
    marksheet: UploadFile = File(..., description="12th-grade marksheet file (PDF, JPEG, PNG)"),
    ocr_engine: MarksheetExtractor = Depends(get_ocr_engine),
    risk_model: Phase1RiskModel = Depends(get_risk_model),
    db: Session = Depends(get_db)
) -> RiskPredictionOutput:
    """
    Day 1 Cold-Start Workflow:
    1. Extracts 12th-grade marks via PyMuPDF (digital PDF) or EasyOCR (scanned PDF/image).
    2. Combines with demographic data (including State SEDI & Board Rigor).
    3. Predicts Sem 1 failure risk (Model A) and outputs SHAP reasoning.
    4. Persists student and Phase 1 baseline to the database for Phase 2 monitoring.
    """
    # 1. Validate File Type (Image or PDF)
    is_image = marksheet.content_type and marksheet.content_type.startswith("image/")
    is_pdf = marksheet.content_type == "application/pdf"
    if not (is_image or is_pdf):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Marksheet must be a valid PDF or image file (JPEG/PNG)."
        )

    # 2. Parse and Validate Demographics
    try:
        demo_dict = json.loads(demographics_json)
        demographics = StudentDemographics(**demo_dict)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(f"Demographics validation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid demographics data: {str(e)}"
        )

    # 3. Process Document through Hybrid Extractor
    try:
        file_bytes = await marksheet.read()
        extracted_marks = ocr_engine.process_marksheet(
            file_bytes,
            content_type=marksheet.content_type
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Document extraction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during document processing."
        )

    # 4. Predict Risk and Generate Explainability (SHAP)
    try:
        risk_prob, category, reasoning, plan = risk_model.predict_risk(
            marks=extracted_marks,
            demo=demographics
        )
    except Exception as e:
        logger.error(f"ML Prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction engine failed to process the request."
        )

    # 5. Persist Student & Phase 1 Baseline to Database (Upsert)
    try:
        student = db.query(Student).filter(Student.id == student_id).first()
        if student:
            student.state = demographics.state
            student.board = demographics.board
            student.school_type = demographics.school_type
            student.learning_style = demographics.learning_style
        else:
            db.add(Student(
                id=student_id,
                state=demographics.state,
                board=demographics.board,
                school_type=demographics.school_type,
                learning_style=demographics.learning_style
            ))

        baseline = db.query(Phase1Baseline).filter(Phase1Baseline.student_id == student_id).first()
        if baseline:
            baseline.math_score = extracted_marks.math
            baseline.physics_score = extracted_marks.physics
            baseline.cs_score = extracted_marks.computer_science or 0.0
            baseline.risk_probability = risk_prob
            baseline.risk_category = category
            baseline.shap_reasoning = reasoning
        else:
            db.add(Phase1Baseline(
                student_id=student_id,
                math_score=extracted_marks.math,
                physics_score=extracted_marks.physics,
                cs_score=extracted_marks.computer_science or 0.0,
                risk_probability=risk_prob,
                risk_category=category,
                shap_reasoning=reasoning
            ))

        db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database save failed during Phase 1: {e}")

    # 6. Return Structured Response
    return RiskPredictionOutput(
        student_id=student_id,
        risk_probability=risk_prob,
        risk_category=category,
        shap_reasoning=reasoning,
        prescribed_plan=plan
    )