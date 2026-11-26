# app/ml/models.py
import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, TYPE_CHECKING
from sklearn.ensemble import RandomForestClassifier

from app.ml.explainer import SHAPExplainer
from app.core.constants import STATE_SEDI_SCORES, BOARD_RIGOR_SCORES, NATIONAL_SEDI_AVG

# Use TYPE_CHECKING to avoid circular imports if schemas are heavy
if TYPE_CHECKING:
    from app.core.schemas import ExtractedMarks, StudentDemographics, MidSemesterMetrics


class Phase1RiskModel:
    """
    Model A: Evaluates pre-college baseline data (marks, board rigor, state SEDI)
    to predict Sem 1 failure risk. Delegates Explainable AI (XAI) to SHAPExplainer.
    """
    def __init__(self, model_path: str = "weights/phase1_model.joblib"):
        self.model_path = model_path
        self.feature_names = [
            "math_score", "physics_score", "cs_score",
            "board_encoded", "school_type_encoded", "state_sedi_score"
        ]
        self.model = self._load_or_initialize_model()
        self.explainer = SHAPExplainer(self.model)

    def _load_or_initialize_model(self) -> RandomForestClassifier:
        if os.path.exists(self.model_path):
            return joblib.load(self.model_path)
        return RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)

    def _preprocess_input(self, marks: 'ExtractedMarks', demo: 'StudentDemographics') -> pd.DataFrame:
        """Transforms Pydantic schemas into a DataFrame matching the trained model."""
        board_encoded = BOARD_RIGOR_SCORES.get(demo.board, 0.70)
        school_type_encoded = 1 if demo.school_type.lower() == "private" else 0
        state_sedi_score = STATE_SEDI_SCORES.get(demo.state, NATIONAL_SEDI_AVG)

        data = {
            "math_score": [marks.math],
            "physics_score": [marks.physics],
            "cs_score": [marks.computer_science or 0.0],
            "board_encoded": [board_encoded],
            "school_type_encoded": [school_type_encoded],
            "state_sedi_score": [state_sedi_score]
        }
        return pd.DataFrame(data, columns=self.feature_names)

    def _prescribe_plan(self, risk_prob: float, impacts: Dict[str, Any]) -> str:
        """Generates Day 1 intervention plan based on risk probability and SHAP drivers."""
        if risk_prob < 0.3:
            return "Standard Sem 1 Enrollment. No bridging required."
        elif risk_prob < 0.7:
            subject_keys = {"math_score", "physics_score", "cs_score"}
            weak_subjects = [
                k.replace("_score", "").title()
                for k, v in impacts.items()
                if v["impact_score"] > 0 and k in subject_keys
            ]
            subjects_text = ", ".join(weak_subjects) if weak_subjects else "foundational math/physics"
            return f"Monitor phase. Recommended 2-week bridging course in: {subjects_text}."
        else:
            return "High Risk Alert. Mandatory pre-semester foundational bootcamps and assigned peer mentor."

    def predict_risk(self, marks: 'ExtractedMarks', demo: 'StudentDemographics') -> Tuple[float, str, Dict[str, Any], str]:
        """Runs the prediction pipeline and returns fully explainable outputs."""
        df = self._preprocess_input(marks, demo)

        # Predict probability of class 1 (Failure/At-Risk)
        risk_probability = self.model.predict_proba(df)[0][1]

        category = "Safe"
        if risk_probability >= 0.7:
            category = "At-Risk"
        elif risk_probability >= 0.3:
            category = "Monitor"

        reasoning = self.explainer.generate_reasoning(df, self.feature_names, phase=1)
        plan = self._prescribe_plan(risk_probability, reasoning)

        return risk_probability, category, reasoning, plan


class Phase2DynamicModel:
    """
    Model B: Evaluates dynamic mid-semester risk by combining Phase 1 baseline
    with real-time collegiate behavior (Attendance, CAT scores).
    """
    def __init__(self, model_path: str = "weights/phase2_model.joblib"):
        self.model_path = model_path
        self.feature_names = [
            "math_score", "physics_score", "cs_score",
            "board_encoded", "school_type_encoded", "state_sedi_score",
            "attendance_pct", "cat1_score", "cat2_score"
        ]
        self.model = self._load_or_initialize_model()
        self.explainer = SHAPExplainer(self.model)

    def _load_or_initialize_model(self) -> RandomForestClassifier:
        if os.path.exists(self.model_path):
            return joblib.load(self.model_path)
        return RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)

    def _preprocess_input(
        self,
        phase1_features: Dict[str, float],
        metrics: 'MidSemesterMetrics'
    ) -> pd.DataFrame:
        data = {
            **phase1_features,
            "attendance_pct": [metrics.attendance_pct],
            "cat1_score": [metrics.cat1_score or 0.0],
            "cat2_score": [metrics.cat2_score or 0.0]
        }

        df = pd.DataFrame(data)
        return df[self.feature_names]

    def predict_dynamic_risk(
        self,
        phase1_features: Dict[str, float],
        phase1_risk_prob: float,
        metrics: 'MidSemesterMetrics'
    ) -> Tuple[float, str, float, bool, Dict[str, Any]]:
        """Evaluates updated risk and calculates the delta from Day 1."""
        df = self._preprocess_input(phase1_features, metrics)
        current_risk_prob = self.model.predict_proba(df)[0][1]

        risk_delta = current_risk_prob - phase1_risk_prob

        category = "Safe"
        if current_risk_prob >= 0.7:
            category = "At-Risk"
        elif current_risk_prob >= 0.35:
            category = "Monitor"

        urgent_alert = risk_delta > 0.20 or category == "At-Risk"

        reasoning = self.explainer.generate_reasoning(df, self.feature_names, phase=2)

        return current_risk_prob, category, risk_delta, urgent_alert, reasoning