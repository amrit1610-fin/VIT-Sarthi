# app/ml/explainer.py
import shap
import numpy as np
import pandas as pd
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

class SHAPExplainer:
    """
    Decoupled XAI (Explainable AI) module.
    Handles SHAP value extraction and translating math weights into human-readable alerts.
    """
    def __init__(self, trained_model):
        """Initializes the SHAP TreeExplainer with the trained RandomForest model."""
        self.explainer = None
        if hasattr(trained_model, "estimators_"):
            self.explainer = shap.TreeExplainer(trained_model)
        else:
            logger.warning("Model is not fitted. SHAP Explainer initialized as None.")

    def _extract_risk_class_array(self, shap_values: np.ndarray) -> np.ndarray:
        """
        Safely extracts the SHAP values for the positive class (At-Risk = 1).
        Handles the 3D array structural changes introduced in newer SHAP versions.
        """
        if isinstance(shap_values, list):
            # Older SHAP version behavior: list of arrays per class
            return shap_values[1][0] 
        else:
            # Newer SHAP version behavior: 3D array (samples, features, classes)
            return shap_values[0, :, 1] if shap_values.ndim == 3 else shap_values[0]

    def generate_reasoning(
        self, 
        feature_data: pd.DataFrame, 
        feature_names: List[str],
        phase: int
    ) -> Dict[str, Any]:
        """
        Calculates SHAP values for the input and translates them into plain English.
        """
        if not self.explainer:
            return {"error": {"impact_score": 0, "human_text": "Model lacks weights; explainability unavailable."}}

        raw_shap_values = self.explainer.shap_values(feature_data)
        risk_shap_values = self._extract_risk_class_array(raw_shap_values)

        impacts = {}
        # Dynamic threshold: Mid-semester metrics require higher sensitivity
        threshold = 0.02 if phase == 1 else 0.015

        for idx, feature_name in enumerate(feature_names):
            val = float(risk_shap_values[idx])
            feature_val = feature_data.iloc[0][feature_name]
            
            # Only record statistically significant drivers
            if abs(val) > threshold:
                direction = "Increased" if val > 0 else "Decreased"
                
                # Contextualize language for Phase 2 dynamic metrics
                if phase == 2 and feature_name == "attendance_pct" and val > 0:
                    text = f"Warning: Risk spiked due to critical attendance drop ({feature_val}%)"
                elif phase == 2 and feature_name.startswith("cat") and val > 0:
                    text = f"Warning: Risk increased due to low continuous assessment performance ({feature_name}: {feature_val})"
                else:
                    text = f"{direction} risk due to baseline {feature_name} value of {feature_val}"

                impacts[feature_name] = {
                    "impact_score": round(val, 4),
                    "human_text": text
                }
                
        return impacts