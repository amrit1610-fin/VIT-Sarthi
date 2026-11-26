# app/ml/mlops.py
import os
import logging
import pandas as pd
import numpy as np
import joblib
from typing import List, Dict, Any
from sklearn.ensemble import RandomForestClassifier

from app.core.schemas import SemesterGroundTruth, RetrainingReport

logger = logging.getLogger(__name__)

class MLOpsPipeline:
    """
    Handles autonomous end-of-semester evaluation and model retraining.
    Implements a custom RL-inspired reward metric to penalize False Negatives heavily.
    """
    def __init__(
        self, 
        master_dataset_path: str = "data/master_training_data.csv",
        phase2_model_path: str = "weights/phase2_model.joblib"
    ):
        self.master_dataset_path = master_dataset_path
        self.phase2_model_path = phase2_model_path
        self.decision_threshold = 0.5  # Probability threshold to classify as "At-Risk"

    def _calculate_reward_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculates the custom reward score:
        TP / TN: +1
        False Negative (Missed an at-risk student): -2
        False Positive (False alarm): -0.5
        """
        tp = np.sum((y_pred == 1) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))

        net_reward = (tp * 1.0) + (tn * 1.0) + (fn * -2.0) + (fp * -0.5)

        return {
            "net_reward": net_reward,
            "tp": int(tp),
            "tn": int(tn),
            "fn": int(fn),
            "fp": int(fp)
        }

    def evaluate_cohort(self, ground_truth_data: List[SemesterGroundTruth]) -> RetrainingReport:
        """Evaluates model performance against actual semester outcomes."""
        y_true = np.array([record.actual_failure for record in ground_truth_data])
        y_pred = np.array([
            1 if record.predicted_risk_prob >= self.decision_threshold else 0 
            for record in ground_truth_data
        ])

        metrics = self._calculate_reward_metrics(y_true, y_pred)
        
        # In a full system, you would log this reward to a tracking server like MLflow or Weights & Biases
        logger.info(f"End of Semester Reward Score: {metrics['net_reward']}")
        
        return RetrainingReport(
            total_students_evaluated=len(ground_truth_data),
            net_reward_score=metrics["net_reward"],
            true_positives=metrics["tp"],
            false_negatives=metrics["fn"],
            retraining_status="Pending Data Ingestion"
        )

    def ingest_and_retrain(self, new_data_df: pd.DataFrame, target_column: str = "actual_failure") -> str:
        """
        Appends new semester data to the master CSV and triggers .fit().
        new_data_df must contain all features required by Phase 2 + the target column.
        """
        # 1. Append Data
        if os.path.exists(self.master_dataset_path):
            master_df = pd.read_csv(self.master_dataset_path)
            updated_df = pd.concat([master_df, new_data_df], ignore_index=True)
        else:
            updated_df = new_data_df
            os.makedirs(os.path.dirname(self.master_dataset_path), exist_ok=True)

        updated_df.to_csv(self.master_dataset_path, index=False)
        
        # Guardrail: Only retrain if we have a sufficient historical baseline
        if len(updated_df) < 500:
            return f"Data saved. Skipped retraining: Insufficient total samples ({len(updated_df)}/500)."

        # 2. Extract Features and Labels
        X = updated_df.drop(columns=[target_column, "student_id"], errors="ignore")
        y = updated_df[target_column]

        # 3. Retrain Model (Self-Healing)
        logger.info("Initiating Phase 2 Model Retraining Sequence...")
        new_model = RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42)
        new_model.fit(X, y)

        # 4. Serialize and Overwrite Old Weights
        os.makedirs(os.path.dirname(self.phase2_model_path), exist_ok=True)
        joblib.dump(new_model, self.phase2_model_path)
        
        return "Retraining complete. New weights serialized to production."