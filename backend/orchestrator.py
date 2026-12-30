import uuid
import time
import pandas as pd
from typing import Dict, Any
from agents.data_agent import DataAgent
from agents.model_agent import ModelAgent
from agents.fairness_agent import FairnessAgent
from agents.explanation_agent import ExplanationAgent
from agents.recommendation_agent import RecommendationAgent
from agents.report_agent import ReportAgent

class FairnessOrchestrator:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        self.data_agent = DataAgent()
        self.model_agent = ModelAgent()
        self.fairness_agent = FairnessAgent()
        self.explanation_agent = ExplanationAgent()
        self.recommendation_agent = RecommendationAgent()
        self.report_agent = ReportAgent()
        self.audit_store: Dict[str, Dict[str, Any]] = {}

    def execute_pipeline(
        self,
        df: pd.DataFrame,
        target_col: str,
        sensitive_col: str,
        unprivileged_val: Any,
        privileged_val: Any,
        model_type: str = "random_forest"
    ) -> Dict[str, Any]:
        audit_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        # Step 1: Data Agent
        data_res = self.data_agent.run(df, target_col, sensitive_col, unprivileged_val, privileged_val)
        clean_df = data_res["clean_df"]

        # Step 2: Model Agent
        model_res = self.model_agent.run(clean_df, target_col, sensitive_col, model_type)

        # Step 3: Fairness Agent
        fairness_res = self.fairness_agent.run(
            model_res["pipeline"],
            model_res["X_test"],
            model_res["y_test"],
            model_res["y_pred"],
            sensitive_col,
            unprivileged_val,
            privileged_val
        )

        # Step 4: Explanation Agent
        explanation_res = self.explanation_agent.run(
            model_res["pipeline"],
            model_res["X_test"],
            fairness_res["metrics"],
            data_res["summary"]["proxy_variables"]
        )

        # Step 5: Recommendation Agent
        recommendation_res = self.recommendation_agent.run(
            data_res["summary"],
            fairness_res["metrics"],
            explanation_res
        )

        audit_state = {
            "audit_id": audit_id,
            "latency_seconds": round(time.time() - start_time, 2),
            "human_review_status": "Pending Human Approval",
            "approved_interventions": [],
            "data": {"status": "completed", "summary": data_res["summary"]},
            "model": {"status": "completed", "metrics": model_res["metrics"]},
            "fairness": {"status": "completed", "metrics": fairness_res["metrics"]},
            "explanation": explanation_res,
            "recommendation": recommendation_res,
        }

        # Step 6: Report Agent
        report_res = self.report_agent.run(audit_id, self.output_dir, audit_state)
        audit_state["report"] = report_res

        self.audit_store[audit_id] = audit_state
        return audit_state

    def submit_human_review(self, audit_id: str, approved_actions: list, reviewer_notes: str) -> Dict[str, Any]:
        if audit_id not in self.audit_store:
            raise KeyError("Audit ID not found.")
        state = self.audit_store[audit_id]
        state["human_review_status"] = "Reviewed & Signed Off"
        state["approved_interventions"] = approved_actions
        state["reviewer_notes"] = reviewer_notes
        # Regenerate PDF with human sign-off recorded
        state["report"] = self.report_agent.run(audit_id, self.output_dir, state)
        return state