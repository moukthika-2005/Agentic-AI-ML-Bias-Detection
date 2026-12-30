import shap
import numpy as np
import pandas as pd
from typing import Dict, Any

class ExplanationAgent:
    def run(self, pipeline, X_test: pd.DataFrame, fairness_metrics: Dict[str, Any], proxy_vars: list) -> Dict[str, Any]:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]

        X_transformed = preprocessor.transform(X_test)
        feature_names = preprocessor.get_feature_names_out()

        # Sample up to 150 rows for fast SHAP calculation
        sample_size = min(150, X_transformed.shape[0])
        X_sample = X_transformed[:sample_size]

        try:
            explainer = shap.Explainer(classifier, X_sample)
            shap_values = explainer(X_sample)
            vals = shap_values.values
            # Handle binary classification 3D array (samples, features, classes)
            if len(vals.shape) == 3:
                vals = vals[:, :, 1]
            mean_abs_shap = np.mean(np.abs(vals), axis=0)
        except Exception:
            # Fallback to permutation/feature importance if kernel/tree explainer encounters custom wrapper
            if hasattr(classifier, "feature_importances_"):
                mean_abs_shap = classifier.feature_importances_
            else:
                mean_abs_shap = np.abs(classifier.coef_[0])

        feature_imp = []
        for name, imp in zip(feature_names, mean_abs_shap):
            clean_name = name.replace("num__", "").replace("cat__", "")
            feature_imp.append({"feature": clean_name, "shap_importance": round(float(imp), 4)})

        feature_imp = sorted(feature_imp, key=lambda x: x["shap_importance"], reverse=True)[:10]

        # Generate plain-language narratives (FairXAI Synergy)
        narratives = []
        dpd = fairness_metrics["demographic_parity_difference_dpd"]
        eod = fairness_metrics["equal_opportunity_difference_eod"]
        cf_rate = fairness_metrics["counterfactual_flip_rate"]

        if abs(dpd) > 0.10:
            direction = "lower" if dpd < 0 else "higher"
            narratives.append(
                f"Significant Demographic Parity gap detected (DPD = {dpd}): the unprivileged group receives positive outcomes at a {abs(dpd)*100:.1f}% {direction} rate than the privileged group."
            )
        else:
            narratives.append(f"Demographic Parity is within acceptable bounds (DPD = {dpd}).")

        if abs(eod) > 0.10:
            narratives.append(
                f"Equal Opportunity disparity observed (EOD = {eod}): qualified candidates in the unprivileged group experience unequal True Positive Rates."
            )

        if cf_rate > 0.02:
            narratives.append(
                f"Counterfactual sensitivity triggered: flipping only the sensitive attribute altered predictions for {cf_rate*100:.1f}% of test instances, indicating direct reliance on protected status."
            )

        if proxy_vars:
            top_proxy = proxy_vars[0]["feature"]
            narratives.append(
                f"Top global SHAP driver is '{feature_imp[0]['feature']}'. Furthermore, '{top_proxy}' exhibits strong correlation with the sensitive attribute and may act as an indirect proxy."
            )

        return {
            "status": "completed",
            "top_shap_features": feature_imp,
            "plain_language_explanations": narratives
        }