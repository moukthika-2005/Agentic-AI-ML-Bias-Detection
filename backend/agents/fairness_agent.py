import pandas as pd
import numpy as np
from typing import Dict, Any

class FairnessAgent:
    def _group_rates(self, y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        y_t = y_true[mask]
        y_p = y_pred[mask]
        
        ppr = float(np.mean(y_p == 1)) if len(y_p) > 0 else 0.0
        
        pos_mask = (y_t == 1)
        tpr = float(np.mean(y_p[pos_mask] == 1)) if np.sum(pos_mask) > 0 else 0.0
        
        neg_mask = (y_t == 0)
        fpr = float(np.mean(y_p[neg_mask] == 1)) if np.sum(neg_mask) > 0 else 0.0
        
        return {"ppr": ppr, "tpr": tpr, "fpr": fpr, "count": int(np.sum(mask))}

    def run(self, pipeline, X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray,
            sensitive_col: str, unprivileged_val: Any, privileged_val: Any) -> Dict[str, Any]:
        
        sens_series = X_test[sensitive_col].astype(str)
        unpriv_mask = (sens_series == str(unprivileged_val)).values
        priv_mask = (sens_series == str(privileged_val)).values

        y_true_arr = y_test.values

        unpriv_rates = self._group_rates(y_true_arr, y_pred, unpriv_mask)
        priv_rates = self._group_rates(y_true_arr, y_pred, priv_mask)

        # Equations from Section V of Paper
        dpd = round(unpriv_rates["ppr"] - priv_rates["ppr"], 4)
        eod = round(unpriv_rates["tpr"] - priv_rates["tpr"], 4)
        fprd = round(unpriv_rates["fpr"] - priv_rates["fpr"], 4)
        
        # Four-Fifths (80%) Disparate Impact Ratio
        disparate_impact_ratio = round(unpriv_rates["ppr"] / priv_rates["ppr"], 4) if priv_rates["ppr"] > 0 else 1.0
        passes_four_fifths = 0.80 <= disparate_impact_ratio <= 1.25

        # Counterfactual Fairness Probing (Section VII.C)
        # Flip sensitive attribute while holding all other features constant
        X_cf = X_test.copy()
        col_dtype = X_test[sensitive_col].dtype
        cast_unpriv = pd.Series([unprivileged_val]).astype(col_dtype).iloc[0]
        cast_priv = pd.Series([privileged_val]).astype(col_dtype).iloc[0]

        X_cf.loc[unpriv_mask, sensitive_col] = cast_priv
        X_cf.loc[priv_mask, sensitive_col] = cast_unpriv

        cf_preds = pipeline.predict(X_cf)
        flips = int(np.sum(y_pred != cf_preds))
        flip_rate = round(flips / len(y_pred), 4)

        return {
            "status": "completed",
            "metrics": {
                "unprivileged_group": str(unprivileged_val),
                "privileged_group": str(privileged_val),
                "unprivileged_ppr": round(unpriv_rates["ppr"], 4),
                "privileged_ppr": round(priv_rates["ppr"], 4),
                "demographic_parity_difference_dpd": dpd,
                "equal_opportunity_difference_eod": eod,
                "false_positive_rate_difference_fprd": fprd,
                "disparate_impact_ratio": disparate_impact_ratio,
                "passes_four_fifths_rule": passes_four_fifths,
                "counterfactual_flip_count": flips,
                "counterfactual_flip_rate": flip_rate
            }
        }