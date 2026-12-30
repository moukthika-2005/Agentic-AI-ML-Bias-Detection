import pandas as pd
import numpy as np
from typing import Dict, Any

class DataAgent:
    def run(self, df: pd.DataFrame, target_col: str, sensitive_col: str, unprivileged_val: Any, privileged_val: Any) -> Dict[str, Any]:
        # 1. Schema Validation
        if target_col not in df.columns or sensitive_col not in df.columns:
            raise ValueError(f"Target '{target_col}' or Sensitive '{sensitive_col}' column not found in dataset.")

        total_rows, total_cols = df.shape
        missing_counts = df.isnull().sum().to_dict()
        total_missing = int(sum(missing_counts.values()))

        # Drop rows with missing target/sensitive for clean auditing, impute features
        # Strip whitespace from string columns
        clean_df = df.dropna(subset=[target_col, sensitive_col]).copy()
        for col in clean_df.select_dtypes(include=["object"]).columns:
            clean_df[col] = clean_df[col].astype(str).str.strip()

        # Auto-encode binary string target labels to 0 and 1 if needed
        if not pd.api.types.is_numeric_dtype(clean_df[target_col]):
            unique_targets = sorted(clean_df[target_col].unique())
            if len(unique_targets) != 2:
                raise ValueError(f"Target column '{target_col}' must be binary (found {len(unique_targets)} classes).")
            clean_df[target_col] = clean_df[target_col].map({unique_targets[0]: 0, unique_targets[1]: 1})
        for col in clean_df.columns:
            if col not in [target_col, sensitive_col]:
                if pd.api.types.is_numeric_dtype(clean_df[col]):
                    clean_df[col] = clean_df[col].fillna(clean_df[col].median())
                else:
                    clean_df[col] = clean_df[col].fillna(clean_df[col].mode()[0])

        # 2. Target & Group Balance (Nutritional Label)
        target_dist = clean_df[target_col].value_counts(normalize=True).round(4).to_dict()
        group_dist = clean_df[sensitive_col].value_counts(normalize=True).round(4).to_dict()

        # 3. Proxy Variable Detection via Correlation Matrix
        encoded_df = pd.get_dummies(clean_df, drop_first=False)
        sensitive_dummies = [c for c in encoded_df.columns if c.startswith(f"{sensitive_col}_") or c == sensitive_col]
        
        proxy_warnings = []
        if sensitive_dummies:
            sens_series = encoded_df[sensitive_dummies[0]]
            corr_matrix = encoded_df.corr()[sensitive_dummies[0]].drop(labels=sensitive_dummies, errors='ignore')
            for feat, corr_val in corr_matrix.items():
                if abs(corr_val) >= 0.30 and not feat.startswith(target_col):
                    proxy_warnings.append({
                        "feature": feat,
                        "correlation_with_sensitive": round(float(corr_val), 3),
                        "risk": "High" if abs(corr_val) >= 0.5 else "Moderate"
                    })

        return {
            "status": "completed",
            "clean_df": clean_df,
            "summary": {
                "rows": total_rows,
                "columns": total_cols,
                "missing_values_handled": total_missing,
                "target_distribution": {str(k): v for k, v in target_dist.items()},
                "group_distribution": {str(k): v for k, v in group_dist.items()},
                "proxy_variables": sorted(proxy_warnings, key=lambda x: abs(x["correlation_with_sensitive"]), reverse=True)
            }
        }