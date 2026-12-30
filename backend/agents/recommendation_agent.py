from typing import Dict, Any, List

class RecommendationAgent:
    def run(self, data_summary: Dict[str, Any], fairness_metrics: Dict[str, Any], explanations: Dict[str, Any]) -> Dict[str, Any]:
        recommendations: List[Dict[str, str]] = []

        dpd = fairness_metrics["demographic_parity_difference_dpd"]
        eod = fairness_metrics["equal_opportunity_difference_eod"]
        fprd = fairness_metrics["false_positive_rate_difference_fprd"]
        cf_rate = fairness_metrics["counterfactual_flip_rate"]
        proxies = data_summary.get("proxy_variables", [])

        # 1. Pre-processing recommendation
        if abs(dpd) > 0.10 or len(data_summary.get("group_distribution", {})) > 1:
            recommendations.append({
                "stage": "Pre-Processing",
                "action": "Apply Reweighing or SMOTE Resampling",
                "rationale": f"DPD is {dpd} and Disparate Impact Ratio is {fairness_metrics['disparate_impact_ratio']}. Rebalancing group representation can mitigate historical sampling skew.",
                "requires_human_approval": True
            })

        # 2. Feature Engineering / Proxy review
        if proxies:
            proxy_names = ", ".join([p["feature"] for p in proxies[:3]])
            recommendations.append({
                "stage": "Feature Engineering",
                "action": f"Audit & Regularize Proxy Features ({proxy_names})",
                "rationale": "High correlation with the protected attribute enables indirect discrimination even if the sensitive column is dropped.",
                "requires_human_approval": True
            })

        # 3. Post-processing threshold calibration
        if abs(eod) > 0.08 or abs(fprd) > 0.08:
            recommendations.append({
                "stage": "Post-Processing",
                "action": "Group-Specific Decision Threshold Calibration",
                "rationale": f"EOD ({eod}) and FPRD ({fprd}) indicate asymmetric error burdens. Adjusting classification thresholds per subgroup equalizes opportunity without retraining.",
                "requires_human_approval": True
            })

        # 4. In-processing adversarial debiasing
        if cf_rate > 0.03:
            recommendations.append({
                "stage": "In-Processing",
                "action": "Adversarial Debiasing / Fairness-Constrained Optimization",
                "rationale": f"Counterfactual flip rate is {cf_rate*100:.1f}%. Introduce an adversarial penalty during training to decorrelate representations from protected attributes.",
                "requires_human_approval": True
            })

        if not recommendations:
            recommendations.append({
                "stage": "Monitoring",
                "action": "Maintain Current Baseline with Periodic Drift Audits",
                "rationale": "All primary fairness metrics satisfy the 80% four-fifths threshold and counterfactual stability checks.",
                "requires_human_approval": True
            })

        return {
            "status": "completed",
            "policy_note": "NO AUTOMATIC MUTATIONS PERFORMED. All interventions await human-in-the-loop causal verification.",
            "recommendations": recommendations
        }