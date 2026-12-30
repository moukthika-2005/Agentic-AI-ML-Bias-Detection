import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from typing import Dict, Any

class ReportAgent:
    def run(self, audit_id: str, output_dir: str, audit_state: Dict[str, Any]) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        chart_path = os.path.join(output_dir, f"{audit_id}_fairness_chart.png")
        pdf_path = os.path.join(output_dir, f"{audit_id}_audit_report.pdf")

        f_metrics = audit_state["fairness"]["metrics"]
        m_metrics = audit_state["model"]["metrics"]
        explanations = audit_state["explanation"]["plain_language_explanations"]
        recs = audit_state["recommendation"]["recommendations"]

        # 1. Generate Group-Wise & Fairness Metrics Bar Chart
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        # Subplot 1: Selection Rates (PPR)
        groups = [f"Unprivileged\n({f_metrics['unprivileged_group']})", f"Privileged\n({f_metrics['privileged_group']})"]
        rates = [f_metrics["unprivileged_ppr"], f_metrics["privileged_ppr"]]
        axes[0].bar(groups, rates, color=["#ef4444", "#3b82f6"], width=0.5)
        axes[0].set_ylim(0, 1)
        axes[0].set_title("Positive Prediction Rate (Selection Rate)")
        axes[0].set_ylabel("Rate")

        # Subplot 2: Disparity Gaps
        gap_labels = ["DPD", "EOD", "FPRD", "CF Flip"]
        gap_vals = [
            f_metrics["demographic_parity_difference_dpd"],
            f_metrics["equal_opportunity_difference_eod"],
            f_metrics["false_positive_rate_difference_fprd"],
            f_metrics["counterfactual_flip_rate"]
        ]
        axes[1].bar(gap_labels, gap_vals, color="#6366f1", width=0.5)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].axhline(0.1, color="orange", linestyle="--", linewidth=0.8)
        axes[1].axhline(-0.1, color="orange", linestyle="--", linewidth=0.8)
        axes[1].set_title("Disparity & Counterfactual Metrics")

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        plt.close(fig)

        # 2. Generate Standardized Compliance PDF
        c = canvas.Canvas(pdf_path, pagesize=letter)
        width, height = letter
        y = height - 50

        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, y, "Agentic AI Algorithmic Fairness & Bias Audit Report")
        y -= 20
        c.setFont("Helvetica", 10)
        c.drawString(50, y, f"Audit ID: {audit_id} | Human Review Status: {audit_state.get('human_review_status', 'Pending')}")
        y -= 30

        # Baseline Model Section
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "1. Baseline Predictive Performance")
        y -= 16
        c.setFont("Helvetica", 10)
        c.drawString(60, y, f"Model: {m_metrics['model_used']} | Accuracy: {m_metrics['accuracy']} | F1: {m_metrics['f1_score']} | ROC-AUC: {m_metrics['roc_auc']}")
        y -= 28

        # Fairness Metrics Section
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "2. Group Fairness & Counterfactual Analysis")
        y -= 16
        c.setFont("Helvetica", 10)
        c.drawString(60, y, f"DPD: {f_metrics['demographic_parity_difference_dpd']} | EOD: {f_metrics['equal_opportunity_difference_eod']} | FPRD: {f_metrics['false_positive_rate_difference_fprd']}")
        y -= 14
        c.drawString(60, y, f"Disparate Impact Ratio: {f_metrics['disparate_impact_ratio']} (4/5ths Rule Passed: {f_metrics['passes_four_fifths_rule']}) | CF Flip Rate: {f_metrics['counterfactual_flip_rate']}")
        y -= 25

        # Embed Chart
        c.drawImage(chart_path, 50, y - 190, width=500, height=180)
        y -= 210

        # XAI Explanations
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "3. Explainable AI (XAI) Findings")
        y -= 16
        c.setFont("Helvetica", 9)
        for exp in explanations:
            c.drawString(60, y, f"- {exp[:105]}")
            y -= 14

        y -= 14
        # Recommendations
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, y, "4. Proposed Human-in-the-Loop Interventions")
        y -= 16
        c.setFont("Helvetica", 9)
        for rec in recs:
            c.drawString(60, y, f"[{rec['stage']}] {rec['action']}: {rec['rationale'][:85]}...")
            y -= 14

        c.save()

        return {
            "status": "completed",
            "chart_url": f"/outputs/{audit_id}_fairness_chart.png",
            "pdf_url": f"/outputs/{audit_id}_audit_report.pdf"
        }