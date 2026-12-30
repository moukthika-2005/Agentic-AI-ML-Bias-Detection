import React, { useState } from 'react';
import {
  ShieldAlert, CheckCircle2, FileText, Database, Cpu,
  Scale, Lightbulb, ClipboardCheck, UserCheck, Download, Upload
} from 'lucide-react';

const API_BASE = 'http://localhost:8000';

const AGENTS = [
  { id: 1, name: 'Data Agent', desc: 'Schema, Imbalance & Proxy Detection', icon: Database },
  { id: 2, name: 'Model Agent', desc: 'Baseline CV & Predictive Ceiling', icon: Cpu },
  { id: 3, name: 'Fairness Agent', desc: 'DPD, EOD, FPRD & Counterfactuals', icon: Scale },
  { id: 4, name: 'Explanation Agent', desc: 'SHAP Glass-Box Narratives', icon: Lightbulb },
  { id: 5, name: 'Recommendation Agent', desc: 'Non-Destructive Interventions', icon: ClipboardCheck },
  { id: 6, name: 'Report Agent', desc: 'Charts & Compliance PDF', icon: FileText },
];

export default function App() {
  const [file, setFile] = useState(null);
  const [columns, setColumns] = useState([]);
  const [uniqueVals, setUniqueVals] = useState({});
  const [targetCol, setTargetCol] = useState('');
  const [sensitiveCol, setSensitiveCol] = useState('');
  const [unprivilegedVal, setUnprivilegedVal] = useState('');
  const [privilegedVal, setPrivilegedVal] = useState('');
  const [modelType, setModelType] = useState('random_forest');

  const [loading, setLoading] = useState(false);
  const [auditResult, setAuditResult] = useState(null);
  const [selectedActions, setSelectedActions] = useState([]);
  const [reviewerNotes, setReviewerNotes] = useState('');
  const [error, setError] = useState('');

  const handleFileChange = async (e) => {
    const selectedFile = e.target.files[0];
    if (!selectedFile) return;
    setFile(selectedFile);
    setAuditResult(null);
    setError('');
    setUnprivilegedVal('');
    setPrivilegedVal('');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const res = await fetch(`${API_BASE}/api/inspect-csv`, { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed to inspect CSV');

      setColumns(data.columns || []);
      setUniqueVals(data.unique_values || {});
      if (data.columns?.length >= 2) {
        setTargetCol(data.columns[data.columns.length - 1]);
        const likelyProtected = data.columns.find((c) =>
          /gender|sex|race|ethnic|age|minority/i.test(c)
        );
        setSensitiveCol(likelyProtected || data.columns[1]);
      }
    } catch (err) {
      setError(err.message || 'Failed to connect to backend server.');
    }
  };

  const handleRunAudit = async (e) => {
    e.preventDefault();
    if (!file || !targetCol || !sensitiveCol || !unprivilegedVal || !privilegedVal) {
      setError('Please complete all dataset configuration fields.');
      return;
    }

    setLoading(true);
    setError('');
    const formData = new FormData();
    formData.append('file', file);
    formData.append('target_col', targetCol);
    formData.append('sensitive_col', sensitiveCol);
    formData.append('unprivileged_val', unprivilegedVal);
    formData.append('privileged_val', privilegedVal);
    formData.append('model_type', modelType);

    try {
      const res = await fetch(`${API_BASE}/api/run-audit`, { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Audit pipeline failed');
      setAuditResult(data);
      setSelectedActions([]);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const toggleAction = (action) => {
    setSelectedActions((prev) =>
      prev.includes(action) ? prev.filter((a) => a !== action) : [...prev, action]
    );
  };

  const handleHumanSignOff = async () => {
    if (!auditResult) return;
    try {
      const res = await fetch(`${API_BASE}/api/human-review/${auditResult.audit_id}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ approved_actions: selectedActions, reviewer_notes: reviewerNotes }),
      });
      const updated = await res.json();
      setAuditResult(updated);
    } catch (err) {
      setError('Failed to submit human review sign-off.');
    }
  };

  return (
    <div className="min-h-screen p-6 max-w-7xl mx-auto">
      {/* Header */}
      <header className="mb-8 border-b pb-4 flex flex-col md:flex-row md:items-center md:justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
            <ShieldAlert className="text-indigo-600" />
            Agentic AI Fairness & Bias Auditing Framework
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Six-Agent Sequential Pipeline with SHAP XAI, Counterfactual Probing & Human-in-the-Loop Governance
          </p>
        </div>
        {auditResult && (
          <a
            href={`${API_BASE}${auditResult.report.pdf_url}`}
            target="_blank"
            rel="noreferrer"
            className="mt-4 md:mt-0 inline-flex items-center gap-2 bg-indigo-600 text-white px-4 py-2 rounded-lg text-sm font-medium hover:bg-indigo-700"
          >
            <Download className="w-4 h-4" /> Download Audit PDF
          </a>
        )}
      </header>

      {/* Six-Agent Pipeline Bar */}
      <div className="grid grid-cols-2 md:grid-cols-6 gap-3 mb-8">
        {AGENTS.map((agent) => {
          const Icon = agent.icon;
          const isComplete = !!auditResult;
          return (
            <div
              key={agent.id}
              className={`p-3 rounded-xl border bg-white shadow-sm transition ${
                loading ? 'animate-pulse border-indigo-300' : isComplete ? 'border-emerald-400' : 'border-slate-200'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-semibold text-indigo-600">Agent {agent.id}</span>
                {isComplete ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                ) : (
                  <Icon className="w-4 h-4 text-slate-400" />
                )}
              </div>
              <div className="font-semibold text-sm text-slate-800">{agent.name}</div>
              <div className="text-xs text-slate-500 mt-0.5">{agent.desc}</div>
            </div>
          );
        })}
      </div>

      {/* Orchestrator Input Form */}
      <form onSubmit={handleRunAudit} className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm mb-8">
        <h2 className="text-base font-semibold mb-4 flex items-center gap-2">
          <Upload className="w-4 h-4 text-indigo-600" /> Orchestrator Node — Dataset & Protected Attribute Configuration
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-4">
          <div className="lg:col-span-2">
            <label className="block text-xs font-medium text-slate-600 mb-1">Tabular CSV Dataset</label>
            <input
              type="file"
              accept=".csv"
              onChange={handleFileChange}
              className="block w-full text-xs text-slate-600 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:bg-indigo-50 file:text-indigo-700 hover:file:bg-indigo-100"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Target Label (Y)</label>
            <select
              value={targetCol}
              onChange={(e) => setTargetCol(e.target.value)}
              className="w-full border rounded-lg px-3 py-2 text-sm bg-white"
            >
              <option value="">Select column</option>
              {columns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Protected Attribute (D)</label>
            <select
              value={sensitiveCol}
              onChange={(e) => {
                setSensitiveCol(e.target.value);
                setUnprivilegedVal('');
                setPrivilegedVal('');
              }}
              className="w-full border rounded-lg px-3 py-2 text-sm bg-white"
            >
              <option value="">Select column</option>
              {columns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Unprivileged Value</label>
            <select
              value={unprivilegedVal}
              onChange={(e) => setUnprivilegedVal(e.target.value)}
              className="w-full border rounded-lg px-3 py-2 text-sm bg-white"
            >
              <option value="">Select value</option>
              {(uniqueVals[sensitiveCol] || []).map((v) => (
                <option key={String(v)} value={String(v)}>{String(v)}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Privileged Value</label>
            <select
              value={privilegedVal}
              onChange={(e) => setPrivilegedVal(e.target.value)}
              className="w-full border rounded-lg px-3 py-2 text-sm bg-white"
            >
              <option value="">Select value</option>
              {(uniqueVals[sensitiveCol] || []).map((v) => (
                <option key={String(v)} value={String(v)}>{String(v)}</option>
              ))}
            </select>
          </div>

          <datalist id="sens-vals">
            {(uniqueVals[sensitiveCol] || []).map((v) => (
              <option key={String(v)} value={String(v)} />
            ))}
          </datalist>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-slate-600">Baseline Classifier:</span>
            <select
              value={modelType}
              onChange={(e) => setModelType(e.target.value)}
              className="border rounded-lg px-3 py-1.5 text-xs bg-white"
            >
              <option value="random_forest">Random Forest Classifier</option>
              <option value="logistic_regression">Logistic Regression</option>
            </select>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg text-sm font-medium hover:bg-indigo-700 disabled:opacity-50"
          >
            {loading ? 'Executing 6-Agent Pipeline...' : 'Launch Automated Audit'}
          </button>
        </div>
        {error && <p className="text-red-600 text-xs mt-3">{error}</p>}
      </form>

      {/* Audit Output Dashboard */}
      {auditResult && (
        <div className="space-y-6">
          {/* Top Metrics Row */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <MetricCard
              title="Demographic Parity Diff (DPD)"
              value={auditResult.fairness.metrics.demographic_parity_difference_dpd}
              sub={`PPR: ${auditResult.fairness.metrics.unprivileged_ppr} vs ${auditResult.fairness.metrics.privileged_ppr}`}
              alert={Math.abs(auditResult.fairness.metrics.demographic_parity_difference_dpd) > 0.1}
            />
            <MetricCard
              title="Equal Opportunity Diff (EOD)"
              value={auditResult.fairness.metrics.equal_opportunity_difference_eod}
              sub="True Positive Rate Gap"
              alert={Math.abs(auditResult.fairness.metrics.equal_opportunity_difference_eod) > 0.1}
            />
            <MetricCard
              title="Disparate Impact (4/5ths Rule)"
              value={auditResult.fairness.metrics.disparate_impact_ratio}
              sub={auditResult.fairness.metrics.passes_four_fifths_rule ? 'Passes (0.80 - 1.25)' : 'Violation (< 0.80)'}
              alert={!auditResult.fairness.metrics.passes_four_fifths_rule}
            />
            <MetricCard
              title="Counterfactual Flip Rate"
              value={`${(auditResult.fairness.metrics.counterfactual_flip_rate * 100).toFixed(1)}%`}
              sub={`${auditResult.fairness.metrics.counterfactual_flip_count} predictions flipped`}
              alert={auditResult.fairness.metrics.counterfactual_flip_rate > 0.02}
            />
          </div>

          {/* Visual Analytics & XAI Row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
              <h3 className="font-semibold text-slate-800 mb-3">Group-Wise Evaluation Chart</h3>
              <img
                src={`${API_BASE}${auditResult.report.chart_url}`}
                alt="Fairness Group Comparison"
                className="w-full rounded-lg border"
              />
              <div className="mt-4 grid grid-cols-4 gap-2 text-center bg-slate-50 p-3 rounded-lg">
                <div>
                  <div className="text-xs text-slate-500">Accuracy</div>
                  <div className="font-bold text-sm">{auditResult.model.metrics.accuracy}</div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Precision</div>
                  <div className="font-bold text-sm">{auditResult.model.metrics.precision}</div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Recall</div>
                  <div className="font-bold text-sm">{auditResult.model.metrics.recall}</div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">ROC-AUC</div>
                  <div className="font-bold text-sm">{auditResult.model.metrics.roc_auc}</div>
                </div>
              </div>
            </div>

            <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
              <div>
                <h3 className="font-semibold text-slate-800 mb-3">Explanation Agent — Glass-Box SHAP Insights</h3>
                <ul className="space-y-2 mb-4">
                  {auditResult.explanation.plain_language_explanations.map((txt, idx) => (
                    <li key={idx} className="text-xs bg-indigo-50/70 text-slate-700 p-3 rounded-lg border border-indigo-100">
                      {txt}
                    </li>
                  ))}
                </ul>

                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                  Top Marginal SHAP Drivers
                </h4>
                <div className="space-y-1.5">
                  {auditResult.explanation.top_shap_features.slice(0, 5).map((f) => (
                    <div key={f.feature} className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">{f.feature}</span>
                      <span className="font-mono text-indigo-600">{f.shap_importance}</span>
                    </div>
                  ))}
                </div>
              </div>

              {auditResult.data.summary.proxy_variables.length > 0 && (
                <div className="mt-4 pt-3 border-t">
                  <span className="text-xs font-semibold text-amber-700">Detected Proxy Correlations: </span>
                  <span className="text-xs text-slate-600">
                    {auditResult.data.summary.proxy_variables
                      .map((p) => `${p.feature} (r=${p.correlation_with_sensitive})`)
                      .join(', ')}
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* Human-in-the-Loop Governance Section */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-semibold text-slate-800 flex items-center gap-2">
                <UserCheck className="w-5 h-5 text-indigo-600" />
                Human-in-the-Loop Intervention Review ({auditResult.human_review_status})
              </h3>
              <span className="text-xs bg-amber-100 text-amber-800 px-2.5 py-1 rounded-full font-medium">
                Zero Unauthorized Mutations Enforced
              </span>
            </div>

            <div className="space-y-3 mb-4">
              {auditResult.recommendation.recommendations.map((rec, idx) => (
                <label
                  key={idx}
                  className="flex items-start gap-3 p-3 border rounded-lg hover:bg-slate-50 cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={selectedActions.includes(rec.action)}
                    onChange={() => toggleAction(rec.action)}
                    className="mt-1 rounded text-indigo-600"
                  />
                  <div>
                    <div className="text-sm font-semibold text-slate-800">
                      [{rec.stage}] {rec.action}
                    </div>
                    <div className="text-xs text-slate-600 mt-0.5">{rec.rationale}</div>
                  </div>
                </label>
              ))}
            </div>

            <div className="flex flex-col md:flex-row gap-3">
              <input
                type="text"
                placeholder="Add causal verification notes for audit compliance log..."
                value={reviewerNotes}
                onChange={(e) => setReviewerNotes(e.target.value)}
                className="flex-1 border rounded-lg px-3 py-2 text-sm"
              />
              <button
                type="button"
                onClick={handleHumanSignOff}
                className="bg-emerald-600 text-white px-5 py-2 rounded-lg text-sm font-medium hover:bg-emerald-700"
              >
                Approve & Sign Off Audit Report
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function MetricCard({ title, value, sub, alert }) {
  return (
    <div className={`p-4 rounded-xl border bg-white shadow-sm ${alert ? 'border-red-300' : 'border-slate-200'}`}>
      <div className="text-xs font-medium text-slate-500">{title}</div>
      <div className={`text-2xl font-bold mt-1 ${alert ? 'text-red-600' : 'text-slate-900'}`}>{value}</div>
      <div className="text-xs text-slate-500 mt-1">{sub}</div>
    </div>
  );
}