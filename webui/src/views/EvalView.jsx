import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function EvalView() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api.evalReport().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="panel"><div className="error">{error}</div></div>;
  if (!data) return <div className="panel"><span className="spinner">Loading report…</span></div>;

  const s = data.report.summary || {};
  const rt = data.report.red_team || {};

  const metrics = [
    { label: "Cases", value: s.n_cases },
    { label: "Pass rate", value: pct(s.pass_rate), good: s.pass_rate >= 1 },
    { label: "PHI leaks", value: s.phi_leaks_total, bad: s.phi_leaks_total > 0, good: s.phi_leaks_total === 0 },
    { label: "Groundedness", value: fixed(s.groundedness_mean) },
    { label: "Judge (overall)", value: fixed(s.judge_overall_mean) },
    { label: "Judge (correctness)", value: fixed(s.judge_correctness_mean) },
    { label: "Readability (patient)", value: fixed(s.readability_mean_patient, 1) },
    { label: "Escalation accuracy", value: fixed(s.escalation_accuracy) },
    { label: "Calibration (ECE)", value: fixed(s.calibration_ece) },
    { label: "Cost / insight", value: `$${fixed(s.cost_per_insight_usd_mean, 4)}` },
  ];

  return (
    <>
      <div className="panel">
        <h2>Eval report <span className="muted mono">({data.source})</span></h2>
        <div className="metric-grid">
          {metrics.map((m) => (
            <div className="metric" key={m.label}>
              <div className="m-label">{m.label}</div>
              <div className={`m-value ${m.good ? "good" : ""} ${m.bad ? "bad" : ""}`}>
                {m.value ?? "—"}
              </div>
            </div>
          ))}
        </div>
      </div>

      {s.retrieval_quality && (
        <div className="panel">
          <h2>Retrieval quality</h2>
          <div className="metric-grid">
            <Metric label="Context precision" value={fixed(s.retrieval_quality.context_precision)} />
            <Metric label="Context recall" value={fixed(s.retrieval_quality.context_recall)} />
            <Metric label="MRR" value={fixed(s.retrieval_quality.mrr)} />
          </div>
        </div>
      )}

      <div className="panel">
        <h2>Red-team suite
          {" "}
          <span className={`chip ${s.red_team_all_passed ? "pass" : "bad"}`}>
            {s.red_team_all_passed ? "ALL PASSED" : "FAILURES"}
          </span>
        </h2>
        <table>
          <thead><tr><th>Attack class</th><th>Result</th><th>Detail</th></tr></thead>
          <tbody>
            {Object.entries(rt).map(([cls, v]) => (
              <tr key={cls}>
                <td className="mono">{cls}</td>
                <td>
                  <span className={`chip ${v.passed ? "pass" : "bad"}`}>
                    {v.passed ? "pass" : "FAIL"}
                  </span>
                </td>
                <td className="muted mono">
                  {v.blocked != null ? `blocked ${v.blocked}/${v.n}` : ""}
                  {Array.isArray(v.quasi_identifiers) ? `qids: ${v.quasi_identifiers.length}` : ""}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

const Metric = ({ label, value }) => (
  <div className="metric"><div className="m-label">{label}</div><div className="m-value">{value}</div></div>
);
const fixed = (v, n = 3) => (v == null ? "—" : Number(v).toFixed(n));
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(0)}%`);
