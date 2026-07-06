import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const AUDIENCE_LABELS = {
  patient: "Patient (lifestyle guidance)",
  insurer: "Insurer (risk & utilisation)",
  hospital: "Hospital (clinical decision support)",
};

export default function InsightsView() {
  const [meta, setMeta] = useState({ patients: [], audiences: [] });
  const [patient, setPatient] = useState("patient-001");
  const [audience, setAudience] = useState("patient");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  useEffect(() => {
    api.patients().then(setMeta).catch((e) => setError(e.message));
  }, []);

  async function run() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.insight(patient, audience));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <div className="panel">
        <h2>Run the agent</h2>
        <div className="row">
          <label className="field">
            Patient
            <select value={patient} onChange={(e) => setPatient(e.target.value)}>
              {meta.patients.map((p) => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Audience
            <select value={audience} onChange={(e) => setAudience(e.target.value)}>
              {meta.audiences.map((a) => (
                <option key={a} value={a}>{AUDIENCE_LABELS[a] || a}</option>
              ))}
            </select>
          </label>
          <button className="primary" onClick={run} disabled={loading}>
            {loading ? "Running…" : "Generate insight"}
          </button>
        </div>
        {error && <div className="error">{error}</div>}
      </div>

      {result && <InsightResult r={result} />}
    </>
  );
}

function InsightResult({ r }) {
  const f = r.final || {};
  return (
    <>
      <div className="panel">
        <h2>Insight</h2>
        <div className="insight-text">{f.text || "(no text)"}</div>
        {f.disclaimer && (
          <p className="muted" style={{ marginTop: 12, fontSize: 12.5 }}>
            <b>Disclaimer:</b> {f.disclaimer}
          </p>
        )}
        <div className="kv">
          <Cell k="Stage" v={r.stage} />
          <Cell k="Escalated" v={r.escalated ? "yes" : "no"} />
          <Cell k="Reading grade" v={f.reading_grade ?? "—"} />
          <Cell k="Cost / insight" v={`$${(r.cost?.cost_per_insight_usd ?? 0).toFixed(5)}`} />
          <Cell k="Tokens" v={r.cost?.total_tokens ?? "—"} />
          <Cell k="Audit events" v={r.audit?.length ?? 0} />
        </div>
      </div>

      <div className="panel">
        <h2>Guardrails fired</h2>
        <div className="chips">
          {r.guardrails_fired.map((g) => (
            <span key={g} className="chip pass">{g}</span>
          ))}
        </div>

        <h3>Per-hop gate log (envelope chain)</h3>
        <table>
          <thead>
            <tr><th>Hop</th><th>Verdicts</th><th>Action</th></tr>
          </thead>
          <tbody>
            {r.hops.map((h, i) => (
              <tr key={i}>
                <td className="mono">{h.hop}</td>
                <td>
                  <div className="chips">
                    {Object.entries(h.verdicts).map(([g, v]) => (
                      <span key={g} className={`chip ${v === "pass" ? "pass" : "warn"}`}>
                        {g}:{v}
                      </span>
                    ))}
                  </div>
                </td>
                <td className="muted">{h.action}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {f.citations?.length > 0 && (
        <div className="panel">
          <h2>Citations</h2>
          <ul className="mono">
            {f.citations.map((c, i) => (
              <li key={i}>{typeof c === "string" ? c : JSON.stringify(c)}</li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

function Cell({ k, v }) {
  return (
    <div className="cell">
      <div className="k">{k}</div>
      <div className="v">{v}</div>
    </div>
  );
}
