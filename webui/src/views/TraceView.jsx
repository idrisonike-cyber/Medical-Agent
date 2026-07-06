import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const KIND_CLASS = {
  guardrail: "pass",
  decision: "warn",
  tool_call: "",
  transition: "",
};

export default function TraceView() {
  const [traces, setTraces] = useState([]);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => { refresh(); }, []);

  async function refresh() {
    try {
      setTraces(await api.traces());
    } catch (e) {
      setError(e.message);
    }
  }

  async function open(id) {
    setSelected(id);
    setDetail(null);
    try {
      setDetail(await api.traceDetail(id));
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <>
      <div className="panel">
        <h2>Audit trace chain</h2>
        <p className="muted" style={{ marginTop: -4 }}>
          Every envelope transition, guardrail verdict, tool call, and reviewer decision
          is an append-only audit event. Run an insight or a review first to populate this.
        </p>
        <button className="ghost" onClick={refresh}>Refresh</button>
        {error && <div className="error">{error}</div>}
        {traces.length === 0 && <p className="muted">No traces yet.</p>}
        {traces.map((t) => (
          <div
            key={t.trace_id}
            className={`pending-item ${selected === t.trace_id ? "selected" : ""}`}
            onClick={() => open(t.trace_id)}
          >
            <div>
              <div><b>{t.audience || "—"}</b> · <span className="muted">{t.n_events} events</span></div>
              <div className="mono muted" style={{ fontSize: 11 }}>{t.trace_id}</div>
            </div>
            <div className="chips">
              {t.actors.slice(0, 3).map((a) => (
                <span key={a} className="chip">{a}</span>
              ))}
              {t.actors.length > 3 && <span className="chip">+{t.actors.length - 3}</span>}
            </div>
          </div>
        ))}
      </div>

      {detail && (
        <div className="panel">
          <h2>Event chain <span className="muted mono">({detail.events.length})</span></h2>
          <table>
            <thead>
              <tr><th>#</th><th>Actor</th><th>Kind</th><th>Verdict</th><th>Detail</th></tr>
            </thead>
            <tbody>
              {detail.events.map((e, i) => (
                <tr key={e.event_id || i}>
                  <td className="muted">{i + 1}</td>
                  <td className="mono">{e.actor}</td>
                  <td><span className={`chip ${KIND_CLASS[e.kind] || ""}`}>{e.kind}</span></td>
                  <td className="mono">{e.verdict}</td>
                  <td className="mono muted">{fmtDetail(e.detail)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function fmtDetail(d) {
  if (d == null) return "";
  if (typeof d === "string") return d;
  const s = JSON.stringify(d);
  return s.length > 90 ? s.slice(0, 90) + "…" : s;
}
