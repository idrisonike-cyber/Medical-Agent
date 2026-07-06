import React, { useEffect, useState } from "react";
import { api } from "../api.js";

const REASON_CODES = ["accurate", "incomplete", "unsafe", "tone", "not_grounded", "other"];

export default function ReviewsView() {
  const [meta, setMeta] = useState({ patients: [], audiences: [] });
  const [pending, setPending] = useState([]);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  // submit form
  const [patient, setPatient] = useState("patient-001");
  const [audience, setAudience] = useState("patient");

  // decision form
  const [reviewer, setReviewer] = useState("dr_reviewer");
  const [action, setAction] = useState("approve");
  const [editedText, setEditedText] = useState("");
  const [reasons, setReasons] = useState([]);
  const [outcome, setOutcome] = useState(null);

  useEffect(() => {
    api.patients().then(setMeta).catch((e) => setError(e.message));
    refresh();
  }, []);

  async function refresh() {
    try {
      setPending(await api.pendingReviews());
    } catch (e) {
      setError(e.message);
    }
  }

  async function submit() {
    setBusy(true);
    setError(null);
    setOutcome(null);
    try {
      const res = await api.submitReview(patient, audience, true);
      if (res.status !== "pending_review") {
        setOutcome(`Completed without review (stage: ${res.status}).`);
      }
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function select(id) {
    setSelected(id);
    setDetail(null);
    setOutcome(null);
    try {
      const d = await api.reviewDetail(id);
      setDetail(d);
      setEditedText(draftText(d.payload));
    } catch (e) {
      setError(e.message);
    }
  }

  function toggleReason(rc) {
    setReasons((r) => (r.includes(rc) ? r.filter((x) => x !== rc) : [...r, rc]));
  }

  async function decide() {
    setBusy(true);
    setError(null);
    try {
      const res = await api.decide(selected, {
        action,
        reviewer,
        reason_codes: reasons,
        edited_text: action === "edit" ? editedText : null,
        note: "",
      });
      setOutcome(
        `Resolved → stage: ${res.status}. Delivered: “${res.final?.text?.slice(0, 120) ?? ""}…”`
      );
      setSelected(null);
      setDetail(null);
      await refresh();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="panel">
        <h2>Submit a run for review</h2>
        <p className="muted" style={{ marginTop: -4 }}>
          Forces an HITL interrupt so the run pauses in the queue below (mirrors an
          escalation / QA-sample pause).
        </p>
        <div className="row">
          <label className="field">
            Patient
            <select value={patient} onChange={(e) => setPatient(e.target.value)}>
              {meta.patients.map((p) => <option key={p}>{p}</option>)}
            </select>
          </label>
          <label className="field">
            Audience
            <select value={audience} onChange={(e) => setAudience(e.target.value)}>
              {meta.audiences.map((a) => <option key={a}>{a}</option>)}
            </select>
          </label>
          <button className="primary" onClick={submit} disabled={busy}>
            {busy ? "Working…" : "Submit for review"}
          </button>
          <button className="ghost" onClick={refresh}>Refresh queue</button>
        </div>
        {outcome && <p className="muted" style={{ marginTop: 12 }}>{outcome}</p>}
        {error && <div className="error">{error}</div>}
      </div>

      <div className="panel">
        <h2>Pending reviews ({pending.length})</h2>
        {pending.length === 0 && <p className="muted">Queue is empty.</p>}
        {pending.map((p) => (
          <div
            key={p.review_id}
            className={`pending-item ${selected === p.review_id ? "selected" : ""}`}
            onClick={() => select(p.review_id)}
          >
            <div>
              <div><b>{p.audience}</b> · <span className="muted">{p.kind}</span></div>
              <div className="mono muted" style={{ fontSize: 11 }}>{p.review_id}</div>
            </div>
            <div className="chips">
              {(p.red_flags || []).map((rf, i) => (
                <span key={i} className="chip bad">red flag</span>
              ))}
            </div>
          </div>
        ))}
      </div>

      {detail && (
        <div className="panel">
          <h2>Review · {detail.audience}</h2>
          <h3>Draft insight</h3>
          <div className="insight-text">{draftText(detail.payload) || "(no draft text)"}</div>

          <h3>Decision</h3>
          <div className="row">
            <label className="field">
              Reviewer
              <input type="text" value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
            </label>
            <label className="field">
              Action
              <select value={action} onChange={(e) => setAction(e.target.value)}>
                <option value="approve">approve</option>
                <option value="edit">edit</option>
                <option value="reject">reject</option>
              </select>
            </label>
          </div>

          <h3 style={{ marginTop: 16 }}>Reason codes</h3>
          <div className="chips">
            {REASON_CODES.map((rc) => (
              <span
                key={rc}
                className={`chip ${reasons.includes(rc) ? "pass" : ""}`}
                style={{ cursor: "pointer" }}
                onClick={() => toggleReason(rc)}
              >
                {rc}
              </span>
            ))}
          </div>

          {action === "edit" && (
            <>
              <h3 style={{ marginTop: 16 }}>Edited text</h3>
              <textarea value={editedText} onChange={(e) => setEditedText(e.target.value)} />
            </>
          )}

          <div style={{ marginTop: 16 }}>
            <button className="primary" onClick={decide} disabled={busy}>
              {busy ? "Submitting…" : "Submit decision"}
            </button>
          </div>
        </div>
      )}
    </>
  );
}

function draftText(payload) {
  // Interrupt payload carries the composed draft under "draft_text" (see graph.py).
  return payload?.draft_text || "";
}
