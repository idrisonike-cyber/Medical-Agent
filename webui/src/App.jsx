import React, { useState } from "react";
import InsightsView from "./views/InsightsView.jsx";
import ReviewsView from "./views/ReviewsView.jsx";
import TraceView from "./views/TraceView.jsx";
import EvalView from "./views/EvalView.jsx";

const TABS = [
  { id: "insights", label: "Generate insights", C: InsightsView },
  { id: "reviews", label: "Clinician review", C: ReviewsView },
  { id: "traces", label: "Trace viewer", C: TraceView },
  { id: "eval", label: "Eval dashboard", C: EvalView },
];

export default function App() {
  const [tab, setTab] = useState("insights");
  const Active = TABS.find((t) => t.id === tab).C;

  return (
    <div className="app">
      <header className="top">
        <h1>Medical Insights Agents</h1>
        <span className="sub">
          LangGraph · Perception → Reasoning → Action → Memory · 5-step guardrail gate
        </span>
      </header>

      <div className="disclaimer">
        ⚠️ Clinical decision support, <b>not a medical device</b>. Does not diagnose or
        prescribe. Running in deterministic mock mode.
      </div>

      <nav className="tabs">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={t.id === tab ? "active" : ""}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      <Active />
    </div>
  );
}
