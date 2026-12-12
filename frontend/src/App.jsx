import { useEffect, useState } from "react";
import RichText from "./RichText.jsx";

const TABS = [
  { id: "summary", label: "Global Summary" },
  { id: "local", label: "Local Chunks" },
  { id: "evidence", label: "FAIV Evidence" },
  { id: "evaluation", label: "Evaluation" },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [mode, setMode] = useState("url");
  const [videoSource, setVideoSource] = useState("");
  const [file, setFile] = useState(null);
  const [referenceNotes, setReferenceNotes] = useState("");
  const [apiAccessKey, setApiAccessKey] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [activeTab, setActiveTab] = useState("summary");

  useEffect(() => {
    fetch("/health")
      .then((res) => res.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: "unreachable", llm_ready: false }));
  }, []);

  function authHeaders(extra = {}) {
    const headers = { ...extra };
    if (apiAccessKey.trim()) {
      headers["X-API-Key"] = apiAccessKey.trim();
    }
    return headers;
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    if (mode === "url" && !videoSource.trim()) {
      setError("Please enter a YouTube URL or local server file path.");
      return;
    }
    if (mode === "upload" && !file) {
      setError("Please choose a video or audio file to upload.");
      return;
    }

    setLoading(true);
    try {
      let response;
      if (mode === "url") {
        response = await fetch("/api/v1/summarize", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({
            video_source: videoSource.trim(),
            reference_notes: referenceNotes.trim() || null,
          }),
        });
      } else {
        const formData = new FormData();
        formData.append("file", file);
        if (referenceNotes.trim()) {
          formData.append("reference_notes", referenceNotes.trim());
        }
        response = await fetch("/api/v1/summarize/upload", {
          method: "POST",
          headers: authHeaders(),
          body: formData,
        });
      }

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Summarization request failed.");
      }
      setResult(data);
      setActiveTab("summary");
    } catch (err) {
      setError(err.message || "Unexpected error.");
    } finally {
      setLoading(false);
    }
  }

  async function handleExport(fmt) {
    if (!result?.global_summary) return;
    setError("");
    try {
      const response = await fetch(`/api/v1/export/${fmt}`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ global_summary: result.global_summary }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `Failed to export ${fmt.toUpperCase()}.`);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `lecture_summary.${fmt}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message || "Export failed.");
    }
  }

  const gsum = result?.global_summary || {};
  const localSums = result?.local_summaries || [];
  const evidence = result?.faiv_report?.evidence_mapping || [];
  const evalReport = result?.evaluation_report || {};

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1 className="title">AI Video Lecture Summarizer</h1>
          <p className="subtitle">
            Multi-modal LangGraph summarization, FAIV fact-checking &amp; evaluation
          </p>
        </div>
        <span className={`badge ${health?.llm_ready ? "ok" : "err"}`}>
          {health?.status === "ok"
            ? health.llm_ready
              ? "API Ready"
              : "Missing LLM Key"
            : "Backend Offline"}
        </span>
      </header>

      <form className="card" onSubmit={handleSubmit}>
        <div className="mode-switch">
          <button
            type="button"
            className={`tab-btn ${mode === "url" ? "active" : ""}`}
            onClick={() => setMode("url")}
          >
            YouTube URL / Path
          </button>
          <button
            type="button"
            className={`tab-btn ${mode === "upload" ? "active" : ""}`}
            onClick={() => setMode("upload")}
          >
            Upload File
          </button>
        </div>

        {mode === "url" ? (
          <>
            <label htmlFor="video-source">Lecture URL or Server File Path</label>
            <input
              id="video-source"
              type="text"
              placeholder="https://www.youtube.com/watch?v=..."
              value={videoSource}
              onChange={(e) => setVideoSource(e.target.value)}
            />
          </>
        ) : (
          <>
            <label htmlFor="video-file">Video or Audio File (.mp4, .mkv, .mp3, .wav)</label>
            <input
              id="video-file"
              type="file"
              accept=".mp4,.mkv,.avi,.mov,.webm,.mp3,.wav,.m4a"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </>
        )}

        <label htmlFor="ref-notes">Reference Notes (optional, for BERTScore)</label>
        <textarea
          id="ref-notes"
          placeholder="Optional ground-truth notes..."
          value={referenceNotes}
          onChange={(e) => setReferenceNotes(e.target.value)}
        />

        {health?.auth_enabled && (
          <>
            <label htmlFor="access-key">API Access Key</label>
            <input
              id="access-key"
              type="password"
              placeholder="X-API-Key"
              value={apiAccessKey}
              onChange={(e) => setApiAccessKey(e.target.value)}
            />
          </>
        )}

        <button className="btn-primary" type="submit" disabled={loading}>
          {loading ? "Processing Lecture..." : "Summarize Lecture"}
        </button>
      </form>

      {error && <div className="error-box">{error}</div>}

      {result && (
        <>
          <div className="tabs">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`tab-btn ${activeTab === t.id ? "active" : ""}`}
                onClick={() => setActiveTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>

          {activeTab === "summary" && (
            <div className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: "0.75rem" }}>
                <strong>Structured Lecture Summary</strong>
                <div className="row">
                  <button type="button" className="btn-secondary" onClick={() => handleExport("md")}>
                    Download .md
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => handleExport("txt")}>
                    Download .txt
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => handleExport("pdf")}>
                    Download .pdf
                  </button>
                </div>
              </div>
              <RichText text={gsum.structured_summary || "No summary generated."} />

              {gsum.key_concepts?.length > 0 && (
                <div style={{ marginTop: "1rem" }}>
                  <strong>Key Concepts</strong>
                  <ul>
                    {gsum.key_concepts.map((c, i) => (
                      <li key={i}>
                        <RichText text={c} />
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {gsum.study_notes?.length > 0 && (
                <div style={{ marginTop: "1rem" }}>
                  <strong>Study Notes</strong>
                  <ul>
                    {gsum.study_notes.map((n, i) => (
                      <li key={i}>
                        <RichText text={n} />
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {activeTab === "local" && (
            <div>
              {localSums.length === 0 ? (
                <div className="card muted">No local chunk summaries available.</div>
              ) : (
                localSums.map((ls) => (
                  <div className="card" key={ls.chunk_id}>
                    <strong>Chunk {ls.chunk_id + 1}</strong>
                    <div style={{ margin: "0.5rem 0" }}>
                      <RichText text={ls.important_explanation} />
                    </div>
                    {ls.key_concepts?.length > 0 && (
                      <>
                        <span className="muted">Key Concepts:</span>
                        <ul>
                          {ls.key_concepts.map((c, idx) => (
                            <li key={idx}>
                              <RichText text={c} />
                            </li>
                          ))}
                        </ul>
                      </>
                    )}
                    {ls.technical_definitions?.length > 0 && (
                      <div style={{ marginTop: "0.6rem" }}>
                        <span className="muted">Technical Definitions:</span>
                        <ul>
                          {ls.technical_definitions.map((d, idx) => (
                            <li key={idx}>
                              <RichText text={d} />
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "evidence" && (
            <div>
              {evidence.length === 0 ? (
                <div className="card muted">No FAIV evidence mappings generated.</div>
              ) : (
                evidence.map((item, idx) => (
                  <div className="card" key={idx}>
                    <div className="row" style={{ justifyContent: "space-between", marginBottom: "0.5rem" }}>
                      <span className={`badge ${item.verification === "SUPPORTED" ? "ok" : "err"}`}>
                        {item.verification}
                      </span>
                      <span className="muted">{item.supporting_timestamp}</span>
                    </div>
                    <p style={{ marginTop: 0 }}>
                      <strong>Statement:</strong> {item.sentence}
                    </p>
                    <p className="muted" style={{ marginBottom: 0 }}>
                      <strong>Evidence:</strong> &ldquo;{item.supporting_evidence}&rdquo;
                    </p>
                  </div>
                ))
              )}
            </div>
          )}

          {activeTab === "evaluation" && (
            <div className="grid-2">
              <div className="card">
                <strong>G-Eval (LLM-as-a-Judge)</strong>
                <div style={{ marginTop: "0.75rem" }}>
                  <div className="metric-line">
                    <span>Overall</span>
                    <strong>{evalReport.overall_score ?? "0.0"} / 5.0</strong>
                  </div>
                  <div className="metric-line">
                    <span>Coherence</span>
                    <span>{evalReport.coherence_score ?? "0.0"} / 5.0</span>
                  </div>
                  <div className="metric-line">
                    <span>Completeness</span>
                    <span>{evalReport.completeness_score ?? "0.0"} / 5.0</span>
                  </div>
                  <div className="metric-line">
                    <span>Factual Accuracy</span>
                    <span>{evalReport.factual_accuracy_score ?? "0.0"} / 5.0</span>
                  </div>
                  <div className="metric-line">
                    <span>Technical Accuracy</span>
                    <span>{evalReport.technical_accuracy_score ?? "0.0"} / 5.0</span>
                  </div>
                  <div className="metric-line">
                    <span>Hallucination-Free</span>
                    <span>{evalReport.hallucination_score ?? "0.0"} / 5.0</span>
                  </div>
                </div>
              </div>

              <div className="card">
                <strong>BERTScore</strong>
                <div style={{ marginTop: "0.75rem" }}>
                  <div className="metric-line">
                    <span>F1 Score</span>
                    <strong>{evalReport.bert_f1 ?? "0.0000"}</strong>
                  </div>
                  <div className="metric-line">
                    <span>Precision</span>
                    <span>{evalReport.bert_precision ?? "0.0000"}</span>
                  </div>
                  <div className="metric-line">
                    <span>Recall</span>
                    <span>{evalReport.bert_recall ?? "0.0000"}</span>
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
