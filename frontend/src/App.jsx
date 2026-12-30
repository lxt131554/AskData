import { useState } from "react";
import "./App.css";

const API = (import.meta.env.VITE_ASKDATA_API || "http://localhost:8001").replace(/\/$/, "");
const SESSION = "X-AskData-Session";

function App() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [response, setResponse] = useState(null);
  const [history, setHistory] = useState(null);
  const [token, setToken] = useState(null);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!question.trim() || loading) return;
    setLoading(true);
    setError(null);
    setResponse(null);
    setHistory(null);

    try {
      const headers = { "Content-Type": "application/json" };
      if (token) headers[SESSION] = token;
      const res = await fetch(`${API}/query`, {
        method: "POST",
        headers,
        body: JSON.stringify({ question: question.trim() }),
      });
      const data = await res.json();
      setToken(res.headers.get(SESSION) || token);
      if (!res.ok && !data.message) {
        setError(`The server returned HTTP ${res.status}.`);
      } else {
        setResponse(data);
      }
    } catch {
      setError("Couldn't reach AskData or read its response. Check the API connection.");
    } finally {
      setLoading(false);
    }
  }

  async function session(clear) {
    if (loading || !token) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API}/session`, {
        method: clear ? "DELETE" : "GET",
        headers: { [SESSION]: token },
      });
      if (res.status === 404 || (clear && res.ok)) {
        setToken(null);
        setHistory(null);
        setResponse(null);
        setQuestion("");
        if (res.status === 404) setError("Session expired. Your next question starts a new session.");
      } else if (res.ok) {
        setHistory((await res.json()).history);
      } else {
        setError("Couldn't access this session.");
      }
    } catch {
      setError("Couldn't reach the session service.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app">
      <h1>AskData</h1>
      <p className="subtitle">Ask your database a question in plain English</p>
      <form className="input-row" onSubmit={handleSubmit}>
        <input
          aria-label="Question"
          maxLength={2000}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Which genres have the most tracks?"
          disabled={loading}
        />
        <button disabled={loading || !question.trim()}>{loading ? "Working..." : "Ask"}</button>
      </form>

      {error && <p role="alert" className="error">{error}</p>}
      {response && response.success && (
        <div className="result">
          <p className="hint">Model-generated answer. Check the SQL and rows before using it.</p>
          {response.truncated && (
            <p role="status" className="repair-badge">
              Only the first {response.row_count} rows are shown. This result is incomplete.
            </p>
          )}
          <p className="analysis">{response.analysis}</p>
          {response.repair_rounds > 0 && (
            <p className="repair-badge">Self-repaired in {response.repair_rounds} round(s)</p>
          )}
          <details open>
            <summary>Generated SQL</summary>
            <pre>{response.sql}</pre>
          </details>
          <h3>Data · {response.rows.length} rows shown</h3>
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead>
                <tr>{response.columns.map((col, i) => <th key={i}>{col}</th>)}</tr>
              </thead>
              <tbody>
                {response.rows.map((row, i) => (
                  <tr key={i}>
                    {row.map((cell, j) => <td key={j}>{cell === null ? "NULL" : String(cell)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      {response && !response.success && (
        <p role="alert" className="error">
          {response.message || "No answer could be verified."} {response.exit_reason && `(${response.exit_reason})`}
        </p>
      )}
      {response?.trace_id && (
        <details>
          <summary>Request {response.trace_id}</summary>
          <p>Model calls {response.metrics?.calls} · SQL attempts {response.metrics?.sql_generations} · Tokens {response.metrics?.tokens} (estimated {response.metrics?.estimated_tokens})</p>
          <ol>
            {response.trace?.map((step, i) => <li key={i}>{step.stage} · {step.ms} ms</li>)}
          </ol>
          {response.repair_history?.map((entry, i) => (
            <p key={i}>Round {entry.round} · {entry.error_stage} → {entry.callback_module}</p>
          ))}
        </details>
      )}
      {token && (
        <section>
          <p className="hint">Each question runs independently. Recent activity contains status and timing only.</p>
          <button disabled={loading} onClick={() => session(false)}>Recent activity</button>{" "}
          <button disabled={loading} onClick={() => session(true)}>Clear session</button>
          {history && (
            <ol>
              {history.map((item) => (
                <li key={item.trace_id}>{item.exit_reason} · {item.elapsed_ms} ms · {item.trace_id}</li>
              ))}
            </ol>
          )}
        </section>
      )}
    </main>
  );
}

export default App;
