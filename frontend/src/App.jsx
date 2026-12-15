import { useEffect, useState } from "react";
import { checkHealth } from "./api";

function App() {
  // Track the connection status to the FastAPI backend
  const [status, setStatus] = useState("checking"); // "checking" | "online" | "offline"
  const [errorMessage, setErrorMessage] = useState("");

  // Run once when the page loads (empty dependency array [] means "only on mount")
  useEffect(() => {
    let isCancelled = false;

    async function verifyBackend() {
      try {
        await checkHealth();
        if (!isCancelled) {
          setStatus("online");
          setErrorMessage("");
        }
      } catch (err) {
        if (!isCancelled) {
          setStatus("offline");
          setErrorMessage(err.message);
        }
      }
    }

    verifyBackend();

    // Cleanup function prevents state updates if the component unmounts early
    return () => {
      isCancelled = true;
    };
  }, []);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>Alexandria</h1>
          <p className="subtitle">Personal Knowledge Base Assistant (RAG)</p>
        </div>

        <span className={`status-badge status-${status}`}>
          {status === "checking" && "Checking backend..."}
          {status === "online" && "Backend Online"}
          {status === "offline" && "Backend Offline"}
        </span>
      </header>

      <main className="placeholder-card">
        <h2>Frontend Skeleton Ready</h2>
        <p>
          Next steps: add the document upload sidebar and the grounded Q&amp;A chat
          interface.
        </p>
        {status === "offline" && (
          <p className="error-hint">
            Could not reach FastAPI at <code>http://localhost:8000</code> (
            {errorMessage}). Start it with:{" "}
            <code>uvicorn src.api.server:app --reload</code>
          </p>
        )}
      </main>
    </div>
  );
}

export default App;
