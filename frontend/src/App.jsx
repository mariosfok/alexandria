import { useEffect, useState } from "react";
import { checkHealth, getDocuments } from "./api";
import ChatArea from "./components/ChatArea.jsx";
import Sidebar from "./components/Sidebar.jsx";

function App() {
  // Backend connection state
  const [status, setStatus] = useState("checking"); // "checking" | "online" | "offline"
  const [errorMessage, setErrorMessage] = useState("");

  // Knowledge base summary returned by GET /api/documents
  const [documents, setDocuments] = useState({ total_chunks: 0, files: [] });

  // Number of chunks to retrieve per question (shared between Sidebar and ChatArea)
  const [k, setK] = useState(5);

  async function refreshDocuments() {
    try {
      const data = await getDocuments();
      setDocuments(data);
    } catch {
      // Keep the last known state if the refresh fails
    }
  }

  // Run once on page load to check backend health and load the indexed file list
  useEffect(() => {
    let isCancelled = false;

    async function initialize() {
      try {
        await checkHealth();
        const docs = await getDocuments();
        if (!isCancelled) {
          setStatus("online");
          setErrorMessage("");
          setDocuments(docs);
        }
      } catch (err) {
        if (!isCancelled) {
          setStatus("offline");
          setErrorMessage(err.message);
        }
      }
    }

    initialize();

    return () => {
      isCancelled = true;
    };
  }, []);

  return (
    <div className="app-shell">
      <header className="app-topbar">
        <div className="topbar-left">
          {/* Subtle retro 4-bar warm color bookmark emblem + app title */}
          <div className="brand-lockup">
            <span className="retro-mark" aria-hidden="true">
              <i />
              <i />
              <i />
              <i />
            </span>
            <h1>Alexandria</h1>
            <span className="brand-tag">LIBRARY · RAG</span>
          </div>
        </div>

        <span className={`status-badge status-${status}`}>
          <span className="status-dot" aria-hidden="true" />
          {status === "checking" && "Checking"}
          {status === "online" && "Online"}
          {status === "offline" && "Offline"}
        </span>
      </header>

      <div className="workspace-layout">
        <Sidebar
          documents={documents}
          k={k}
          onChangeK={setK}
          onDocumentsChange={refreshDocuments}
          backendOnline={status === "online"}
        />

        <ChatArea
          k={k}
          backendOnline={status === "online"}
          offlineError={status === "offline" ? errorMessage : ""}
        />
      </div>
    </div>
  );
}

export default App;
