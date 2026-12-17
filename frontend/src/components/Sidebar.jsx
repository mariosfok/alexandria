import { useRef, useState } from "react";
import { deleteDocument, uploadDocuments } from "../api";

/**
 * Left sidebar for uploading TXT/PDF documents, viewing or deleting indexed files,
 * and adjusting the Top-K retrieval parameter.
 */
function Sidebar({ documents, k, onChangeK, onDocumentsChange, backendOnline }) {
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [deletingFile, setDeletingFile] = useState(null);
  const [feedback, setFeedback] = useState(null); // { type: "success" | "error", text: string }

  // useRef gives direct access to the <input type="file"> DOM element so we can reset it after upload
  const fileInputRef = useRef(null);

  function handleFileChange(event) {
    // Convert the browser's FileList into a regular JavaScript array
    const files = Array.from(event.target.files || []);
    setSelectedFiles(files);
    setFeedback(null);
  }

  async function handleUpload() {
    if (selectedFiles.length === 0) return;

    setIsUploading(true);
    setFeedback(null);

    try {
      const result = await uploadDocuments(selectedFiles);
      setFeedback({
        type: "success",
        text: `Indexed ${result.chunks_added} chunks from ${result.indexed_files.length} file(s).`,
      });
      setSelectedFiles([]);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      // Tell the parent App component to refresh the document list from the backend
      await onDocumentsChange();
    } catch (err) {
      setFeedback({
        type: "error",
        text: err.message,
      });
    } finally {
      setIsUploading(false);
    }
  }

  async function handleDelete(filename) {
    // Ask the user to confirm before deleting chunks from the database
    if (!window.confirm(`Remove "${filename}" from the knowledge base?`)) {
      return;
    }

    setDeletingFile(filename);
    setFeedback(null);

    try {
      const result = await deleteDocument(filename);
      setFeedback({
        type: "success",
        text: `Removed "${result.deleted_file}" (${result.chunks_removed} chunks).`,
      });
      // Refresh the document count and list in the parent App component
      await onDocumentsChange();
    } catch (err) {
      setFeedback({
        type: "error",
        text: err.message,
      });
    } finally {
      setDeletingFile(null);
    }
  }

  return (
    <aside className="sidebar">
      <h2>Knowledge Base</h2>

      <div className="sidebar-section">
        <label className="field-label" htmlFor="file-upload">
          Upload TXT or PDF files
        </label>
        <input
          ref={fileInputRef}
          id="file-upload"
          type="file"
          accept=".txt,.pdf"
          multiple
          onChange={handleFileChange}
          disabled={!backendOnline || isUploading || deletingFile !== null}
        />

        <button
          type="button"
          className="primary-btn"
          onClick={handleUpload}
          disabled={
            !backendOnline ||
            selectedFiles.length === 0 ||
            isUploading ||
            deletingFile !== null
          }
        >
          {isUploading ? "Indexing..." : "Index uploaded files"}
        </button>

        {feedback && (
          <p className={`feedback feedback-${feedback.type}`}>{feedback.text}</p>
        )}
      </div>

      <div className="sidebar-section">
        <div className="stat-box">
          <span className="stat-label">Indexed chunks</span>
          <span className="stat-value">{documents.total_chunks}</span>
        </div>

        <h3 className="section-subtitle">Indexed files</h3>
        {documents.files.length === 0 ? (
          <p className="muted-text">No documents indexed yet.</p>
        ) : (
          <ul className="file-list">
            {documents.files.map((filename) => (
              <li key={filename} className="file-item">
                <span className="file-name">{filename}</span>
                <button
                  type="button"
                  className="delete-btn"
                  onClick={() => handleDelete(filename)}
                  disabled={!backendOnline || isUploading || deletingFile !== null}
                  aria-label={`Delete ${filename}`}
                  title={`Delete ${filename}`}
                >
                  {deletingFile === filename ? "..." : "×"}
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="sidebar-section">
        <label className="field-label" htmlFor="k-slider">
          Retrieved chunks (k): <strong>{k}</strong>
        </label>
        <input
          id="k-slider"
          type="range"
          min="1"
          max="10"
          value={k}
          onChange={(event) => onChangeK(Number(event.target.value))}
        />
      </div>
    </aside>
  );
}

export default Sidebar;
