import { useRef, useState } from "react";
import { deleteDocument, uploadDocuments } from "../api";

/**
 * Extract a short uppercase extension badge (e.g. "PDF" or "TXT") from a filename.
 */
function getFileExtension(filename) {
  const parts = filename.split(".");
  if (parts.length < 2) return "DOC";
  return parts[parts.length - 1].toUpperCase().slice(0, 4);
}

/**
 * Left sidebar for uploading TXT/PDF documents (click or drag-and-drop),
 * viewing or deleting indexed files, and adjusting the Top-K retrieval parameter.
 */
function Sidebar({ documents, k, onChangeK, onDocumentsChange, backendOnline }) {
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [deletingFile, setDeletingFile] = useState(null);
  const [feedback, setFeedback] = useState(null); // { type: "success" | "error", text: string }

  // useRef gives direct access to the <input type="file"> DOM element so we can reset it after upload
  const fileInputRef = useRef(null);

  const controlsDisabled = !backendOnline || isUploading || deletingFile !== null;

  function handleFileChange(event) {
    // Convert the browser's FileList into a regular JavaScript array
    const files = Array.from(event.target.files || []);
    setSelectedFiles(files);
    setFeedback(null);
  }

  function handleDragOver(event) {
    // Prevent the browser from opening the dropped file in a new tab
    event.preventDefault();
    if (!controlsDisabled) {
      setIsDragging(true);
    }
  }

  function handleDragLeave() {
    setIsDragging(false);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);

    if (controlsDisabled) return;

    // Keep only .txt and .pdf files from the dropped items
    const droppedFiles = Array.from(event.dataTransfer.files || []);
    const validFiles = droppedFiles.filter((file) => {
      const lower = file.name.toLowerCase();
      return lower.endsWith(".txt") || lower.endsWith(".pdf");
    });

    if (validFiles.length === 0) {
      setFeedback({
        type: "error",
        text: "Only .txt and .pdf files are supported.",
      });
      return;
    }

    setSelectedFiles(validFiles);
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

  let uploadButtonLabel = "Index files";
  if (isUploading) {
    uploadButtonLabel = "Indexing...";
  } else if (selectedFiles.length > 0) {
    uploadButtonLabel = `Index ${selectedFiles.length} file(s)`;
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-section">
        <h2>Knowledge Base</h2>

        <div
          className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
            controlsDisabled ? "dropzone-disabled" : ""
          }`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            id="file-upload"
            className="file-input-hidden"
            type="file"
            accept=".txt,.pdf"
            multiple
            onChange={handleFileChange}
            disabled={controlsDisabled}
          />
          <label htmlFor="file-upload" className="dropzone-label">
            <span className="dropzone-title">Drop TXT or PDF files</span>
            <span className="dropzone-hint">or click to browse</span>
          </label>
        </div>

        {selectedFiles.length > 0 && (
          <ul className="selected-files-list">
            {selectedFiles.map((file, idx) => (
              <li key={`${file.name}-${idx}`} className="selected-file-chip">
                {file.name}
              </li>
            ))}
          </ul>
        )}

        <button
          type="button"
          className="primary-btn"
          onClick={handleUpload}
          disabled={controlsDisabled || selectedFiles.length === 0}
        >
          {uploadButtonLabel}
        </button>

        {feedback && (
          <p className={`feedback feedback-${feedback.type}`}>{feedback.text}</p>
        )}
      </div>

      <div className="sidebar-section">
        <div className="stats-grid">
          <div className="stat-box">
            <span className="stat-label">CHUNKS</span>
            <span className="stat-value">{documents.total_chunks}</span>
          </div>
          <div className="stat-box">
            <span className="stat-label">FILES</span>
            <span className="stat-value">{documents.files.length}</span>
          </div>
        </div>

        <h3 className="section-subtitle">Indexed files</h3>
        {documents.files.length === 0 ? (
          <p className="muted-text">No documents indexed yet.</p>
        ) : (
          <ul className="file-list">
            {documents.files.map((filename) => (
              <li key={filename} className="file-item">
                <div className="file-info">
                  <span className="file-badge">{getFileExtension(filename)}</span>
                  <span className="file-name">{filename}</span>
                </div>
                <button
                  type="button"
                  className="delete-btn"
                  onClick={() => handleDelete(filename)}
                  disabled={controlsDisabled}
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
        <div className="slider-header">
          <label className="field-label" htmlFor="k-slider">
            Retrieved chunks
          </label>
          <span className="mono-pill">K = {String(k).padStart(2, "0")}</span>
        </div>
        <input
          id="k-slider"
          type="range"
          min="1"
          max="10"
          value={k}
          onChange={(event) => onChangeK(Number(event.target.value))}
        />
        <div className="slider-scale" aria-hidden="true">
          <span>1</span>
          <span>5</span>
          <span>10</span>
        </div>
      </div>
    </aside>
  );
}

export default Sidebar;
