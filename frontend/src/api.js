// Base URL of our FastAPI backend server
export const API_BASE_URL = "http://localhost:8000";

/**
 * Helper that reads an error message from a failed FastAPI JSON response.
 */
async function extractErrorMessage(response) {
  try {
    const data = await response.json();
    if (data?.detail) {
      return data.detail;
    }
  } catch {
    // Response body was not valid JSON; fall back to HTTP status text
  }
  return `Request failed with status ${response.status}`;
}

/**
 * Call GET /api/health to verify that the FastAPI backend is reachable.
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return response.json();
}

/**
 * Call GET /api/documents to fetch the total chunk count and indexed filenames.
 * Returns { total_chunks: number, files: string[] }.
 */
export async function getDocuments() {
  const response = await fetch(`${API_BASE_URL}/api/documents`);

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return response.json();
}

/**
 * Call POST /api/upload with one or more TXT/PDF files using FormData.
 * Returns { indexed_files: string[], chunks_added: number, total_chunks: number }.
 */
export async function uploadDocuments(files) {
  // FormData encodes binary files as multipart/form-data (what FastAPI UploadFile expects)
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  const response = await fetch(`${API_BASE_URL}/api/upload`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return response.json();
}

/**
 * Call DELETE /api/documents/{filename} to remove a file and its chunks from ChromaDB.
 * Returns { deleted_file: string, chunks_removed: number, total_chunks: number }.
 */
export async function deleteDocument(filename) {
  // encodeURIComponent safely encodes spaces or Greek characters in filenames for URLs
  const response = await fetch(
    `${API_BASE_URL}/api/documents/${encodeURIComponent(filename)}`,
    {
      method: "DELETE",
    }
  );

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return response.json();
}

/**
 * Call POST /api/ask with a user question, retrieval count (k), and recent chat history.
 * Returns { answer, sources, reasoning, verified, verification_notes, rewritten_query }.
 */
export async function askQuestion(question, k = 5, history = []) {
  const response = await fetch(`${API_BASE_URL}/api/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ question, k, history }),
  });

  if (!response.ok) {
    throw new Error(await extractErrorMessage(response));
  }

  return response.json();
}
