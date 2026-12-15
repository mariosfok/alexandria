// Base URL of our FastAPI backend server
export const API_BASE_URL = "http://localhost:8000";

/**
 * Call GET /api/health to verify that the FastAPI backend is reachable.
 * Returns the parsed JSON object (e.g. { status: "ok", service: "alexandria" }).
 */
export async function checkHealth() {
  const response = await fetch(`${API_BASE_URL}/api/health`);

  if (!response.ok) {
    throw new Error(`Backend responded with status ${response.status}`);
  }

  return response.json();
}
