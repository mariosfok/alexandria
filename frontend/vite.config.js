import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vite configuration for the Alexandria React frontend
export default defineConfig({
  plugins: [react()],
  server: {
    // Matches the CORS origin allowed by src/api/server.py
    port: 5173,
  },
});
