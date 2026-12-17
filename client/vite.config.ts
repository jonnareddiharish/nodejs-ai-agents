import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Forward /api/* to the Node agent server, so the browser never needs CORS or keys.
    proxy: {
      '/api': 'http://localhost:3001',
    },
  },
})
