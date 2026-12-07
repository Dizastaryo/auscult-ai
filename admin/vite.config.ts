import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The panel is served by the server at /admin; `npm run dev` proxies the API to a local server.
export default defineConfig({
  base: '/admin/',
  plugins: [react()],
  server: { proxy: { '/admin/api': 'http://127.0.0.1:8000' } },
  build: { outDir: 'dist', emptyOutDir: true },
})
