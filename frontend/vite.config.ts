import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { revisionPreview } from './revisionPreview.mjs';

export default defineConfig({
  plugins: [react(), revisionPreview()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8765',
    },
  },
});
