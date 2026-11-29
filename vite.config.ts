import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  // Sub-path deploys (e.g. GitHub Pages at /<repo>/) set HANDNET_BASE; asset URLs follow it.
  base: process.env.HANDNET_BASE ?? '/',
  plugins: [react()],
  worker: { format: 'es' },
});
