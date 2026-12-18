import { defineConfig } from 'vite';

// GitHub Pages serves the site under /<repo>/; PAGES_BASE is set by the Pages workflow.
export default defineConfig({
  base: process.env.PAGES_BASE ?? '/',
  build: { target: 'es2022', chunkSizeWarningLimit: 2000 },
  optimizeDeps: { exclude: ['@mujoco/mujoco'] },
});
