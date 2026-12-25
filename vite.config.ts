import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import type { Plugin } from 'vite';
import { defineConfig } from 'vitest/config';

const SERVICE_WORKER_TEMPLATE = fileURLToPath(
  new URL('./src/offline/serviceWorker.js', import.meta.url),
);

/**
 * Emit dist/sw.js from src/offline/serviceWorker.js, embedding the hashed
 * build files and a cache version derived from their contents. The version
 * changes whenever the build changes, so a new service worker installs and
 * old caches are removed.
 */
function offlineServiceWorker(): Plugin {
  return {
    name: 'ishara-offline-service-worker',
    apply: 'build',
    generateBundle(_options, bundle) {
      const files = new Set<string>(['index.html']);
      for (const fileName of Object.keys(bundle)) {
        if (!fileName.endsWith('.map')) files.add(fileName);
      }
      const sorted = [...files].sort();

      const hash = createHash('sha256');
      for (const fileName of sorted) {
        hash.update(fileName);
        const item = bundle[fileName];
        if (item?.type === 'chunk') {
          hash.update(item.code);
        } else if (item?.type === 'asset') {
          hash.update(typeof item.source === 'string' ? item.source : Buffer.from(item.source));
        }
      }
      const version = hash.digest('hex').slice(0, 12);

      const template = readFileSync(SERVICE_WORKER_TEMPLATE, 'utf8');
      const source = template
        .replaceAll('__ISHARA_CACHE_VERSION__', version)
        .replaceAll('__ISHARA_PRECACHE__', JSON.stringify(sorted));

      this.emitFile({ type: 'asset', fileName: 'sw.js', source });
    },
  };
}

// The site is a static app that may be hosted at a sub-path (for example a
// GitHub Pages project site). Set VITE_BASE to e.g. "/Ishara/" at build time;
// code must read the base from import.meta.env.BASE_URL, never hard-code it.
export default defineConfig({
  plugins: [react(), offlineServiceWorker()],
  base: process.env.VITE_BASE ?? '/',
  test: {
    include: ['tests/**/*.test.{ts,tsx}'],
    environment: 'node',
  },
});
