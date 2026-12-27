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

/**
 * Dev server only: onnxruntime-web loads its .mjs from public/ort/ with a
 * dynamic import(), which Vite rejects ("This file is in /public"). Serve the
 * file as it is, before Vite's own handling.
 */
function serveOrtModuleInDev(): Plugin {
  const name = 'ort/ort-wasm-simd-threaded.mjs';
  const file = fileURLToPath(new URL(`./public/${name}`, import.meta.url));
  return {
    name: 'ishara-serve-ort-module',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use((request, response, next) => {
        if (!request.url?.split('?')[0]?.endsWith(`/${name}`)) return next();
        response.setHeader('Content-Type', 'text/javascript');
        response.end(readFileSync(file));
      });
    },
  };
}

/**
 * onnxruntime-web's wasm build contains a fallback `new URL(..., import.meta.url)`
 * for its wasm binary. We always point ORT at the self-hosted files in
 * public/ort/ via env.wasm.wasmPaths, so Vite's emitted hashed copy in
 * assets/ would only be an unused 15 MB duplicate of public/ort/*.wasm.
 */
function dropUnusedOrtWasmAsset(): Plugin {
  return {
    name: 'ishara-drop-unused-ort-wasm',
    apply: 'build',
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (
          /^assets\/ort-wasm-.*\.wasm$/.test(fileName)
        ) {
          delete bundle[fileName];
        }
      }
    },
  };
}

// The site is a static app that may be hosted at a sub-path (for example a
// GitHub Pages project site). Set VITE_BASE to e.g. "/Ishara/" at build time;
// code must read the base from import.meta.env.BASE_URL, never hard-code it.
export default defineConfig({
  server: {
    fs: {
      // Allow serving files from public/ort even when Vite thinks they are imports
      allow: ['.', './public/ort'],
    },
  },
  plugins: [react(), serveOrtModuleInDev(), dropUnusedOrtWasmAsset(), offlineServiceWorker()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  base: process.env.VITE_BASE ?? '/',
  worker: {
    format: 'es',
  },
  test: {
    include: ['tests/**/*.test.{ts,tsx}'],
    environment: 'node',
  },
  resolve: {
    alias: {
      '/ort$': new URL('./public/ort/ort-wasm-simd-threaded.mjs', import.meta.url).pathname,
      '/ort/ort-wasm-simd-threaded.mjs$': new URL('./public/ort/ort-wasm-simd-threaded.mjs', import.meta.url).pathname,
      '/ort/ort-wasm-simd-threaded.wasm$': new URL('./public/ort/ort-wasm-simd-threaded.wasm', import.meta.url).pathname,
      '/ort/manifest.json$': new URL('./public/ort/manifest.json', import.meta.url).pathname,
    },
  },
});