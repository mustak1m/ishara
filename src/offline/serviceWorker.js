/**
 * Ishara offline service worker (template).
 *
 * vite.config.ts emits this as dist/sw.js and injects the cache version and
 * build precache list at build time. All URLs
 * resolve against self.registration.scope, so root and sub-path deployments
 * both work.
 */
const CACHE_NAME = 'ishara-offline-__ISHARA_CACHE_VERSION__';
const BUILD_PRECACHE = __ISHARA_PRECACHE__;

/** Public files that are copied as-is and are not listed in the Vite bundle. */
const STATIC_PRECACHE = [
  'models/letters/v1/model.json',
  'models/letters/v1/manifest.json',
  'models/words/v3/words_config.json',
  'models/words/v3/addon.json',
  'models/words/v3/words_model.onnx',
  'ort/manifest.json',
  'ort/ort-wasm-simd-threaded.mjs',
  'ort/ort-wasm-simd-threaded.wasm',
  'mediapipe/manifest.json',
  'mediapipe/hand_landmarker.task',
  'mediapipe/holistic_landmarker.task',
  'mediapipe/wasm/vision_wasm_internal.js',
  'mediapipe/wasm/vision_wasm_internal.wasm',
  'mediapipe/wasm/vision_wasm_nosimd_internal.js',
  'mediapipe/wasm/vision_wasm_nosimd_internal.wasm',
];

function precacheUrls() {
  const scope = self.registration.scope;
  const urls = new Set([scope]);
  for (const path of [...BUILD_PRECACHE, ...STATIC_PRECACHE]) {
    urls.add(new URL(path.replace(/^\/+/, ''), scope).href);
  }
  return [...urls];
}

function isWithinScope(rawUrl) {
  try {
    return new URL(rawUrl).origin === self.location.origin &&
      new URL(rawUrl).href.startsWith(self.registration.scope);
  } catch {
    return false;
  }
}

async function precache() {
  const cache = await caches.open(CACHE_NAME);
  const urls = precacheUrls();
  await Promise.all(
    urls.map(async (url) => {
      const response = await fetch(url, { cache: 'reload' });
      if (!response.ok) {
        throw new Error(`Could not precache ${url}: HTTP ${response.status}`);
      }
      await cache.put(url, response);
    }),
  );
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    precache().then(() => self.skipWaiting()),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((key) => key.startsWith('ishara-offline-') && key !== CACHE_NAME)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    })(),
  );
});

async function handleNavigation(request) {
  const cache = await caches.open(CACHE_NAME);
  const scopeUrl = self.registration.scope;
  try {
    const response = await fetch(request);
    if (response.ok && isWithinScope(request.url)) {
      await cache.put(scopeUrl, response.clone());
    }
    return response;
  } catch {
    const cached =
      (await cache.match(request, { ignoreSearch: true })) ??
      (await cache.match(scopeUrl)) ??
      (await cache.match(new URL('index.html', scopeUrl).href));
    if (cached) return cached;
    return new Response('Offline and the app has not been cached yet.', {
      status: 503,
      headers: { 'Content-Type': 'text/plain; charset=utf-8' },
    });
  }
}

async function handleAsset(request) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(request);
  if (cached) return cached;
  try {
    const response = await fetch(request);
    if (response.ok && isWithinScope(request.url)) {
      await cache.put(request, response.clone());
    }
    return response;
  } catch {
    return new Response('', { status: 504, statusText: 'Offline' });
  }
}

self.addEventListener('fetch', (event) => {
  const request = event.request;
  if (request.method !== 'GET') return;
  // Published signs must always come fresh from the server.
  if (new URL(request.url).pathname.includes('/api/')) return;
  if (!isWithinScope(request.url)) return;

  if (request.mode === 'navigate') {
    event.respondWith(handleNavigation(request));
    return;
  }
  event.respondWith(handleAsset(request));
});
