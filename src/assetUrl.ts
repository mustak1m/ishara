/**
 * Join a public asset path onto the Vite base URL without hard-coding root.
 * Uses import.meta.env.BASE_URL so sub-path deploys (for example GitHub Pages
 * project sites) load models, MediaPipe wasm and task files from that base.
 */
export function resolveAssetUrl(
  path: string,
  baseUrl: string = import.meta.env.BASE_URL,
): string {
  const normalizedBase = baseUrl === '' ? '/' : baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${path.replace(/^\/+/, '')}`;
}
