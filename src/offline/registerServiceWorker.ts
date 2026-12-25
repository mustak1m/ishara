import { resolveAssetUrl } from '../assetUrl';

type RegisterFn = (url: string, options: { scope: string }) => Promise<unknown>;

export type RegisterServiceWorkerOptions = {
  /** Defaults to import.meta.env.PROD; tests can force either branch. */
  isProduction?: boolean;
  /** Defaults to import.meta.env.BASE_URL. */
  scope?: string;
  /** Defaults to navigator.serviceWorker.register when available. */
  register?: RegisterFn;
  onError?: (cause: unknown) => void;
};

export function serviceWorkerUrl(scope: string = import.meta.env.BASE_URL): string {
  return resolveAssetUrl('sw.js', scope);
}

function normalizeScope(scope: string): string {
  if (scope === '') return '/';
  return scope.endsWith('/') ? scope : `${scope}/`;
}

function defaultRegister(): RegisterFn | null {
  if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) {
    return null;
  }
  return (url, options) => navigator.serviceWorker.register(url, options);
}

/**
 * Register the offline service worker for production builds only. Dev mode
 * and unsupported browsers are safe no-ops. Returns true when registration
 * was attempted. Registration failure never blocks the app.
 */
export function registerServiceWorker(options: RegisterServiceWorkerOptions = {}): boolean {
  const isProduction = options.isProduction ?? import.meta.env.PROD;
  if (!isProduction) return false;

  const register = options.register ?? defaultRegister();
  if (register === null) return false;

  const scope = normalizeScope(options.scope ?? import.meta.env.BASE_URL);
  const url = serviceWorkerUrl(scope);
  const onError =
    options.onError ?? ((cause: unknown) => console.warn('Offline support could not start.', cause));

  try {
    void register(url, { scope }).catch(onError);
  } catch (cause) {
    onError(cause);
  }
  return true;
}
