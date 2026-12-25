import { describe, expect, it } from 'vitest';
import {
  registerServiceWorker,
  serviceWorkerUrl,
} from '../src/offline/registerServiceWorker';

describe('offline service worker registration', () => {
  it('builds the worker URL from the Vite base path', () => {
    expect(serviceWorkerUrl('/')).toBe('/sw.js');
    expect(serviceWorkerUrl('/Ishara/')).toBe('/Ishara/sw.js');
    expect(serviceWorkerUrl('/Ishara')).toBe('/Ishara/sw.js');
    expect(serviceWorkerUrl('./')).toBe('./sw.js');
  });

  it('does not register in development or non-browser environments', () => {
    let called = false;
    expect(
      registerServiceWorker({
        isProduction: false,
        register: () => {
          called = true;
          return Promise.resolve();
        },
      }),
    ).toBe(false);
    expect(called).toBe(false);

    expect(registerServiceWorker({ isProduction: true })).toBe(false);
  });

  it('registers sw.js with the normalized base scope in production', () => {
    const calls: Array<{ url: string; scope: string }> = [];
    const attempted = registerServiceWorker({
      isProduction: true,
      scope: '/Ishara',
      register: (url, options) => {
        calls.push({ url, scope: options.scope });
        return Promise.resolve();
      },
    });
    expect(attempted).toBe(true);
    expect(calls).toEqual([{ url: '/Ishara/sw.js', scope: '/Ishara/' }]);

    calls.length = 0;
    expect(
      registerServiceWorker({
        isProduction: true,
        scope: '',
        register: (url, options) => {
          calls.push({ url, scope: options.scope });
          return Promise.resolve();
        },
      }),
    ).toBe(true);
    expect(calls).toEqual([{ url: '/sw.js', scope: '/' }]);
  });

  it('reports registration failures without throwing', async () => {
    const errors: unknown[] = [];
    expect(
      registerServiceWorker({
        isProduction: true,
        scope: '/',
        register: () => Promise.reject(new Error('blocked')),
        onError: (cause) => errors.push(cause),
      }),
    ).toBe(true);
    await Promise.resolve();
    expect(errors).toHaveLength(1);
    expect((errors[0] as Error).message).toBe('blocked');
  });
});
