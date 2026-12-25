import { describe, expect, it } from 'vitest';
import {
  CAMERA_CONSTRAINTS,
  cameraSupportError,
  checkCameraAvailability,
  describeCameraError,
} from '../src/camera/useCamera';

describe('camera constraints and availability', () => {
  it('requests the front camera at an ideal 640x480 with no audio, like the prototype', () => {
    expect(CAMERA_CONSTRAINTS).toEqual({
      audio: false,
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode: 'user',
      },
    });
  });

  it('reports HTTPS, unsupported and available environments', () => {
    expect(checkCameraAvailability(true, false)).toBeNull();
    expect(checkCameraAvailability(false, false)).toMatchObject({
      code: 'insecure-context',
    });
    expect(checkCameraAvailability(false, true)).toMatchObject({ code: 'unsupported' });
    expect(checkCameraAvailability(false, undefined)).toMatchObject({ code: 'unsupported' });
  });

  it('returns an unsupported error in the Node test environment', () => {
    expect(cameraSupportError()).toMatchObject({ code: 'unsupported' });
  });
});

describe('describeCameraError', () => {
  it.each([
    ['NotAllowedError', 'permission-denied', /permission was denied/],
    ['PermissionDeniedError', 'permission-denied', /permission was denied/],
    ['NotFoundError', 'not-found', /No camera was found/],
    ['DevicesNotFoundError', 'not-found', /No camera was found/],
    ['NotReadableError', 'busy', /busy or could not be started/],
    ['TrackStartError', 'busy', /busy or could not be started/],
    ['OverconstrainedError', 'overconstrained', /does not support the requested/],
    ['ConstraintNotSatisfiedError', 'overconstrained', /does not support the requested/],
    ['SecurityError', 'insecure-context', /HTTPS or localhost/],
    ['AbortError', 'unknown', /was aborted/],
  ] as const)('maps %s to %s', (name, code, pattern) => {
    const error = describeCameraError({ name, message: 'browser detail' });

    expect(error.code).toBe(code);
    expect(error.message).toMatch(pattern);
  });

  it('includes a detail message for unknown failures without exposing an empty one', () => {
    expect(describeCameraError(new Error('driver failed'))).toEqual({
      code: 'unknown',
      message: 'Could not start the camera: driver failed',
    });
    expect(describeCameraError({ name: 'WeirdError', message: '   ' })).toEqual({
      code: 'unknown',
      message:
        'Could not start the camera. Check that a camera is connected and allowed, then try again.',
    });
    expect(describeCameraError(null).code).toBe('unknown');
    expect(describeCameraError('permission prompt closed').message).toContain(
      'permission prompt closed',
    );
  });
});
