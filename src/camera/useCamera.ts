import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';

export type CameraStatus = 'idle' | 'requesting' | 'active' | 'error';

export type CameraErrorCode =
  | 'unsupported'
  | 'insecure-context'
  | 'permission-denied'
  | 'not-found'
  | 'busy'
  | 'overconstrained'
  | 'playback-failed'
  | 'unknown';

export type CameraError = { code: CameraErrorCode; message: string };

/** Same request as the prototype: front camera, ideally 640x480, no audio. */
export const CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  audio: false,
  video: {
    width: { ideal: 640 },
    height: { ideal: 480 },
    facingMode: 'user',
  },
};

function errorNameOf(cause: unknown): string | null {
  if (typeof cause === 'object' && cause !== null && 'name' in cause) {
    const name = (cause as { name?: unknown }).name;
    if (typeof name === 'string') return name;
  }
  return null;
}

function errorMessageOf(cause: unknown): string | null {
  if (typeof cause === 'object' && cause !== null && 'message' in cause) {
    const message = (cause as { message?: unknown }).message;
    if (typeof message === 'string' && message.trim() !== '') return message.trim();
  }
  if (typeof cause === 'string' && cause.trim() !== '') return cause.trim();
  return null;
}

/** Turn a getUserMedia / DOMException failure into a plain, shown message. */
export function describeCameraError(cause: unknown): CameraError {
  const name = errorNameOf(cause);
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return {
        code: 'permission-denied',
        message:
          'Camera permission was denied. Allow camera access in your browser settings and try again.',
      };
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return { code: 'not-found', message: 'No camera was found on this device.' };
    case 'NotReadableError':
    case 'TrackStartError':
      return {
        code: 'busy',
        message:
          'The camera is busy or could not be started. Close other apps using it and try again.',
      };
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return {
        code: 'overconstrained',
        message: 'This camera does not support the requested video settings.',
      };
    case 'SecurityError':
      return {
        code: 'insecure-context',
        message: 'Camera access was blocked by the browser. Camera access needs HTTPS or localhost.',
      };
    case 'AbortError':
      return {
        code: 'unknown',
        message: 'Camera start was aborted. Check the camera is connected, then try again.',
      };
    default: {
      const detail = errorMessageOf(cause);
      return {
        code: 'unknown',
        message: detail
          ? `Could not start the camera: ${detail}`
          : 'Could not start the camera. Check that a camera is connected and allowed, then try again.',
      };
    }
  }
}

/** Pure support check, extracted so it can be unit tested without a browser. */
export function checkCameraAvailability(
  hasGetUserMedia: boolean,
  isSecureContext: boolean | undefined,
): CameraError | null {
  if (hasGetUserMedia) return null;
  if (isSecureContext === false) {
    return {
      code: 'insecure-context',
      message: 'Camera access needs HTTPS (or localhost). Open the site over HTTPS and try again.',
    };
  }
  return {
    code: 'unsupported',
    message: 'Camera access is not supported in this browser. Try a recent Chrome, Edge or Safari.',
  };
}

export function cameraSupportError(): CameraError | null {
  const hasGetUserMedia =
    typeof navigator !== 'undefined' &&
    navigator.mediaDevices !== undefined &&
    typeof navigator.mediaDevices.getUserMedia === 'function';
  const isSecureContext = typeof window !== 'undefined' ? window.isSecureContext : undefined;
  return checkCameraAvailability(hasGetUserMedia, isSecureContext);
}

function stopStream(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // A track that has already ended is fine to ignore.
    }
  }
}

export type UseCameraResult = {
  status: CameraStatus;
  error: CameraError | null;
  isActive: boolean;
  start: () => Promise<void>;
  stop: () => void;
};

/**
 * Own the camera MediaStream for one video element.
 *
 * - start() asks for the front camera, attaches it to videoRef and plays it.
 * - stop() stops every track, clears srcObject and resets status/error.
 * - Unmount stops every track and cancels any pending start; Strict Mode's
 *   mount/cleanup/mount cycle is safe because stale requests are ignored.
 */
export function useCamera(videoRef: RefObject<HTMLVideoElement | null>): UseCameraResult {
  const [status, setStatus] = useState<CameraStatus>('idle');
  const [error, setError] = useState<CameraError | null>(null);
  const statusRef = useRef<CameraStatus>('idle');
  const streamRef = useRef<MediaStream | null>(null);
  const requestRef = useRef(0);
  const mountedRef = useRef(false);

  const updateStatus = useCallback((next: CameraStatus) => {
    statusRef.current = next;
    if (mountedRef.current) setStatus(next);
  }, []);

  const releaseStream = useCallback(() => {
    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) stopStream(stream);
    const video = videoRef.current;
    if (video) {
      try {
        video.srcObject = null;
      } catch {
        // Ignore a video element that is already torn down.
      }
      try {
        video.pause();
      } catch {
        // Pausing an unplayed or detached video can throw; cleanup must continue.
      }
    }
  }, [videoRef]);

  const stop = useCallback(() => {
    requestRef.current += 1;
    releaseStream();
    updateStatus('idle');
    if (mountedRef.current) setError(null);
  }, [releaseStream, updateStatus]);

  // Stop camera tracks when the component unmounts (including Strict Mode's
  // synthetic unmount after the first mount).
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestRef.current += 1;
      releaseStream();
    };
  }, [releaseStream]);

  const start = useCallback(async () => {
    if (statusRef.current === 'requesting' || statusRef.current === 'active') return;

    const unavailable = cameraSupportError();
    if (unavailable) {
      if (mountedRef.current) {
        setError(unavailable);
        updateStatus('error');
      }
      return;
    }

    const video = videoRef.current;
    if (!video) {
      if (mountedRef.current) {
        setError({
          code: 'unknown',
          message: 'The camera preview is not ready yet. Try again in a moment.',
        });
        updateStatus('error');
      }
      return;
    }

    requestRef.current += 1;
    const requestId = requestRef.current;
    releaseStream();
    if (mountedRef.current) {
      setError(null);
      updateStatus('requesting');
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia(CAMERA_CONSTRAINTS);
      if (requestId !== requestRef.current || !mountedRef.current) {
        stopStream(stream);
        return;
      }
      streamRef.current = stream;
      video.srcObject = stream;

      try {
        await video.play();
      } catch {
        if (requestId !== requestRef.current) {
          if (streamRef.current === stream) releaseStream();
          return;
        }
        if (streamRef.current === stream) releaseStream();
        if (mountedRef.current) {
          setError({
            code: 'playback-failed',
            message: 'Camera started, but the preview could not play. Try again.',
          });
          updateStatus('error');
        }
        return;
      }

      if (requestId !== requestRef.current || !mountedRef.current) {
        if (streamRef.current === stream) releaseStream();
        return;
      }

      updateStatus('active');
      setError(null);
    } catch (cause) {
      if (requestId !== requestRef.current || !mountedRef.current) return;
      releaseStream();
      setError(describeCameraError(cause));
      updateStatus('error');
    }
  }, [releaseStream, updateStatus, videoRef]);

  return { status, error, isActive: status === 'active', start, stop };
}
