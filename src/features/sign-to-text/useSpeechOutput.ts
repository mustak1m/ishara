import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  cancelSpeech,
  getBrowserSpeech,
  speakText,
} from './speech';

export type UseSpeechOutputResult = {
  /** False when the browser has no speechSynthesis support. */
  supported: boolean;
  /** Off by default; the user turns it on with the button. */
  enabled: boolean;
  toggle: () => void;
  /** Speak only while enabled; called from the per-frame callback. */
  speak: (text: string) => boolean;
  /** Speak now regardless of the letters auto-speak toggle (Words mode). */
  speakNow: (text: string) => boolean;
  cancel: () => void;
};

/**
 * Optional text-to-speech for accepted letters. The enabled flag is mirrored
 * in a ref so the per-frame recognition callback reads the latest value
 * without re-subscribing.
 */
export function useSpeechOutput(): UseSpeechOutputResult {
  const browser = useMemo(() => getBrowserSpeech(), []);
  const supported = browser !== null;
  const [enabled, setEnabled] = useState(false);
  const enabledRef = useRef(false);

  const cancel = useCallback(() => {
    if (!browser) return;
    cancelSpeech(browser.synth);
  }, [browser]);

  const speak = useCallback(
    (text: string): boolean => {
      if (!enabledRef.current || !browser) return false;
      return speakText(text, browser.synth, browser.createUtterance);
    },
    [browser],
  );

  const speakNow = useCallback(
    (text: string): boolean => {
      if (!browser) return false;
      return speakText(text, browser.synth, browser.createUtterance);
    },
    [browser],
  );

  const toggle = useCallback(() => {
    if (!browser) return;
    const next = !enabledRef.current;
    enabledRef.current = next;
    setEnabled(next);
    if (next) {
      // A user gesture (the button click) also unlocks speech on mobile browsers.
      speakText('Speech on', browser.synth, browser.createUtterance);
    } else {
      cancelSpeech(browser.synth);
    }
  }, [browser]);

  useEffect(() => {
    return () => {
      if (browser) cancelSpeech(browser.synth);
    };
  }, [browser]);

  return { supported, enabled, toggle, speak, speakNow, cancel };
}
