import { describe, expect, it } from 'vitest';
import {
  cancelSpeech,
  getBrowserSpeech,
  speakText,
  SPEECH_LANGUAGE,
  SPEECH_RATE,
  type SpeechSynthesisLike,
} from '../src/features/sign-to-text/speech';

function fakeUtterance(text: string): SpeechSynthesisUtterance {
  return { text, lang: '', rate: 1 } as unknown as SpeechSynthesisUtterance;
}

function fakeSynth(options: { cancelThrows?: boolean; speakThrows?: boolean } = {}) {
  const events: string[] = [];
  const spoken: SpeechSynthesisUtterance[] = [];
  let cancels = 0;
  const synth: SpeechSynthesisLike = {
    cancel: () => {
      if (options.cancelThrows) throw new Error('cancel failed');
      cancels += 1;
      events.push('cancel');
    },
    speak: (utterance) => {
      if (options.speakThrows) throw new Error('speak failed');
      spoken.push(utterance);
      events.push('speak');
    },
  };
  return { synth, events, spoken, get cancels() { return cancels; } };
}

describe('speech output', () => {
  it('is unavailable in a non-browser environment', () => {
    expect(getBrowserSpeech()).toBeNull();
  });

  it('speaks trimmed text with the configured language and rate', () => {
    const fake = fakeSynth();
    const ok = speakText(' A ', fake.synth, fakeUtterance);

    expect(ok).toBe(true);
    expect(fake.events).toEqual(['cancel', 'speak']);
    expect(fake.spoken).toHaveLength(1);
    expect(fake.spoken[0]?.text).toBe('A');
    expect(fake.spoken[0]?.lang).toBe(SPEECH_LANGUAGE);
    expect(fake.spoken[0]?.rate).toBe(SPEECH_RATE);
  });

  it('does nothing for empty text', () => {
    const fake = fakeSynth();
    expect(speakText('   ', fake.synth, fakeUtterance)).toBe(false);
    expect(fake.events).toEqual([]);
  });

  it('returns false instead of throwing when speech fails', () => {
    const cancelFails = fakeSynth({ cancelThrows: true });
    expect(speakText('B', cancelFails.synth, fakeUtterance)).toBe(false);
    expect(cancelFails.events).toEqual([]);

    const speakFails = fakeSynth({ speakThrows: true });
    expect(speakText('C', speakFails.synth, fakeUtterance)).toBe(false);
    expect(() => cancelSpeech(speakFails.synth)).not.toThrow();
    expect(() => cancelSpeech(cancelFails.synth)).not.toThrow();
  });

  it('cancels current speech', () => {
    const fake = fakeSynth();
    cancelSpeech(fake.synth);
    expect(fake.cancels).toBe(1);
    expect(fake.events).toEqual(['cancel']);
  });
});
