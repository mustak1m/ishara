import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import App from '../src/App';
import { LETTER_CLASSES } from '../src/recognition/types';

describe('App sign-to-text screen', () => {
  it('renders the preview, decoder output and text controls', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toContain('ASL fingerspelling, in the browser');
    expect(html).toContain('Sign to text');
    expect(html).toContain('Loading letter model and hand tracking');
    expect(html).toContain('Start camera');
    expect(html).toContain('Stop camera');
    expect(html).toContain('Camera preview');
    expect(html).toContain('Mirrored camera preview');
    expect(html).toMatch(/<canvas[^>]*aria-label="Mirrored camera preview"/);
    expect(html).toContain('Current letter');
    expect(html).toContain('no hand');
    expect(html).toContain('Letter hold progress');
    expect(html).toContain('Recognised text');
    expect(html).toContain('⌫ Delete');
    expect(html).toContain('Space');
    expect(html).toContain('Clear');
    expect(html).toContain('Turn on Speak aloud to hear each added letter.');
    expect(html).toContain('Speak aloud: off');
    expect(html).toContain('aria-pressed="false"');
    expect(html).toContain('not a general translator');
  });

  it('starts with camera controls guarded and no errors until loading settles', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Start camera<\/button>/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Stop camera<\/button>/);
    expect(html).not.toContain('Retry loading');
    expect(html).not.toContain('role="alert"');
    expect(html).toContain('aria-valuenow="0"');
    expect(html).not.toContain('Save result');
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Speak aloud: off<\/button>/);
  });

  it('renders test mode with personal samples off by default and no results yet', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toContain('Check accuracy (test mode)');
    expect(html).toContain('Test me on all 24 letters');
    expect(html).toContain('Use my taught samples in this test (off by default)');
    expect(html).toContain('No taught samples yet, so tests run on the model alone.');

    const checkbox = /<input[^>]*type="checkbox"[^>]*>/.exec(html)?.[0];
    expect(checkbox).toBeDefined();
    expect(checkbox).not.toMatch(/\bchecked\b/);
    expect(checkbox).toMatch(/\bdisabled=""/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Test me on all 24 letters<\/button>/);
    expect(html).not.toContain('Save result');
    expect(html).not.toContain('Score:');
  });

  it('renders Teach my hand controls with the 24 frozen letters', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toContain('Teach my hand');
    expect(html).toContain('Letter to teach');
    expect(html).toContain('Record this letter');
    expect(html).toContain('Forget my samples');
    expect(html).toContain('No personal samples.');
    expect(html).not.toContain('Cancel recording');
    expect(html).toContain(
      'Samples stay in this browser and are never uploaded.',
    );
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Record this letter<\/button>/);

    const options = Array.from(html.matchAll(/<option value="([^"]*)"/g), (match) => match[1]);
    expect(options).toEqual([...LETTER_CLASSES]);
    expect(options).toHaveLength(24);
    expect(options).not.toContain('J');
    expect(options).not.toContain('Z');
  });
});
