import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import App from '../src/App';

describe('App sign-to-text screen', () => {
  it('renders the preview, decoder output, mode switch and text controls', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toContain('<h1>Ishara</h1>');
    expect(html).toContain('ASL letters and words');
    expect(html).toContain('Sign to text');
    expect(html).toContain('Loading model and tracking');
    expect(html).toContain('Start camera');
    expect(html).toContain('Stop camera');
    expect(html).toContain('Camera preview');
    expect(html).toContain('Mirrored camera preview');
    expect(html).toContain('Recognition mode');
    expect(html).toContain('Letters');
    expect(html).toContain('Words');
    expect(html).toMatch(/<button[^>]*aria-pressed="true"[^>]*>Letters<\/button>/);
    expect(html).toContain('Current letter');
    expect(html).toContain('no hand');
    expect(html).toContain('Letter hold progress');
    expect(html).toContain('Recognised text');
    expect(html).toContain('⌫ Delete');
    expect(html).toContain('Space');
    expect(html).toContain('Clear');
    expect(html).toContain('Speak aloud: off');
    expect(html).toContain('aria-pressed="false"');
    expect(html).toContain('not Bangla Sign Language');
  });

  it('starts with camera controls guarded and no errors until loading settles', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Start camera<\/button>/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Stop camera<\/button>/);
    expect(html).not.toContain('Retry loading');
    expect(html).not.toContain('role="alert"');
    expect(html).toContain('aria-valuenow="0"');
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Speak aloud: off<\/button>/);
  });

  it('does not render test mode, teach mode or long prototype help text', () => {
    const html = renderToStaticMarkup(<App />);

    expect(html).not.toContain('test mode');
    expect(html).not.toContain('Check accuracy');
    expect(html).not.toContain('Teach my hand');
    expect(html).not.toContain('Teach mode');
    expect(html).not.toContain('taught samples');
    expect(html).not.toContain('Check accuracy');
    expect(html).not.toContain('Forget my samples');
    expect(html).not.toContain('held for');
    expect(html).not.toContain('The frozen 24-letter model');
    expect(html).not.toContain('does not claim');
  });
});
