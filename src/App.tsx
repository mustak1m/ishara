import SignToText from './features/sign-to-text/SignToText';

export default function App() {
  return (
    <main className="shell">
      <header className="shell__header">
        <p className="shell__eyebrow">Ishara · technical demo</p>
        <h1>ASL fingerspelling, in the browser</h1>
        <p className="shell__lead">
          The frozen 24-letter model runs on this device and turns hand landmarks
          into letters. Hold a letter steady to add it to the text. J, Z, word
          signs, speech-to-sign and the avatar are later stages.
        </p>
      </header>

      <SignToText />

      <footer className="shell__footer">
        <p>
          Technical demonstration in ASL, not a general translator and not Bangla
          Sign Language. One hand, 24 static letters (A–Y without J or Z). No
          accuracy has been measured on people outside the training data, and an
          ASL-fluent reviewer has not yet checked correctness.
        </p>
      </footer>
    </main>
  );
}
