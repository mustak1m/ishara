import SignToText from './features/sign-to-text/SignToText';

export default function App() {
  return (
    <main className="shell">
      <header className="shell__header">
        <h1>Ishara</h1>
        <p className="shell__lead">ASL letters and words</p>
      </header>

      <SignToText />

      <footer className="shell__footer">
        <p>Technical demo in ASL, not Bangla Sign Language.</p>
      </footer>
    </main>
  );
}
