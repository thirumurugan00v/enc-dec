export function Footer() {
  return (
    <footer className="mt-20 border-t border-slate-200/80 bg-white/60 dark:border-slate-800 dark:bg-slate-950/60">
      <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-3 px-4 py-6 text-xs text-slate-500 sm:flex-row sm:px-6 dark:text-slate-400">
        <p>
          <span className="font-semibold text-slate-700 dark:text-slate-200">TranslitAI</span>{" "}
          — Custom PyTorch Encoder–Decoder Transformer trained on AI4Bharat Aksharantar.
        </p>
        <p>No rule-based dictionaries • No external transliteration APIs</p>
      </div>
    </footer>
  );
}
