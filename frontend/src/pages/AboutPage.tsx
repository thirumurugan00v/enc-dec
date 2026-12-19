import { BookOpen } from "lucide-react";

const STACK = [
  { group: "Deep Learning", items: "PyTorch, Custom Encoder–Decoder Transformer, Character Tokenizer, Beam Search" },
  { group: "Dataset", items: "AI4Bharat Aksharantar (official Hugging Face archive)" },
  { group: "Backend API", items: "Python, FastAPI, Pydantic, Uvicorn, PyTorch Inference" },
  { group: "Frontend UI", items: "React, Vite, TypeScript, Tailwind CSS, Lucide React, Framer Motion" },
  { group: "Training Env", items: "Google Colab GPU (T4+), Google Drive persistent checkpoints" },
];

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10 sm:px-6">
      <div>
        <h1 className="flex items-center gap-2.5 text-3xl font-bold text-slate-900 dark:text-white">
          <BookOpen className="h-7 w-7 text-violet-600 dark:text-violet-400" />
          About TranslitAI
        </h1>
        <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
          Engineering overview of the custom neural transliteration platform.
        </p>
      </div>

      <section className="surface-card space-y-4 p-6">
        <h2 className="text-lg font-bold text-slate-900 dark:text-white">
          Problem Statement & Objective
        </h2>
        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-400">
          Millions of speakers type Indian languages phonetically using Latin/Roman
          characters (e.g., <code className="font-mono">vanakkam</code>,{" "}
          <code className="font-mono">epdi iruka</code>). Converting phonetic
          Romanized input into native script while preserving pronunciation is{" "}
          <strong>transliteration</strong> — distinct from translation.
          TranslitAI learns this mapping directly from parallel data using a
          custom PyTorch sequence-to-sequence Transformer rather than brittle
          dictionaries or third-party APIs.
        </p>
      </section>

      <section className="surface-card space-y-4 p-6">
        <h2 className="text-lg font-bold text-slate-900 dark:text-white">
          Two-Environment Workflow
        </h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/60">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Environment A — Local / Antigravity
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              Full-stack web application, shared Transformer architecture,
              tokenizer, decoding, automated dataset scripts, FastAPI backend,
              unit tests, and deployment configs.
            </p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/60">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Environment B — Google Colab GPU
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              Downloads Aksharantar Tamil directly, preprocesses with leakage
              prevention, trains the custom Transformer on GPU with checkpoints,
              evaluates on the held-out test set, and exports model artifacts.
            </p>
          </div>
        </div>
      </section>

      <section className="surface-card overflow-hidden">
        <div className="border-b border-slate-200 px-6 py-4 dark:border-slate-800">
          <h2 className="text-lg font-bold text-slate-900 dark:text-white">
            Technology Stack
          </h2>
        </div>
        <div className="divide-y divide-slate-100 dark:divide-slate-800">
          {STACK.map((row) => (
            <div
              key={row.group}
              className="flex flex-col gap-1 px-6 py-3.5 text-sm sm:flex-row sm:items-center sm:justify-between"
            >
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                {row.group}
              </span>
              <span className="text-slate-600 sm:text-right dark:text-slate-400">
                {row.items}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section className="surface-card space-y-3 p-6">
        <h2 className="text-lg font-bold text-slate-900 dark:text-white">
          Future Improvements
        </h2>
        <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-600 dark:text-slate-400">
          <li>Train and integrate additional Indian languages (Hindi, Telugu, Malayalam, Kannada, Bengali, Gujarati, Marathi, Punjabi).</li>
          <li>Multilingual shared-encoder architecture with language-ID conditioning tokens.</li>
          <li>Top-K beam candidate suggestions inside the Transliteration Studio.</li>
          <li>Quantized ONNX/TorchScript export for lower-latency CPU serving.</li>
        </ul>
      </section>
    </div>
  );
}
