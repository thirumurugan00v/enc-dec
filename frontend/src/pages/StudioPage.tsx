import {
  Check,
  Clock,
  Copy,
  Loader2,
  RotateCcw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useEffect, useState } from "react";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { ApiError, translitApi } from "../services/api";
import type {
  DecodingMethod,
  HealthResponse,
  LanguageInfo,
  TransliterateResponse,
} from "../types/api";

interface StudioPageProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => void;
}

const MAX_CHARS = 512;

export function StudioPage({
  health,
  healthError,
  onRefreshHealth,
}: StudioPageProps) {
  const [languages, setLanguages] = useState<LanguageInfo[]>([]);
  const [targetLang, setTargetLang] = useState<string>("ta");
  const [decodingMethod, setDecodingMethod] = useState<DecodingMethod>("beam");
  const [beamSize, setBeamSize] = useState<number>(4);
  const [inputText, setInputText] = useState<string>("");
  const [result, setResult] = useState<TransliterateResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<{
    title: string;
    message: string;
    variant: "error" | "warning" | "offline";
  } | null>(null);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    translitApi
      .getLanguages()
      .then((res) => {
        if (active) setLanguages(res.languages);
      })
      .catch(() => {
        // Handled by healthError banner
      });
    return () => {
      active = false;
    };
  }, [health]);

  const selectedLang = languages.find((l) => l.code === targetLang);
  const isModelReady = Boolean(health?.operational_languages.includes(targetLang));

  const handleTransliterate = async () => {
    const trimmed = inputText.trim();
    if (!trimmed) {
      setError({
        title: "Empty Input",
        message: "Please enter Romanized text to transliterate.",
        variant: "warning",
      });
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await translitApi.transliterate({
        text: inputText,
        target_language: targetLang,
        decoding_method: decodingMethod,
        beam_size: decodingMethod === "beam" ? beamSize : undefined,
      });
      setResult(response);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.kind === "network") {
          setError({
            title: "Backend Connection Error",
            message: err.message,
            variant: "offline",
          });
        } else if (err.kind === "model_unavailable") {
          setError({
            title: "Model Not Trained / Integrated",
            message: err.message,
            variant: "warning",
          });
        } else {
          setError({
            title: "Transliteration Request Error",
            message: err.message,
            variant: "error",
          });
        }
      } else {
        setError({
          title: "Unexpected Error",
          message: "Something went wrong while contacting the backend API.",
          variant: "error",
        });
      }
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.transliterated_text) return;
    try {
      await navigator.clipboard.writeText(result.transliterated_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in some browsers
    }
  };

  const handleClear = () => {
    setInputText("");
    setResult(null);
    setError(null);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-10 sm:px-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900 dark:text-white">
            Transliteration Studio
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Real neural inference executed by the custom PyTorch Encoder–Decoder Transformer.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge
            status={
              healthError
                ? "offline"
                : isModelReady
                  ? "operational"
                  : selectedLang?.status === "coming_soon"
                    ? "coming_soon"
                    : "awaiting_model"
            }
          />
          <button
            type="button"
            onClick={onRefreshHealth}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {healthError && (
        <ErrorBanner
          variant="offline"
          title="Backend Unavailable"
          message={healthError}
        />
      )}

      {!healthError && !health?.model_loaded && (
        <ErrorBanner
          variant="warning"
          title="Model Not Yet Trained or Integrated"
          message="The FastAPI backend is running, but no trained PyTorch checkpoint was found in models/. Train the Tamil Transformer in Google Colab using training/TranslitAI_Tamil_Training.ipynb and export tamil_transformer.pt, vocab.json, model_config.json, and evaluation.json into models/. No fake predictions will be shown."
        />
      )}

      {/* Controls Bar */}
      <div className="surface-card grid grid-cols-1 gap-4 p-4 sm:grid-cols-3">
        <div>
          <label
            htmlFor="target-lang"
            className="block text-xs font-semibold uppercase tracking-wide text-slate-500"
          >
            Target Language
          </label>
          <select
            id="target-lang"
            value={targetLang}
            onChange={(e) => {
              setTargetLang(e.target.value);
              setResult(null);
              setError(null);
            }}
            className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          >
            {languages.length > 0 ? (
              languages.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.name} ({lang.native_name}) —{" "}
                  {lang.operational
                    ? "Operational"
                    : lang.code === "ta"
                      ? "Awaiting Model"
                      : "Coming Soon"}
                </option>
              ))
            ) : (
              <option value="ta">Tamil (தமிழ்)</option>
            )}
          </select>
        </div>

        <div>
          <label
            htmlFor="decoding-method"
            className="block text-xs font-semibold uppercase tracking-wide text-slate-500"
          >
            Decoding Strategy
          </label>
          <select
            id="decoding-method"
            value={decodingMethod}
            onChange={(e) => setDecodingMethod(e.target.value as DecodingMethod)}
            className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
          >
            <option value="beam">Beam Search (Higher quality)</option>
            <option value="greedy">Greedy Decoding (Fastest)</option>
          </select>
        </div>

        <div>
          <label
            htmlFor="beam-size"
            className="block text-xs font-semibold uppercase tracking-wide text-slate-500"
          >
            Beam Width {decodingMethod === "greedy" ? "(Disabled)" : `(${beamSize})`}
          </label>
          <input
            id="beam-size"
            type="range"
            min={2}
            max={6}
            value={beamSize}
            disabled={decodingMethod === "greedy"}
            onChange={(e) => setBeamSize(Number(e.target.value))}
            className="mt-3 w-full accent-violet-600 disabled:opacity-40"
          />
        </div>
      </div>

      {/* Editor Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Input */}
        <div className="surface-card flex flex-col p-5">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Romanized Input
            </span>
            <span className="font-mono text-xs text-slate-400">
              {inputText.length} / {MAX_CHARS}
            </span>
          </div>
          <textarea
            value={inputText}
            maxLength={MAX_CHARS}
            onChange={(e) => setInputText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                void handleTransliterate();
              }
            }}
            placeholder="Type Romanized Tamil text, e.g., vanakkam epdi iruka..."
            rows={7}
            className="w-full flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50 p-4 font-mono text-base text-slate-900 placeholder:text-slate-400 focus:border-violet-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-violet-500/20 dark:border-slate-800 dark:bg-slate-950/60 dark:text-white dark:focus:bg-slate-950"
          />
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3.5 py-2 text-sm font-medium text-slate-600 transition hover:bg-slate-100 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Trash2 className="h-4 w-4" />
              Clear
            </button>
            <button
              type="button"
              onClick={() => void handleTransliterate()}
              disabled={loading || !inputText.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Sparkles className="h-4 w-4" />
              )}
              {loading ? "Running Model..." : "Transliterate"}
            </button>
          </div>
          <p className="mt-2 text-right text-[11px] text-slate-400">
            Shortcut: Ctrl + Enter
          </p>
        </div>

        {/* Output */}
        <div className="surface-card flex flex-col p-5">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Native Script Output (Model Prediction)
            </span>
            {result && (
              <span className="inline-flex items-center gap-1 font-mono text-xs text-emerald-600 dark:text-emerald-400">
                <Clock className="h-3.5 w-3.5" />
                {result.inference_time_ms.toFixed(2)} ms
              </span>
            )}
          </div>

          <div className="flex min-h-[196px] flex-1 flex-col justify-center rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/60">
            {loading ? (
              <div className="flex flex-col items-center gap-2 text-slate-500">
                <Loader2 className="h-6 w-6 animate-spin text-violet-600" />
                <span className="text-sm">Decoding characters with Transformer...</span>
              </div>
            ) : result ? (
              <p className="whitespace-pre-wrap break-words font-tamil text-2xl font-medium leading-relaxed text-slate-900 dark:text-white">
                {result.transliterated_text}
              </p>
            ) : (
              <p className="text-center text-sm text-slate-400">
                Model output will appear here after inference completes.
              </p>
            )}
          </div>

          <div className="mt-4 flex items-center justify-between gap-3">
            <div className="text-xs text-slate-500 dark:text-slate-400">
              {result
                ? `Method: ${result.decoding_method}${result.beam_size ? ` (k=${result.beam_size})` : ""}`
                : "Ready for API request"}
            </div>
            <button
              type="button"
              onClick={() => void handleCopy()}
              disabled={!result?.transliterated_text}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3.5 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {copied ? (
                <>
                  <Check className="h-4 w-4 text-emerald-500" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-4 w-4" />
                  Copy Output
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {error && (
        <ErrorBanner
          title={error.title}
          message={error.message}
          variant={error.variant}
        />
      )}
    </div>
  );
}
