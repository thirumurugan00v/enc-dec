import { Eye, Layers, Loader2, Sparkles } from "lucide-react";
import { useState } from "react";
import { AttentionHeatmap } from "../components/AttentionHeatmap";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { ApiError, translitApi } from "../services/api";
import type { AttentionResponse, HealthResponse } from "../types/api";

interface TransformerLabPageProps {
  health: HealthResponse | null;
  healthError: string | null;
}

type AttentionKind =
  | "cross"
  | "encoder_self"
  | "decoder_self"
  | "causal_mask"
  | "positional_encoding";

export function TransformerLabPage({
  health,
  healthError,
}: TransformerLabPageProps) {
  const [inputText, setInputText] = useState("vanakkam");
  const [targetLang, setTargetLang] = useState("ta");
  const [data, setData] = useState<AttentionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<{
    title: string;
    message: string;
    variant: "error" | "warning" | "offline";
  } | null>(null);

  const [kind, setKind] = useState<AttentionKind>("cross");
  const [layerIdx, setLayerIdx] = useState(0);
  const [headIdx, setHeadIdx] = useState(0);

  const isReady = Boolean(health?.model_loaded);

  const handleInspect = async () => {
    const cleaned = inputText.trim();
    if (!cleaned) {
      setError({
        title: "Empty Input",
        message: "Enter a Romanized Tamil word or short phrase to inspect.",
        variant: "warning",
      });
      return;
    }

    setLoading(true);
    setError(null);
    setData(null);

    try {
      const res = await translitApi.getAttention(cleaned, targetLang);
      setData(res);
      setLayerIdx(0);
      setHeadIdx(0);
    } catch (err) {
      if (err instanceof ApiError) {
        setError({
          title:
            err.kind === "model_unavailable"
              ? "Model Not Trained / Integrated"
              : err.kind === "network"
                ? "Backend Connection Error"
                : "Attention Extraction Error",
          message: err.message,
          variant:
            err.kind === "model_unavailable"
              ? "warning"
              : err.kind === "network"
                ? "offline"
                : "error",
        });
      } else {
        setError({
          title: "Unexpected Error",
          message: "Failed to fetch attention weights from the API.",
          variant: "error",
        });
      }
    } finally {
      setLoading(false);
    }
  };

  const maxLayers = data
    ? kind === "encoder_self"
      ? data.num_encoder_layers
      : data.num_decoder_layers
    : 1;

  const safeLayer = Math.min(layerIdx, Math.max(0, maxLayers - 1));
  const safeHead = data ? Math.min(headIdx, Math.max(0, data.num_heads - 1)) : 0;

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-10 sm:px-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2.5 text-3xl font-bold text-slate-900 dark:text-white">
            <Eye className="h-7 w-7 text-violet-600 dark:text-violet-400" />
            Transformer Lab
          </h1>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
            Inspect real encoder self-attention, decoder masked self-attention,
            encoder–decoder cross-attention, causal masking, and sinusoidal positional encoding.
          </p>
        </div>
        <StatusBadge
          status={
            healthError
              ? "offline"
              : isReady
                ? "operational"
                : "awaiting_model"
          }
        />
      </div>

      {/* Scaled Dot-Product Equation Card */}
      <div className="surface-card grid grid-cols-1 gap-4 p-5 md:grid-cols-2">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
            <Layers className="h-4 w-4 text-violet-600 dark:text-violet-400" />
            Encoder–Decoder Attention Mechanism
          </h2>
          <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            The Encoder processes Romanized characters into contextual memory vectors.
            The Decoder uses masked self-attention (causal mask) and cross-attention over
            encoder memory to emit Tamil Unicode characters sequentially.
          </p>
        </div>
        <div className="flex flex-col items-center justify-center rounded-xl border border-violet-200/70 bg-violet-50/50 p-4 dark:border-violet-900/50 dark:bg-violet-950/30">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-violet-600 dark:text-violet-300">
            Scaled Dot-Product Attention
          </span>
          <p className="mt-1.5 font-mono text-sm font-semibold text-slate-900 dark:text-white">
            Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
          </p>
        </div>
      </div>

      {!healthError && !isReady && (
        <ErrorBanner
          variant="warning"
          title="Model Not Trained / Integrated"
          message="Real attention heatmaps require trained Transformer weights inside models/. Train the model in Google Colab and export tamil_transformer.pt, vocab.json, model_config.json, evaluation.json, and manifest.json. No fabricated heatmaps are displayed."
        />
      )}

      {/* Inspector Input */}
      <div className="surface-card flex flex-col gap-3 p-5 sm:flex-row sm:items-center">
        <select
          value={targetLang}
          onChange={(e) => setTargetLang(e.target.value)}
          className="rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-900 focus:border-violet-500 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-white"
        >
          <option value="ta">Tamil (ta)</option>
          <option value="hi">Hindi (hi)</option>
          <option value="te">Telugu (te)</option>
          <option value="ml">Malayalam (ml)</option>
          <option value="kn">Kannada (kn)</option>
          <option value="bn">Bengali (bn)</option>
          <option value="gu">Gujarati (gu)</option>
          <option value="mr">Marathi (mr)</option>
          <option value="pa">Punjabi (pa)</option>
        </select>
        <input
          type="text"
          value={inputText}
          maxLength={120}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void handleInspect();
          }}
          placeholder="Enter a word to inspect, e.g., vanakkam"
          className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 font-mono text-sm text-slate-900 focus:border-violet-500 focus:outline-none focus:ring-2 focus:ring-violet-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
        />
        <button
          type="button"
          onClick={() => void handleInspect()}
          disabled={loading || !inputText.trim()}
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:brightness-110 disabled:opacity-50"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Sparkles className="h-4 w-4" />
          )}
          Extract Real Attention
        </button>
      </div>

      {error && (
        <ErrorBanner
          title={error.title}
          message={error.message}
          variant={error.variant}
        />
      )}

      {data && (
        <div className="surface-card space-y-6 p-6">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4 dark:border-slate-800">
            <div className="flex flex-wrap items-center gap-4">
              <div>
                <span className="text-[11px] uppercase tracking-wider text-slate-400">
                  Input
                </span>
                <p className="font-mono text-sm font-semibold text-slate-900 dark:text-white">
                  {data.original_text}
                </p>
              </div>
              <span className="text-slate-400">→</span>
              <div>
                <span className="text-[11px] uppercase tracking-wider text-slate-400">
                  Model Prediction
                </span>
                <p className="font-tamil text-lg font-semibold text-violet-700 dark:text-violet-300">
                  {data.transliterated_text}
                </p>
              </div>
            </div>
            <span className="font-mono text-xs text-slate-500">
              {data.inference_time_ms.toFixed(2)} ms • d_model={data.d_model} • {data.num_heads} heads
            </span>
          </div>

          {/* Selectors */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
                Visualization View
              </label>
              <select
                value={kind}
                onChange={(e) => setKind(e.target.value as AttentionKind)}
                className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950"
              >
                <option value="cross">Encoder–Decoder Cross-Attention</option>
                <option value="encoder_self">Encoder Self-Attention</option>
                <option value="decoder_self">Decoder Masked Self-Attention</option>
                <option value="causal_mask">Decoder Causal Mask</option>
                <option value="positional_encoding">Sinusoidal Positional Encoding</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
                Layer ({safeLayer + 1} / {maxLayers})
              </label>
              <select
                value={safeLayer}
                disabled={kind === "causal_mask" || kind === "positional_encoding"}
                onChange={(e) => setLayerIdx(Number(e.target.value))}
                className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-40 dark:border-slate-700 dark:bg-slate-950"
              >
                {Array.from({ length: maxLayers }).map((_, i) => (
                  <option key={i} value={i}>
                    Layer {i + 1}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-500">
                Attention Head ({safeHead + 1} / {data.num_heads})
              </label>
              <select
                value={safeHead}
                disabled={kind === "causal_mask" || kind === "positional_encoding"}
                onChange={(e) => setHeadIdx(Number(e.target.value))}
                className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm disabled:opacity-40 dark:border-slate-700 dark:bg-slate-950"
              >
                {Array.from({ length: data.num_heads }).map((_, i) => (
                  <option key={i} value={i}>
                    Head {i + 1}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {kind === "cross" && (
            <AttentionHeatmap
              title={`Cross-Attention — Decoder Layer ${safeLayer + 1}, Head ${safeHead + 1}`}
              matrix={data.cross_attention[safeLayer][safeHead]}
              rowLabels={data.target_tokens}
              colLabels={data.source_tokens}
              rowTitle="Target"
              colTitle="Source"
            />
          )}

          {kind === "encoder_self" && (
            <AttentionHeatmap
              title={`Encoder Self-Attention — Layer ${safeLayer + 1}, Head ${safeHead + 1}`}
              matrix={data.encoder_self_attention[safeLayer][safeHead]}
              rowLabels={data.source_tokens}
              colLabels={data.source_tokens}
              rowTitle="Query"
              colTitle="Key"
            />
          )}

          {kind === "decoder_self" && (
            <AttentionHeatmap
              title={`Decoder Masked Self-Attention — Layer ${safeLayer + 1}, Head ${safeHead + 1}`}
              matrix={data.decoder_self_attention[safeLayer][safeHead]}
              rowLabels={data.target_tokens}
              colLabels={data.target_tokens}
              rowTitle="Query"
              colTitle="Key"
            />
          )}

          {kind === "causal_mask" && (
            <AttentionHeatmap
              title="Decoder Causal Mask (1 = allowed to attend, 0 = future masked)"
              matrix={data.causal_mask}
              rowLabels={data.target_tokens}
              colLabels={data.target_tokens}
              rowTitle="Pos"
              colTitle="Key"
            />
          )}

          {kind === "positional_encoding" && (
            <AttentionHeatmap
              title="Sinusoidal Positional Encoding (first 16 dimensions)"
              matrix={data.positional_encoding}
              rowLabels={data.source_tokens.map((tok, idx) => `${idx}:${tok}`)}
              colLabels={Array.from(
                { length: data.positional_encoding[0]?.length ?? 0 },
                (_, i) => `d${i}`
              )}
              rowTitle="Pos"
              colTitle="Dim"
              diverging
            />
          )}
        </div>
      )}
    </div>
  );
}
