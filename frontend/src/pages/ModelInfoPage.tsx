import { Cpu, Database, Layers, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { ApiError, translitApi } from "../services/api";
import type { ModelInfoResponse } from "../types/api";

export function ModelInfoPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    translitApi
      .getModelInfo()
      .then((res) => {
        if (active) setInfo(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Could not retrieve model info."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const specRows = info?.available
    ? [
        { label: "Total Parameters", value: info.total_parameters?.toLocaleString() ?? "—" },
        { label: "Trainable Parameters", value: info.trainable_parameters?.toLocaleString() ?? "—" },
        { label: "Embedding Dimension (d_model)", value: info.d_model ?? "—" },
        { label: "Attention Heads (n_heads)", value: info.n_heads ?? "—" },
        { label: "Encoder Layers", value: info.num_encoder_layers ?? "—" },
        { label: "Decoder Layers", value: info.num_decoder_layers ?? "—" },
        { label: "Feed-Forward Dim (d_ff)", value: info.d_ff ?? "—" },
        { label: "Dropout", value: info.dropout ?? "—" },
        { label: "Max Sequence Length", value: info.max_seq_len ?? "—" },
        { label: "Source Vocab Size", value: info.src_vocab_size ?? "—" },
        { label: "Target Vocab Size", value: info.tgt_vocab_size ?? "—" },
        { label: "Inference Device", value: info.device ?? "—" },
      ]
    : [];

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-10 sm:px-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="flex items-center gap-2.5 text-3xl font-bold text-slate-900 dark:text-white">
            <Cpu className="h-7 w-7 text-violet-600 dark:text-violet-400" />
            Model Information
          </h1>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
            Live architecture metadata read directly from the loaded PyTorch checkpoint and config.
          </p>
        </div>
        {info && (
          <StatusBadge status={info.available ? "operational" : "awaiting_model"} />
        )}
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-violet-600" />
          Loading model specification...
        </div>
      )}

      {error && (
        <ErrorBanner
          variant="offline"
          title="Backend Connection Error"
          message={error}
        />
      )}

      {info && !info.available && (
        <ErrorBanner
          variant="warning"
          title="Trained Model Artifacts Missing"
          message={info.message}
        />
      )}

      {/* Architecture overview (always truthful structural design) */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
        <div className="surface-card p-6">
          <Layers className="mb-3 h-5 w-5 text-violet-600 dark:text-violet-400" />
          <h2 className="font-bold text-slate-900 dark:text-white">
            Encoder–Decoder Transformer
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Custom PyTorch Pre-LN implementation with sinusoidal positional
            encoding, multi-head self-attention, cross-attention, GELU FFN,
            residual connections, padding masks, and causal masks.
          </p>
        </div>
        <div className="surface-card p-6">
          <Cpu className="mb-3 h-5 w-5 text-blue-600 dark:text-blue-400" />
          <h2 className="font-bold text-slate-900 dark:text-white">
            Character-Level Tokenization
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Separate source and target character vocabularies with Unicode NFC
            normalization and reserved PAD (0), SOS (1), EOS (2), and UNK (3)
            special tokens stored in vocab.json.
          </p>
        </div>
        <div className="surface-card p-6">
          <Database className="mb-3 h-5 w-5 text-indigo-600 dark:text-indigo-400" />
          <h2 className="font-bold text-slate-900 dark:text-white">
            AI4Bharat Aksharantar Dataset
          </h2>
          <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
            Official open-source transliteration corpus downloaded
            programmatically from Hugging Face with automatic column inspection
            and strict leakage prevention across splits.
          </p>
        </div>
      </div>

      {/* Live parameters table when loaded */}
      {info?.available && (
        <div className="surface-card overflow-hidden">
          <div className="border-b border-slate-200 px-6 py-4 dark:border-slate-800">
            <h2 className="font-bold text-slate-900 dark:text-white">
              Active Model Configuration ({info.language.toUpperCase()})
            </h2>
          </div>
          <div className="grid grid-cols-1 divide-y divide-slate-100 sm:grid-cols-2 sm:divide-y-0 dark:divide-slate-800">
            {specRows.map((row) => (
              <div
                key={row.label}
                className="flex items-center justify-between border-b border-slate-100 px-6 py-3.5 text-sm dark:border-slate-800/80"
              >
                <span className="text-slate-500 dark:text-slate-400">
                  {row.label}
                </span>
                <span className="font-mono font-semibold text-slate-900 dark:text-white">
                  {String(row.value)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
