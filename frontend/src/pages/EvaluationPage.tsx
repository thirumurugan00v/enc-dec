import { BarChart3, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import { ErrorBanner } from "../components/ErrorBanner";
import { LossChart } from "../components/LossChart";
import { ApiError, translitApi } from "../services/api";
import type { EvaluationResponse } from "../types/api";

function formatPercent(val: unknown): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(2)}%`;
}

export function EvaluationPage() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    translitApi
      .getEvaluation()
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Could not load evaluation results."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const metrics = data?.metrics;
  const history = data?.training_history;

  const hasChartData =
    Array.isArray(history?.epochs) &&
    Array.isArray(history?.train_loss) &&
    Array.isArray(history?.val_loss) &&
    history.epochs.length > 0;

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-10 sm:px-6">
      <div>
        <h1 className="flex items-center gap-2.5 text-3xl font-bold text-slate-900 dark:text-white">
          <BarChart3 className="h-7 w-7 text-violet-600 dark:text-violet-400" />
          Evaluation Metrics
        </h1>
        <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
          Real held-out test set metrics loaded from <code className="font-mono">models/evaluation.json</code>.
          No invented or placeholder scores are displayed.
        </p>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-violet-600" />
          Checking for evaluation artifacts...
        </div>
      )}

      {error && (
        <ErrorBanner
          variant="offline"
          title="Backend Connection Error"
          message={error}
        />
      )}

      {data && !data.available && (
        <ErrorBanner
          variant="warning"
          title="Model Not Yet Evaluated"
          message={data.message}
        />
      )}

      {data?.available && metrics && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="surface-card p-6">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Character Error Rate (CER)
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-violet-600 dark:text-violet-400">
                {formatPercent(metrics.cer)}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Total Levenshtein edits / ref chars
              </p>
            </div>

            <div className="surface-card p-6">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Word-Level Accuracy
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-blue-600 dark:text-blue-400">
                {formatPercent(metrics.word_accuracy)}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Exact word matches (not 1 − CER)
              </p>
            </div>

            <div className="surface-card p-6">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Exact-Match Accuracy
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-emerald-600 dark:text-emerald-400">
                {formatPercent(metrics.exact_match_accuracy)}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Full sample exact string match
              </p>
            </div>

            <div className="surface-card p-6">
              <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Avg Inference Time
              </p>
              <p className="mt-2 font-mono text-3xl font-bold text-slate-900 dark:text-white">
                {typeof metrics.avg_inference_time_ms === "number"
                  ? `${metrics.avg_inference_time_ms.toFixed(2)} ms`
                  : "—"}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Measured on {typeof metrics.num_samples === "number" ? metrics.num_samples.toLocaleString() : "—"} test samples
              </p>
            </div>
          </div>

          {hasChartData && history && (
            <div className="surface-card p-6">
              <h2 className="mb-4 text-lg font-bold text-slate-900 dark:text-white">
                Training & Validation Loss Curve
              </h2>
              <LossChart
                epochs={history.epochs!}
                trainLoss={history.train_loss!}
                valLoss={history.val_loss!}
              />
            </div>
          )}

          {metrics.per_language &&
            typeof metrics.per_language === "object" && (
              <div className="surface-card overflow-hidden">
                <div className="border-b border-slate-200 px-6 py-4 dark:border-slate-800">
                  <h2 className="text-lg font-bold text-slate-900 dark:text-white">
                    Per-Language Held-Out Test Results
                  </h2>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500 dark:bg-slate-900/60 dark:text-slate-400">
                      <tr>
                        <th className="px-6 py-3">Language</th>
                        <th className="px-4 py-3 text-right">Samples</th>
                        <th className="px-4 py-3 text-right">CER</th>
                        <th className="px-4 py-3 text-right">Exact Match</th>
                        <th className="px-4 py-3 text-right">Word Acc</th>
                        <th className="px-4 py-3 text-right">Latency</th>
                        <th className="px-6 py-3">Sample Model Output</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                      {Object.entries(
                        metrics.per_language as Record<string, Record<string, unknown>>
                      ).map(([code, row]) => {
                        const samples = Array.isArray(row.sample_predictions)
                          ? (row.sample_predictions as Array<{
                              input?: string;
                              reference?: string;
                              prediction?: string;
                            }>)
                          : [];
                        const first = samples[0];
                        return (
                          <tr key={code}>
                            <td className="px-6 py-3 font-semibold text-slate-900 dark:text-white">
                              {String(row.name ?? code)}{" "}
                              <span className="font-mono text-xs text-slate-400">
                                ({code})
                              </span>
                            </td>
                            <td className="px-4 py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                              {typeof row.num_samples === "number"
                                ? row.num_samples.toLocaleString()
                                : "—"}
                            </td>
                            <td className="px-4 py-3 text-right font-mono font-semibold text-violet-600 dark:text-violet-400">
                              {formatPercent(row.cer)}
                            </td>
                            <td className="px-4 py-3 text-right font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                              {formatPercent(row.exact_match_accuracy)}
                            </td>
                            <td className="px-4 py-3 text-right font-mono text-blue-600 dark:text-blue-400">
                              {formatPercent(row.word_accuracy)}
                            </td>
                            <td className="px-4 py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                              {typeof row.avg_inference_time_ms === "number"
                                ? `${row.avg_inference_time_ms.toFixed(2)} ms`
                                : "—"}
                            </td>
                            <td className="px-6 py-3 text-xs text-slate-600 dark:text-slate-300">
                              {first ? (
                                <span>
                                  <code className="font-mono">{first.input}</code> →{" "}
                                  <span className="font-tamil font-semibold text-slate-900 dark:text-white">
                                    {first.prediction}
                                  </span>{" "}
                                  <span className="text-slate-400">
                                    (ref: {first.reference})
                                  </span>
                                </span>
                              ) : (
                                "—"
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
        </>
      )}

      {/* Metric definitions */}
      <div className="surface-card p-6">
        <h2 className="text-base font-bold text-slate-900 dark:text-white">
          How Metrics Are Calculated
        </h2>
        <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-slate-600 dark:text-slate-400">
          <li>
            <strong>Character Error Rate (CER):</strong> Sum of Levenshtein edit
            distances across all test predictions divided by total reference
            characters (Unicode NFC-normalized). Lower is better.
          </li>
          <li>
            <strong>Word-Level Accuracy:</strong> Fraction of whitespace-delimited
            reference words matched identically at their position. Explicitly
            distinct from <code className="font-mono">1 - CER</code>.
          </li>
          <li>
            <strong>Exact-Match Accuracy:</strong> Fraction of entire test pairs
            whose NFC-normalized prediction equals the ground-truth Tamil string.
          </li>
        </ul>
      </div>
    </div>
  );
}
