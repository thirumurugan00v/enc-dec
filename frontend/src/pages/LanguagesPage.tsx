import { Globe2, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { ApiError, translitApi } from "../services/api";
import type { LanguageInfo } from "../types/api";

export function LanguagesPage() {
  const [languages, setLanguages] = useState<LanguageInfo[]>([]);
  const [operationalCount, setOperationalCount] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    translitApi
      .getLanguages()
      .then((res) => {
        if (!active) return;
        setLanguages(res.languages);
        setOperationalCount(res.operational_count);
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err instanceof ApiError
            ? err.message
            : "Could not load supported languages."
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-10 sm:px-6">
      <div>
        <h1 className="flex items-center gap-2.5 text-3xl font-bold text-slate-900 dark:text-white">
          <Globe2 className="h-7 w-7 text-violet-600 dark:text-violet-400" />
          Supported Languages
        </h1>
        <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
          Currently operational languages:{" "}
          <span className="font-semibold text-slate-900 dark:text-white">
            {operationalCount}
          </span>
          . A language becomes operational only after its trained model checkpoint is loaded by the backend.
        </p>
      </div>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-violet-600" />
          Fetching live language availability from API...
        </div>
      )}

      {error && (
        <ErrorBanner
          variant="offline"
          title="Unable to Reach Backend"
          message={error}
        />
      )}

      {!loading && !error && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {languages.map((lang) => (
            <div key={lang.code} className="surface-card flex flex-col justify-between p-6">
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="font-tamil text-2xl font-bold text-slate-900 dark:text-white">
                      {lang.native_name}
                    </p>
                    <h2 className="text-base font-semibold text-slate-800 dark:text-slate-200">
                      {lang.name}{" "}
                      <span className="font-mono text-xs text-slate-400">
                        ({lang.code})
                      </span>
                    </h2>
                  </div>
                  <StatusBadge status={lang.status} />
                </div>
                <p className="mt-3 text-sm text-slate-600 dark:text-slate-400">
                  {lang.description}
                </p>
              </div>
              <p className="mt-4 border-t border-slate-100 pt-3 text-xs text-slate-500 dark:border-slate-800">
                Script: <span className="font-medium">{lang.script}</span>
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
