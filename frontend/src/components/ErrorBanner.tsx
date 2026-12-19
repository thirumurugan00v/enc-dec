import { AlertCircle, AlertTriangle, WifiOff } from "lucide-react";

interface ErrorBannerProps {
  title: string;
  message: string;
  variant?: "error" | "warning" | "offline";
}

export function ErrorBanner({
  title,
  message,
  variant = "error",
}: ErrorBannerProps) {
  const styles =
    variant === "warning"
      ? "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/40 dark:text-amber-200"
      : variant === "offline"
        ? "border-slate-300 bg-slate-100 text-slate-800 dark:border-slate-700 dark:bg-slate-800/70 dark:text-slate-200"
        : "border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-800/60 dark:bg-rose-950/40 dark:text-rose-200";

  const Icon =
    variant === "warning"
      ? AlertTriangle
      : variant === "offline"
        ? WifiOff
        : AlertCircle;

  return (
    <div
      role="alert"
      className={`flex items-start gap-3 rounded-xl border p-4 text-sm ${styles}`}
    >
      <Icon className="mt-0.5 h-5 w-5 shrink-0" />
      <div className="space-y-1">
        <p className="font-semibold">{title}</p>
        <p className="leading-relaxed opacity-90">{message}</p>
      </div>
    </div>
  );
}
