interface StatusBadgeProps {
  status: "operational" | "awaiting_model" | "coming_soon" | "offline";
  label?: string;
}

export function StatusBadge({ status, label }: StatusBadgeProps) {
  const map = {
    operational: {
      dot: "bg-emerald-500",
      pill: "bg-emerald-50 text-emerald-700 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-300 dark:border-emerald-800/60",
      text: label ?? "Operational",
    },
    awaiting_model: {
      dot: "bg-amber-500",
      pill: "bg-amber-50 text-amber-700 border-amber-200 dark:bg-amber-950/50 dark:text-amber-300 dark:border-amber-800/60",
      text: label ?? "Awaiting Trained Model",
    },
    coming_soon: {
      dot: "bg-slate-400",
      pill: "bg-slate-100 text-slate-600 border-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700",
      text: label ?? "Coming Soon",
    },
    offline: {
      dot: "bg-rose-500",
      pill: "bg-rose-50 text-rose-700 border-rose-200 dark:bg-rose-950/50 dark:text-rose-300 dark:border-rose-800/60",
      text: label ?? "Backend Offline",
    },
  };

  const cfg = map[status];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.pill}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${cfg.dot}`} />
      {cfg.text}
    </span>
  );
}
