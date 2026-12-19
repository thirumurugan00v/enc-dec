import { useState } from "react";

interface AttentionHeatmapProps {
  title: string;
  matrix: number[][];
  rowLabels: string[];
  colLabels: string[];
  rowTitle: string;
  colTitle: string;
  diverging?: boolean;
}

function cellColor(value: number, diverging: boolean): string {
  if (diverging) {
    // Positional encoding values in [-1, 1]
    const clamped = Math.max(-1, Math.min(1, value));
    if (clamped >= 0) {
      const alpha = Math.min(0.9, clamped);
      return `rgba(124, 58, 237, ${alpha.toFixed(3)})`;
    }
    const alpha = Math.min(0.9, -clamped);
    return `rgba(37, 99, 235, ${alpha.toFixed(3)})`;
  }
  // Attention weights in [0, 1]
  const alpha = Math.max(0.03, Math.min(0.95, value));
  return `rgba(109, 40, 217, ${alpha.toFixed(3)})`;
}

export function AttentionHeatmap({
  title,
  matrix,
  rowLabels,
  colLabels,
  rowTitle,
  colTitle,
  diverging = false,
}: AttentionHeatmapProps) {
  const [hovered, setHovered] = useState<{
    r: number;
    c: number;
    val: number;
  } | null>(null);

  if (!matrix.length || !matrix[0]?.length) {
    return null;
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white">
          {title}
        </h3>
        <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
          {hovered
            ? `${rowTitle} "${rowLabels[hovered.r]}" → ${colTitle} "${colLabels[hovered.c]}": ${hovered.val.toFixed(4)}`
            : "Hover any cell to inspect exact weight"}
        </span>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-950/70">
        <table className="border-collapse">
          <thead>
            <tr>
              <th className="p-1.5 text-left font-mono text-[10px] font-medium text-slate-400">
                {rowTitle}\{colTitle}
              </th>
              {colLabels.map((lbl, cIdx) => (
                <th
                  key={`c-${cIdx}`}
                  className="min-w-[34px] p-1 text-center font-mono text-[11px] font-medium text-slate-600 dark:text-slate-300"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={`r-${rIdx}`}>
                <th className="whitespace-nowrap pr-2 text-right font-mono text-[11px] font-medium text-slate-600 dark:text-slate-300">
                  {rowLabels[rIdx]}
                </th>
                {row.map((val, cIdx) => {
                  const isDarkText = diverging ? Math.abs(val) < 0.45 : val < 0.45;
                  return (
                    <td
                      key={`cell-${rIdx}-${cIdx}`}
                      onMouseEnter={() => setHovered({ r: rIdx, c: cIdx, val })}
                      onMouseLeave={() => setHovered(null)}
                      style={{ backgroundColor: cellColor(val, diverging) }}
                      className={`h-8 min-w-[34px] cursor-crosshair border border-white/60 text-center font-mono text-[10px] transition dark:border-slate-900/60 ${
                        isDarkText
                          ? "text-slate-700 dark:text-slate-200"
                          : "text-white font-semibold"
                      }`}
                    >
                      {diverging ? val.toFixed(1) : val.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
