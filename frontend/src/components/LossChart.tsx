interface LossChartProps {
  epochs: number[];
  trainLoss: number[];
  valLoss: number[];
}

export function LossChart({ epochs, trainLoss, valLoss }: LossChartProps) {
  const count = Math.min(epochs.length, trainLoss.length, valLoss.length);
  if (count === 0) {
    return null;
  }

  const width = 680;
  const height = 260;
  const padLeft = 52;
  const padRight = 24;
  const padTop = 20;
  const padBottom = 38;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const allValues = [...trainLoss.slice(0, count), ...valLoss.slice(0, count)];
  const minVal = Math.max(0, Math.min(...allValues) * 0.9);
  const maxVal = Math.max(...allValues) * 1.05 || 1;
  const spanY = maxVal - minVal || 1;

  const toX = (idx: number) =>
    count === 1 ? padLeft + plotW / 2 : padLeft + (idx / (count - 1)) * plotW;
  const toY = (val: number) => padTop + ((maxVal - val) / spanY) * plotH;

  const buildPath = (vals: number[]) =>
    vals
      .slice(0, count)
      .map((v, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(v).toFixed(1)}`)
      .join(" ");

  const yTicks = 4;

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[460px] text-slate-600 dark:text-slate-400"
        role="img"
        aria-label="Training and validation loss over epochs"
      >
        {Array.from({ length: yTicks + 1 }).map((_, idx) => {
          const val = maxVal - (idx / yTicks) * spanY;
          const y = toY(val);
          return (
            <g key={idx}>
              <line
                x1={padLeft}
                x2={width - padRight}
                y1={y}
                y2={y}
                stroke="currentColor"
                strokeOpacity={0.12}
                strokeDasharray="4 4"
              />
              <text
                x={padLeft - 8}
                y={y + 4}
                textAnchor="end"
                fontSize={11}
                fill="currentColor"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        <path
          d={buildPath(trainLoss)}
          fill="none"
          stroke="#7c3aed"
          strokeWidth={2.5}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d={buildPath(valLoss)}
          fill="none"
          stroke="#2563eb"
          strokeWidth={2.5}
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {epochs.slice(0, count).map((ep, idx) => {
          const step = Math.max(1, Math.ceil(count / 8));
          if (idx % step !== 0 && idx !== count - 1) return null;
          return (
            <text
              key={ep}
              x={toX(idx)}
              y={height - 12}
              textAnchor="middle"
              fontSize={11}
              fill="currentColor"
            >
              Ep {ep}
            </text>
          );
        })}
      </svg>

      <div className="mt-3 flex items-center justify-center gap-6 text-xs text-slate-600 dark:text-slate-400">
        <span className="inline-flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-violet-600" />
          Training Loss
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-blue-600" />
          Validation Loss
        </span>
      </div>
    </div>
  );
}
