import type { StudentSummary, Utterance } from '../types';

export function ClassBarChart({ summary }: { summary: StudentSummary[] }) {
  if (summary.length === 0) return null;

  const sorted = [...summary].sort((a, b) => b.final_score - a.final_score);
  const maxVal = 10;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900">Class Participation Scores (0 to 10)</h2>
          <p className="text-sm text-slate-600">
            Suggested score = 2 &times; average quality across scored lines. Final score reflects any teacher overrides.
          </p>
        </div>
        <div className="flex items-center gap-5 text-xs font-medium text-slate-700">
          <span className="flex items-center gap-2">
            <span className="inline-block h-3 w-3 rounded-sm bg-slate-300" />
            Suggested
          </span>
          <span className="flex items-center gap-2">
            <span className="inline-block h-3 w-3 rounded-sm bg-blue-700" />
            Final (Teacher)
          </span>
        </div>
      </div>

      <div className="mt-5 space-y-4">
        {sorted.map((stu) => {
          const sugPct = Math.min(100, (stu.suggested_score / maxVal) * 100);
          const finPct = Math.min(100, (stu.final_score / maxVal) * 100);
          return (
            <div key={stu.speaker} className="grid grid-cols-12 items-center gap-3">
              <div className="col-span-2 sm:col-span-1 font-semibold text-slate-900 font-mono-tabular">
                {stu.speaker}
              </div>
              <div className="col-span-7 sm:col-span-9 space-y-1.5">
                <div className="h-3 w-full overflow-hidden rounded bg-slate-100">
                  <div
                    className="h-full rounded bg-slate-400 transition-all"
                    style={{ width: `${sugPct}%` }}
                  />
                </div>
                <div className="h-3.5 w-full overflow-hidden rounded bg-slate-100">
                  <div
                    className="h-full rounded bg-blue-700 transition-all"
                    style={{ width: `${finPct}%` }}
                  />
                </div>
              </div>
              <div className="col-span-3 sm:col-span-2 text-right font-mono-tabular">
                <div className="text-base font-bold text-slate-900">
                  {stu.final_score.toFixed(1)} <span className="text-xs font-normal text-slate-500">/ 10</span>
                </div>
                {stu.overridden && (
                  <div className="text-xs text-slate-500">Sug: {stu.suggested_score.toFixed(1)}</div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function StudentMiniChart({ utterances }: { utterances: Utterance[] }) {
  const scored = utterances.filter((u) => u.category_final !== 8 && u.Q_final !== null);
  if (scored.length === 0) {
    return <p className="text-xs text-slate-500">No scored utterances yet.</p>;
  }

  const width = 260;
  const height = 56;
  const barGap = 4;
  const barW = Math.max(10, Math.min(28, (width - barGap * (scored.length - 1)) / scored.length));

  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-xs text-slate-500">
        <span>Contribution scores (0–5)</span>
        <span className="font-mono-tabular">{scored.length} scored</span>
      </div>
      <svg
        viewBox={`0 0 ${Math.max(width, scored.length * (barW + barGap))} ${height}`}
        className="h-14 w-full overflow-visible"
        role="img"
        aria-label="Utterance quality scores chart"
      >
        <line x1="0" y1={height - 1} x2="100%" y2={height - 1} stroke="#e2e8f0" strokeWidth="1" />
        {scored.map((u, idx) => {
          const q = u.Q_final ?? 0;
          const barH = Math.max(3, (q / 5) * (height - 16));
          const x = idx * (barW + barGap);
          const y = height - 1 - barH;
          const fill = q >= 3.5 ? '#059669' : q >= 1.5 ? '#1d4ed8' : q > 0 ? '#d97706' : '#cbd5e1';
          return (
            <g key={u.id}>
              <rect x={x} y={y} width={barW} height={barH} rx="2" fill={fill} />
              <text
                x={x + barW / 2}
                y={Math.max(10, y - 3)}
                textAnchor="middle"
                fontSize="9"
                fill="#475569"
                className="font-mono-tabular"
              >
                {q.toFixed(1)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
