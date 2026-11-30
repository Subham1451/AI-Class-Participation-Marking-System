import { useEffect, useRef, useState } from 'react';
import { Download, Play, Printer, CheckCircle2, Pause } from 'lucide-react';
import { overrideStudentScore } from '../api';
import { ClassBarChart, StudentMiniChart } from '../components/ClassBarChart';
import { formatTime, getCategoryStyle, getSpeakerClasses } from '../components/SpeakerStyle';
import type { ClassSession, StudentSummary, Utterance } from '../types';

interface SummaryPageProps {
  session: ClassSession;
  onSessionUpdate: (s: ClassSession) => void;
}

export function SummaryPage({ session, onSessionUpdate }: SummaryPageProps) {
  const [overrideInputs, setOverrideInputs] = useState<Record<string, { score: string; reason: string; error?: string; saved?: boolean }>>({});
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playingUttId, setPlayingUttId] = useState<string | null>(null);
  const [activeAudioSrc, setActiveAudioSrc] = useState('');

  useEffect(() => {
    const init: Record<string, { score: string; reason: string }> = {};
    for (const s of session.summary) {
      init[s.speaker] = {
        score: s.final_score.toFixed(1),
        reason: s.override_reason || '',
      };
    }
    setOverrideInputs(init);
  }, [session.id, session.summary]);

  const handlePlayEvidence = (u: Utterance) => {
    const src = `/api/sessions/${encodeURIComponent(session.id)}/audio/${encodeURIComponent(u.audio_file_id)}`;
    const el = audioRef.current;
    if (!el) return;

    if (playingUttId === u.id && !el.paused) {
      el.pause();
      setPlayingUttId(null);
      return;
    }

    if (activeAudioSrc !== src) {
      setActiveAudioSrc(src);
      setPlayingUttId(u.id);
      setTimeout(() => {
        if (audioRef.current) {
          audioRef.current.currentTime = u.start;
          audioRef.current.play().catch(() => {});
        }
      }, 120);
    } else {
      el.currentTime = u.start;
      setPlayingUttId(u.id);
      el.play().catch(() => {});
    }
  };

  const handleSaveOverride = async (stu: StudentSummary) => {
    const entry = overrideInputs[stu.speaker] ?? { score: String(stu.final_score), reason: '' };
    const num = Number(entry.score);
    if (Number.isNaN(num) || num < 0 || num > 10) {
      setOverrideInputs((prev) => ({
        ...prev,
        [stu.speaker]: { ...entry, error: 'Enter a score between 0 and 10.' },
      }));
      return;
    }
    if (!entry.reason.trim()) {
      setOverrideInputs((prev) => ({
        ...prev,
        [stu.speaker]: { ...entry, error: 'Please write a short reason for changing the score.' },
      }));
      return;
    }
    try {
      const updated = await overrideStudentScore(session.id, {
        speaker_id: stu.speaker,
        final_score: num,
        reason: entry.reason.trim(),
      });
      onSessionUpdate(updated);
      setOverrideInputs((prev) => ({
        ...prev,
        [stu.speaker]: { ...entry, error: '', saved: true },
      }));
    } catch (err) {
      setOverrideInputs((prev) => ({
        ...prev,
        [stu.speaker]: { ...entry, error: err instanceof Error ? err.message : 'Could not save override.' },
      }));
    }
  };

  const ranked = [...session.summary].sort((a, b) => b.final_score - a.final_score);

  return (
    <div className="space-y-6">
      <audio
        ref={audioRef}
        src={activeAudioSrc}
        onEnded={() => setPlayingUttId(null)}
        onPause={() => setPlayingUttId(null)}
        className="hidden"
      />

      {/* Header & Exports */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-6">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Class Summary &amp; Final Scores</h1>
          <p className="mt-1 text-sm text-slate-600">{session.title}</p>
        </div>

        <div className="no-print flex flex-wrap items-center gap-3">
          <a
            href={`/api/sessions/${encodeURIComponent(session.id)}/export.csv`}
            download
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 hover:bg-slate-50"
          >
            <Download className="h-4 w-4" />
            Export CSV
          </a>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            <Printer className="h-4 w-4" />
            Export PDF
          </button>
        </div>
      </div>

      {/* Class Bar Chart */}
      <ClassBarChart summary={session.summary} />

      {/* Student Cards */}
      {ranked.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-slate-600">
          No student utterances found in this session yet.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {ranked.map((stu) => {
            const spk = getSpeakerClasses(stu.speaker);
            const studentUtts = session.utterances.filter((u) => u.speaker_final === stu.speaker);
            const formState = overrideInputs[stu.speaker] ?? {
              score: stu.final_score.toFixed(1),
              reason: stu.override_reason || '',
            };

            return (
              <div
                key={stu.speaker}
                className="print-break-inside-avoid flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6 space-y-5"
              >
                {/* Top Card Header */}
                <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
                  <div>
                    <span className={`inline-flex items-center rounded-md border px-3 py-1 text-base font-bold ${spk.chip}`}>
                      {stu.speaker}
                    </span>
                    <div className="mt-2 flex flex-wrap items-center gap-2 text-sm text-slate-600">
                      <span>Average quality: <strong className="font-mono-tabular text-slate-900">{stu.avg_quality.toFixed(2)} / 5</strong></span>
                      <span>·</span>
                      <span>Best: <strong className="font-mono-tabular text-slate-900">{stu.best_quality.toFixed(2)} / 5</strong></span>
                    </div>
                  </div>

                  <div className="text-right font-mono-tabular">
                    <div className="text-xs font-medium text-slate-500">
                      {stu.overridden ? 'Teacher final score' : 'Suggested score'}
                    </div>
                    <div className="text-3xl font-extrabold text-blue-800">
                      {stu.final_score.toFixed(1)} <span className="text-base font-normal text-slate-500">/ 10</span>
                    </div>
                    {stu.overridden && (
                      <div className="text-xs text-slate-500">System suggested: {stu.suggested_score.toFixed(1)}</div>
                    )}
                  </div>
                </div>

                {/* Counts Strip */}
                <div className="grid grid-cols-5 gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-center">
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-slate-900">{stu.utterance_count}</div>
                    <div className="text-xs text-slate-600">Total</div>
                  </div>
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-slate-900">{stu.scored_count}</div>
                    <div className="text-xs text-slate-600">Scored</div>
                  </div>
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-slate-900">{stu.zero_count}</div>
                    <div className="text-xs text-slate-600">Zero</div>
                  </div>
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-slate-900">{stu.question_count}</div>
                    <div className="text-xs text-slate-600">Questions</div>
                  </div>
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-slate-900">{stu.review_count}</div>
                    <div className="text-xs text-slate-600">Review</div>
                  </div>
                </div>

                {/* Mini Chart */}
                <StudentMiniChart utterances={studentUtts} />

                {/* Best Contribution Callout */}
                {stu.best_utterance_text && (
                  <div className="rounded-lg border border-emerald-200 bg-emerald-50/70 p-3 text-sm">
                    <div className="text-xs font-semibold text-emerald-900">
                      Best single contribution ({stu.best_quality.toFixed(2)} / 5)
                    </div>
                    <p className="mt-1 text-slate-900">&ldquo;{stu.best_utterance_text}&rdquo;</p>
                  </div>
                )}

                {/* Evidence List */}
                <div className="space-y-2">
                  <div className="text-sm font-semibold text-slate-900">Evidence ({studentUtts.length} lines)</div>
                  <div className="max-h-60 space-y-2 overflow-y-auto pr-1">
                    {studentUtts.map((u) => {
                      const isPlayingThis = playingUttId === u.id;
                      return (
                        <div key={u.id} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                onClick={() => handlePlayEvidence(u)}
                                className="no-print inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-xs font-semibold text-slate-900 hover:bg-slate-100"
                              >
                                {isPlayingThis ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                                {formatTime(u.start)}
                              </button>
                              <span className={`rounded border px-2 py-0.5 text-xs font-medium ${getCategoryStyle(u.category_final)}`}>
                                {u.category_name}
                              </span>
                            </div>
                            <span className="font-mono-tabular font-bold text-slate-900">
                              {u.category_final === 8 || u.Q_final === null ? 'Review' : `${u.Q_final.toFixed(2)} / 5`}
                            </span>
                          </div>
                          <p className="mt-1.5 text-slate-800">{u.text_final}</p>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Override Box */}
                <div className="no-print space-y-2.5 border-t border-slate-200 pt-4">
                  <div className="text-sm font-semibold text-slate-900">Final teacher decision (override score)</div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-12">
                    <div className="sm:col-span-3">
                      <label className="block text-xs text-slate-600">Final (0–10)</label>
                      <input
                        type="number"
                        step="0.1"
                        min="0"
                        max="10"
                        value={formState.score}
                        onChange={(e) =>
                          setOverrideInputs((prev) => ({
                            ...prev,
                            [stu.speaker]: { ...formState, score: e.target.value, saved: false },
                          }))
                        }
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono-tabular text-sm font-bold text-slate-900"
                      />
                    </div>
                    <div className="sm:col-span-6">
                      <label className="block text-xs text-slate-600">Reason (required if changing)</label>
                      <input
                        type="text"
                        value={formState.reason}
                        onChange={(e) =>
                          setOverrideInputs((prev) => ({
                            ...prev,
                            [stu.speaker]: { ...formState, reason: e.target.value, saved: false },
                          }))
                        }
                        placeholder="e.g., Helped peer clarify Gini impurity"
                        className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900"
                      />
                    </div>
                    <div className="sm:col-span-3 flex items-end">
                      <button
                        type="button"
                        onClick={() => handleSaveOverride(stu)}
                        className="w-full rounded-lg bg-blue-700 px-3 py-2 text-sm font-semibold text-white hover:bg-blue-800"
                      >
                        Save
                      </button>
                    </div>
                  </div>
                  {formState.error && <p className="text-xs font-medium text-rose-700">{formState.error}</p>}
                  {formState.saved && (
                    <p className="inline-flex items-center gap-1 text-xs font-medium text-emerald-800">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Saved final score for {stu.speaker}.
                    </p>
                  )}
                </div>

                {stu.override_reason && (
                  <div className="hidden print:block text-xs text-slate-700">
                    Override reason: {stu.override_reason}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
