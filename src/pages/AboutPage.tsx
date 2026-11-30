import { useState } from 'react';
import { ShieldCheck, Trash2, CheckCircle2 } from 'lucide-react';
import { deleteClassSession } from '../api';
import { CATEGORY_NAMES, RUBRIC_DIMENSIONS, SCORING_WEIGHTS } from '../scoring';
import type { ClassSession } from '../types';

interface AboutPageProps {
  activeSession: ClassSession | null;
  onSessionDeleted: (deletedId: string) => void;
}

export function AboutPage({ activeSession, onSessionDeleted }: AboutPageProps) {
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deletedMsg, setDeletedMsg] = useState('');

  const handleDeleteSession = async () => {
    if (!activeSession) return;
    setDeleting(true);
    try {
      await deleteClassSession(activeSession.id);
      setDeletedMsg(`Deleted audio and transcripts for "${activeSession.title}".`);
      setConfirmDelete(false);
      onSessionDeleted(activeSession.id);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Policy & Privacy */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2 items-stretch">
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-3">
          <h1 className="text-2xl font-bold text-slate-900">About &amp; Ethics</h1>
          <p className="text-sm text-slate-700">
            This tool helps a teacher review classroom discussion evidence quickly and fairly. Every score suggested by the software is accompanied by the exact spoken quote, audio playback, topic relevance, and the rules that fired. You can edit transcripts, re-assign speakers, rate any line yourself using the six rubric dimensions, or override any student&apos;s final score with your own reason.
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-3">
          <div className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <ShieldCheck className="h-5 w-5 text-emerald-700" />
            Privacy &amp; Local Processing
          </div>
          <ul className="list-disc space-y-1.5 pl-5 text-sm text-slate-700">
            <li>All speech-to-text, voice matching, and scoring run locally on your CPU.</li>
            <li>No paid APIs or external cloud services are ever called. Audio and transcripts never leave this machine.</li>
            <li>Speaker IDs (<span className="font-mono-tabular">T, S01, S02, ...</span>) are used instead of real student names.</li>
            <li>Teacher utterances (<span className="font-mono-tabular">T</span>) are kept as context only and are never scored.</li>
          </ul>
        </div>
      </div>

      {/* Plain-word scoring rules (Section 6) */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-3">
        <h2 className="text-xl font-bold text-slate-900">The Scoring Rules (in plain words)</h2>
        <p className="text-base leading-relaxed text-slate-800">
          A contribution is judged on relevance, correctness, depth and extra value (challenging, extending or applying an idea). Quality is out of 5. Bare agreement and repetition score 0. Unrelated remarks score 0. Remarks on the general course theme but not the current topic are capped at 1.5. The student&apos;s score is the average of all scored lines, with empty lines counted as 0, shown next to their best single contribution.
        </p>
      </div>

      {/* Full 6-Dimension Framework & Weights (Section 6A) */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Six-Dimension Scoring Framework &amp; Formula (Read-Only)</h2>
          <p className="mt-1 text-sm text-slate-600">
            The system&apos;s training examples come from this six-dimension rubric. You can also apply it directly to any utterance via <strong>Rate it yourself</strong>.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-700">
                <th className="p-3 font-semibold">Dimension</th>
                <th className="p-3 font-semibold">What it asks</th>
                <th className="p-3 font-semibold">0 to 5 Anchors</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {RUBRIC_DIMENSIONS.map((d) => (
                <tr key={d.key} className="align-top">
                  <td className="p-3 font-semibold text-slate-900 whitespace-nowrap">
                    {d.key}: {d.name}
                  </td>
                  <td className="p-3 text-slate-700">{d.question}</td>
                  <td className="p-3 text-xs text-slate-700 space-y-0.5">
                    {[0, 1, 2, 3, 4, 5].map((score) => (
                      <div key={score}>
                        <strong className="font-mono-tabular text-slate-900">{score}:</strong> {d.anchors[score]}
                      </div>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Formula & Read-only weights */}
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-2 text-sm">
            <h3 className="font-bold text-slate-900">Exact Formula &amp; Weights (Read-Only)</h3>
            <div className="font-mono-tabular text-xs text-slate-900 space-y-1">
              <div>D_eff = min(D, C + 1)</div>
              <div>V (value-add) = max(CT, E, A) if C &ge; 3, else 0</div>
              <div>
                Q = 5 &times; [ {SCORING_WEIGHTS.R.toFixed(2)}&times;(R/5) + {SCORING_WEIGHTS.C.toFixed(2)}&times;(C/5) +{' '}
                {SCORING_WEIGHTS.D_eff.toFixed(2)}&times;(D_eff/5) + {SCORING_WEIGHTS.V.toFixed(2)}&times;(V/5) ]
              </div>
              <div>Suggested score (0–10) = 2 &times; average Q</div>
            </div>
            <p className="text-xs text-slate-600">
              R = 0 gives Q = 0. R = 1 caps Q at 1.5. Bare agreement or a repeat gives Q = 0. Category 8 lines are left out of the average and sent for teacher review.
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-2 text-sm">
            <h3 className="font-bold text-slate-900">Categories (1 to 8)</h3>
            <div className="grid grid-cols-1 gap-1 text-xs text-slate-800 sm:grid-cols-2">
              {Object.entries(CATEGORY_NAMES).map(([id, label]) => (
                <div key={id}>
                  <strong className="font-mono-tabular">{id}:</strong> {label}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Delete Session Control */}
      <div className="rounded-xl border border-rose-200 bg-white p-6 space-y-4">
        <h2 className="text-lg font-bold text-slate-900">Manage Session Data</h2>
        {deletedMsg && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm font-medium text-emerald-900">
            <CheckCircle2 className="h-4 w-4" />
            <span>{deletedMsg}</span>
          </div>
        )}
        {!activeSession ? (
          <p className="text-sm text-slate-600">No active session is currently loaded.</p>
        ) : (
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="text-sm text-slate-700">
              Current session: <strong className="text-slate-900">{activeSession.title}</strong>
            </div>

            {!confirmDelete ? (
              <button
                type="button"
                onClick={() => setConfirmDelete(true)}
                className="inline-flex items-center gap-2 rounded-lg border border-rose-300 bg-rose-50 px-4 py-2 text-sm font-semibold text-rose-800 hover:bg-rose-100"
              >
                <Trash2 className="h-4 w-4" />
                Delete this session&apos;s audio and transcripts
              </button>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-semibold text-rose-900">Are you sure? This permanently deletes the files.</span>
                <button
                  type="button"
                  disabled={deleting}
                  onClick={handleDeleteSession}
                  className="rounded-lg bg-rose-700 px-4 py-2 text-sm font-semibold text-white hover:bg-rose-800 disabled:opacity-50"
                >
                  {deleting ? 'Deleting...' : 'Confirm delete'}
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmDelete(false)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-semibold text-slate-800 hover:bg-slate-50"
                >
                  Cancel
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
