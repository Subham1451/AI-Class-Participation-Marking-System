import { useEffect } from 'react';
import { CheckCircle2, Circle, Loader2, AlertCircle } from 'lucide-react';
import { fetchSession } from '../api';
import type { ClassSession } from '../types';

const PIPELINE_STEPS = [
  'Reading audio',
  'Speech to text',
  'Checking missed speech',
  'Identifying speakers',
  'Analysing contributions',
  'Computing scores',
];

interface ProcessingPageProps {
  session: ClassSession;
  onSessionUpdate: (s: ClassSession) => void;
  onComplete: () => void;
  onBackToNew: () => void;
}

export function ProcessingPage({ session, onSessionUpdate, onComplete, onBackToNew }: ProcessingPageProps) {
  useEffect(() => {
    if (session.status === 'completed' || session.status === 'error') return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchSession(session.id);
        onSessionUpdate(updated);
        if (updated.status === 'completed') {
          clearInterval(timer);
        }
      } catch {
        // retry on next tick
      }
    }, 650);
    return () => clearInterval(timer);
  }, [session.id, session.status]);

  const currentIdx = PIPELINE_STEPS.indexOf(session.current_step);

  return (
    <div className="mx-auto max-w-2xl space-y-6 rounded-xl border border-slate-200 bg-white p-8">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Processing Class Audio</h1>
          <p className="mt-1 text-sm text-slate-600">{session.title}</p>
        </div>
        <div className="text-right font-mono-tabular">
          <div className="text-2xl font-bold text-blue-800">{session.progress}%</div>
          <div className="text-xs text-slate-500">Time taken: {session.elapsed_seconds.toFixed(1)} s</div>
        </div>
      </div>

      {/* Progress Bar */}
      <div className="h-3 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={`h-full transition-all duration-300 ${session.status === 'error' ? 'bg-rose-600' : 'bg-blue-700'}`}
          style={{ width: `${session.progress}%` }}
        />
      </div>

      {/* 6 Step List */}
      <ol className="space-y-3">
        {PIPELINE_STEPS.map((step, idx) => {
          const isDone = session.status === 'completed' || (currentIdx > idx && session.status !== 'error');
          const isActive = session.status === 'processing' && currentIdx === idx;
          return (
            <li
              key={step}
              className={`flex items-center justify-between rounded-lg border px-4 py-3 ${
                isActive
                  ? 'border-blue-300 bg-blue-50 text-blue-950'
                  : isDone
                  ? 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
                  : 'border-slate-200 bg-slate-50 text-slate-500'
              }`}
            >
              <div className="flex items-center gap-3">
                {isDone ? (
                  <CheckCircle2 className="h-5 w-5 text-emerald-700" />
                ) : isActive ? (
                  <Loader2 className="h-5 w-5 animate-spin text-blue-700" />
                ) : (
                  <Circle className="h-5 w-5 text-slate-400" />
                )}
                <span className="text-base font-medium">{step}</span>
              </div>
              <span className="text-xs font-semibold">
                {isDone ? 'Done' : isActive ? 'Running' : 'Waiting'}
              </span>
            </li>
          );
        })}
      </ol>

      {session.status === 'error' && (
        <div className="space-y-3 rounded-lg border border-rose-300 bg-rose-50 p-4 text-sm text-rose-900">
          <div className="flex items-center gap-2 font-semibold">
            <AlertCircle className="h-5 w-5 shrink-0" />
            <span>We could not finish processing this audio.</span>
          </div>
          <p>{session.error_message || 'Check that your audio files are valid mp3, m4a, or wav files.'}</p>
          <button
            type="button"
            onClick={onBackToNew}
            className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            Back to New Session
          </button>
        </div>
      )}

      {session.status === 'completed' && (
        <div className="flex items-center justify-between rounded-lg border border-emerald-200 bg-emerald-50 p-4">
          <div className="text-sm font-medium text-emerald-900">
            Finished in <span className="font-mono-tabular font-bold">{session.elapsed_seconds.toFixed(1)} s</span>. Ready for teacher review.
          </div>
          <button
            type="button"
            onClick={onComplete}
            className="rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800"
          >
            Open Transcript
          </button>
        </div>
      )}
    </div>
  );
}
