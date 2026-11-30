import { useEffect, useState } from 'react';
import { Play, RotateCcw, SlidersHorizontal, CheckCircle2, AlertTriangle } from 'lucide-react';
import { computeManualRating, RUBRIC_DIMENSIONS } from '../scoring';
import type { TopicItem, Utterance } from '../types';
import { formatTime, getCategoryStyle, getSpeakerClasses } from './SpeakerStyle';

interface UtteranceDetailPanelProps {
  utterance: Utterance | null;
  speakersList: string[];
  topicsList: TopicItem[];
  onPlay: (utterance: Utterance) => void;
  onEditRescore: (utteranceId: string, payload: { text_final: string; speaker_final: string; topic: string }) => Promise<void>;
  onSaveManualRating: (
    utteranceId: string,
    payload: {
      R: number;
      C: number;
      D: number;
      CT: number;
      E: number;
      A: number;
      form: string;
      is_unclear: boolean;
      is_repeat: boolean;
      is_bare_agreement: boolean;
      is_elaboration_new: boolean;
      reason: string;
    }
  ) => Promise<void>;
}

const FORMS = ['ANSWER', 'QUESTION', 'EXAMPLE', 'ELABORATE', 'CHALLENGE', 'AGREE', 'OTHER'];

export function UtteranceDetailPanel({
  utterance,
  speakersList,
  topicsList,
  onPlay,
  onEditRescore,
  onSaveManualRating,
}: UtteranceDetailPanelProps) {
  const [editText, setEditText] = useState('');
  const [editSpeaker, setEditSpeaker] = useState('');
  const [editTopic, setEditTopic] = useState('');
  const [savingEdit, setSavingEdit] = useState(false);

  const [rateOpen, setRateOpen] = useState(false);
  const [dims, setDims] = useState({ R: 3, C: 4, D: 2, CT: 0, E: 0, A: 0 });
  const [manualForm, setManualForm] = useState('ANSWER');
  const [isUnclear, setIsUnclear] = useState(false);
  const [isRepeat, setIsRepeat] = useState(false);
  const [isAgree, setIsAgree] = useState(false);
  const [isElabNew, setIsElabNew] = useState(false);
  const [manualReason, setManualReason] = useState('');
  const [savingRating, setSavingRating] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    if (!utterance) return;
    setEditText(utterance.text_final);
    setEditSpeaker(utterance.speaker_final);
    setEditTopic(utterance.topic);
    setStatusMsg('');

    if (utterance.manual_ratings) {
      setDims({
        R: utterance.manual_ratings.R,
        C: utterance.manual_ratings.C,
        D: utterance.manual_ratings.D,
        CT: utterance.manual_ratings.CT,
        E: utterance.manual_ratings.E,
        A: utterance.manual_ratings.A,
      });
      setManualReason(utterance.manual_reason || '');
      setRateOpen(true);
    } else {
      setDims({ R: 3, C: 4, D: 2, CT: 0, E: 0, A: 0 });
      setManualForm(utterance.form_final === 'TEACHER' || utterance.form_final === 'REPEAT' ? 'ANSWER' : utterance.form_final || 'ANSWER');
      setIsUnclear(utterance.category_final === 8);
      setIsRepeat(utterance.form_final === 'REPEAT');
      setIsAgree(utterance.form_final === 'AGREE');
      setIsElabNew(utterance.form_final === 'ELABORATE');
      setManualReason('');
      setRateOpen(false);
    }
  }, [utterance?.id]);

  if (!utterance) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-slate-600">
        Select any spoken line in the transcript to inspect how its score was suggested, edit the text or speaker, or rate it yourself.
      </div>
    );
  }

  const spkStyle = getSpeakerClasses(utterance.speaker_final);
  const isTeacher = utterance.speaker_final.toUpperCase() === 'T';
  const livePreview = computeManualRating({
    ...dims,
    form: manualForm,
    is_unclear: isUnclear,
    is_repeat: isRepeat,
    is_bare_agreement: isAgree,
    is_elaboration_new: isElabNew,
  });

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editText.trim()) return;
    setSavingEdit(true);
    setStatusMsg('');
    try {
      await onEditRescore(utterance.id, {
        text_final: editText.trim(),
        speaker_final: editSpeaker,
        topic: editTopic,
      });
      setStatusMsg('Updated transcript and re-scored this line.');
    } finally {
      setSavingEdit(false);
    }
  };

  const handleSaveManual = async () => {
    setSavingRating(true);
    setStatusMsg('');
    try {
      await onSaveManualRating(utterance.id, {
        ...dims,
        form: manualForm,
        is_unclear: isUnclear,
        is_repeat: isRepeat,
        is_bare_agreement: isAgree,
        is_elaboration_new: isElabNew,
        reason: manualReason.trim(),
      });
      setStatusMsg('Saved your manual rating and updated the student average.');
    } finally {
      setSavingRating(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4">
        <div className="flex items-center gap-2.5">
          <span className={`inline-flex items-center rounded-md border px-2.5 py-1 text-sm font-semibold ${spkStyle.chip}`}>
            {spkStyle.label}
          </span>
          <span className="font-mono-tabular text-sm text-slate-600">
            {formatTime(utterance.start)} – {formatTime(utterance.end)}
          </span>
        </div>
        <button
          type="button"
          onClick={() => onPlay(utterance)}
          className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-3 py-1.5 text-sm font-semibold text-white hover:bg-blue-800 whitespace-nowrap"
        >
          <Play className="h-4 w-4" />
          Play clip
        </button>
      </div>

      {/* Automatic result summary */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-xs font-medium text-slate-500">Suggested quality score</div>
            <div className="mt-0.5 font-mono-tabular text-2xl font-bold text-slate-900">
              {isTeacher ? (
                <span className="text-base font-medium text-slate-600">Context only (not scored)</span>
              ) : utterance.category_final === 8 || utterance.Q_final === null ? (
                <span className="text-base font-semibold text-amber-800">Needs teacher review (no score)</span>
              ) : (
                <>
                  {utterance.Q_final.toFixed(2)} <span className="text-sm font-normal text-slate-500">/ 5.00</span>
                </>
              )}
            </div>
          </div>
          <div className="text-right">
            <span className={`inline-block rounded-md border px-2.5 py-1 text-xs font-semibold ${getCategoryStyle(utterance.category_final)}`}>
              {utterance.category_name}
            </span>
            {!isTeacher && (
              <div className="mt-1 text-xs text-slate-600">
                Contribution type: <strong className="text-slate-900">{utterance.form_final}</strong>
              </div>
            )}
          </div>
        </div>

        {/* Plain-language relevance bars */}
        {!isTeacher && (
          <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700">
                <span>How related to the topic ({utterance.topic})</span>
                <span className="font-mono-tabular font-semibold text-slate-900">
                  {Math.round(utterance.relevance_topic * 100)}%
                </span>
              </div>
              <div className="mt-1 h-2.5 w-full overflow-hidden rounded bg-slate-200">
                <div
                  className="h-full rounded bg-blue-700"
                  style={{ width: `${Math.min(100, Math.round(utterance.relevance_topic * 100))}%` }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium text-slate-700">
                <span>How related to the whole course</span>
                <span className="font-mono-tabular font-semibold text-slate-900">
                  {Math.round(utterance.relevance_course * 100)}%
                </span>
              </div>
              <div className="mt-1 h-2.5 w-full overflow-hidden rounded bg-slate-200">
                <div
                  className="h-full rounded bg-slate-600"
                  style={{ width: `${Math.min(100, Math.round(utterance.relevance_course * 100))}%` }}
                />
              </div>
            </div>

            {utterance.connection_to_previous !== null && (
              <div className="flex justify-between border-t border-slate-200 pt-2 text-xs text-slate-700">
                <span>Similarity to the previous line</span>
                <span className="font-mono-tabular font-semibold text-slate-900">
                  {Math.round(utterance.connection_to_previous * 100)}%
                  {utterance.connection_to_previous >= 0.85 ? ' (Repeat threshold reached)' : ''}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Reason & rules fired */}
        <div className="space-y-2 text-sm">
          <div>
            <div className="text-xs font-semibold text-slate-500">Reason</div>
            <p className="mt-0.5 text-slate-800">{utterance.explanation}</p>
          </div>
          {utterance.rules_fired.length > 0 && (
            <div>
              <div className="text-xs font-semibold text-slate-500">Rules that fired</div>
              <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-slate-700">
                {utterance.rules_fired.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Edit text & speaker + re-score */}
      <form onSubmit={handleSaveEdit} className="space-y-3 border-t border-slate-200 pt-4">
        <div className="text-sm font-semibold text-slate-900">Edit transcript or speaker</div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="block text-xs font-medium text-slate-700">Speaker</label>
            <select
              value={editSpeaker}
              onChange={(e) => setEditSpeaker(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
            >
              {Array.from(new Set(['T', ...speakersList, editSpeaker])).map((sp) => (
                <option key={sp} value={sp}>
                  {sp === 'T' ? 'T (Teacher)' : sp}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700">Topic</label>
            <select
              value={editTopic}
              onChange={(e) => setEditTopic(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-900"
            >
              {topicsList.map((t) => (
                <option key={t.name} value={t.name}>
                  {t.name}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Transcript text</label>
          <textarea
            rows={3}
            value={editText}
            onChange={(e) => setEditText(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-2.5 text-sm text-slate-900"
          />
        </div>
        <button
          type="submit"
          disabled={savingEdit}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-semibold text-slate-900 hover:bg-slate-50 disabled:opacity-50"
        >
          <RotateCcw className="h-4 w-4" />
          {savingEdit ? 'Re-scoring...' : 'Save & re-score this line'}
        </button>
      </form>

      {/* Teacher Rating Mode (Section 6A) */}
      {!isTeacher && (
        <div className="border-t border-slate-200 pt-4">
          <button
            type="button"
            onClick={() => setRateOpen((v) => !v)}
            className="flex w-full items-center justify-between rounded-lg border border-slate-300 bg-slate-50 px-3.5 py-2.5 text-sm font-semibold text-slate-900 hover:bg-slate-100"
          >
            <span className="inline-flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-blue-700" />
              Rate it yourself (Teacher Rating Mode)
            </span>
            <span className="text-xs text-slate-600">{rateOpen ? 'Hide' : 'Open'}</span>
          </button>

          {rateOpen && (
            <div className="mt-4 space-y-4 rounded-lg border border-slate-200 bg-slate-50 p-4">
              <p className="text-xs text-slate-600">
                Set the six dimensions (0 to 5). The app computes <span className="font-mono-tabular">D_eff</span>,{' '}
                <span className="font-mono-tabular">V</span>, quality <span className="font-mono-tabular">Q</span>, and category using the exact scoring formula.
              </p>

              <div>
                <label className="block text-xs font-medium text-slate-700">Contribution form</label>
                <select
                  value={manualForm}
                  onChange={(e) => setManualForm(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900"
                >
                  {FORMS.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-3">
                {RUBRIC_DIMENSIONS.map((d) => {
                  const val = dims[d.key];
                  return (
                    <div key={d.key} className="rounded-lg border border-slate-200 bg-white p-3">
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-semibold text-slate-900">
                          {d.key}: {d.name}
                        </span>
                        <span className="font-mono-tabular text-sm font-bold text-blue-800">{val} / 5</span>
                      </div>
                      <p className="mt-0.5 text-xs text-slate-600">{d.question}</p>
                      <input
                        type="range"
                        min={0}
                        max={5}
                        step={1}
                        value={val}
                        onChange={(e) => setDims((prev) => ({ ...prev, [d.key]: Number(e.target.value) }))}
                        className="mt-2 w-full accent-blue-700"
                      />
                      <div className="mt-1 text-xs font-medium text-slate-800">
                        Anchor {val}: {d.anchors[val]}
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 gap-2 text-xs text-slate-800 sm:grid-cols-2">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={isUnclear} onChange={(e) => setIsUnclear(e.target.checked)} />
                  Evidence unclear (Category 8)
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={isRepeat} onChange={(e) => setIsRepeat(e.target.checked)} />
                  Repeat of previous line (Q = 0)
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={isAgree} onChange={(e) => setIsAgree(e.target.checked)} />
                  Bare agreement (Q = 0)
                </label>
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={isElabNew} onChange={(e) => setIsElabNew(e.target.checked)} />
                  Builds &amp; adds something new
                </label>
              </div>

              {/* Live Formula Result */}
              <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-3 text-xs text-slate-900">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tabular">
                  <span>D_eff = {livePreview.D_eff}</span>
                  <span>V = {livePreview.V}</span>
                  <span className="text-sm font-bold text-blue-900">
                    Q = {livePreview.Q === null ? 'Review (no score)' : `${livePreview.Q.toFixed(2)} / 5`}
                  </span>
                </div>
                <div className="mt-1.5 font-semibold text-slate-900">
                  Category {livePreview.category}: {livePreview.category_name}
                </div>
                {livePreview.flags.includes('misconception') && (
                  <div className="mt-1 inline-flex items-center gap-1 text-amber-800 font-semibold">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Flagged: Misconception (R &ge; 3 and C &lt; 3)
                  </div>
                )}
                {livePreview.rules_fired.length > 0 && (
                  <ul className="mt-1 list-disc pl-4 text-slate-700">
                    {livePreview.rules_fired.map((rf, idx) => (
                      <li key={idx}>{rf}</li>
                    ))}
                  </ul>
                )}
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700">Optional note / reason</label>
                <input
                  type="text"
                  value={manualReason}
                  onChange={(e) => setManualReason(e.target.value)}
                  placeholder="Why you adjusted this rating..."
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                />
              </div>

              <button
                type="button"
                disabled={savingRating}
                onClick={handleSaveManual}
                className="w-full rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
              >
                {savingRating ? 'Saving rating...' : 'Save my rating (overrides system suggestion)'}
              </button>
            </div>
          )}
        </div>
      )}

      {statusMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs font-medium text-emerald-900">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{statusMsg}</span>
        </div>
      )}
    </div>
  );
}
