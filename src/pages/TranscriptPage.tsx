import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Pause, Play, Sparkles, Volume2 } from 'lucide-react';
import { editAndRescoreUtterance, submitManualRating } from '../api';
import { UtteranceDetailPanel } from '../components/UtteranceDetailPanel';
import { formatTime, getCategoryStyle, getSpeakerClasses } from '../components/SpeakerStyle';
import type { ClassSession, TopicItem, Utterance } from '../types';

interface TranscriptPageProps {
  session: ClassSession;
  topics: TopicItem[];
  isPreviewMode?: boolean;
  onSessionUpdate: (s: ClassSession) => void;
  onGoSummary: () => void;
}

export function TranscriptPage({ session, topics, isPreviewMode = false, onSessionUpdate, onGoSummary }: TranscriptPageProps) {
  const [selectedId, setSelectedId] = useState<string | null>(session.utterances[0]?.id ?? null);
  const [speakerFilter, setSpeakerFilter] = useState<string>('ALL');
  const [flagFilter, setFlagFilter] = useState<'ALL' | 'review' | 'low_confidence' | 'recovered'>('ALL');

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [activeFileId, setActiveFileId] = useState<string>(session.audio_files[0]?.id ?? '');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const pendingSeekRef = useRef<number | null>(null);

  useEffect(() => {
    if (!session.utterances.some((u) => u.id === selectedId)) {
      setSelectedId(session.utterances[0]?.id ?? null);
    }
  }, [session.id, session.utterances.length]);

  const speakersList = useMemo(() => {
    const ids = new Set<string>();
    session.speakers.forEach((s) => ids.add(s.speaker_id));
    session.utterances.forEach((u) => ids.add(u.speaker_final));
    return Array.from(ids).sort();
  }, [session.speakers, session.utterances]);

  const filteredUtterances = useMemo(() => {
    return session.utterances.filter((u) => {
      if (speakerFilter !== 'ALL' && u.speaker_final !== speakerFilter) return false;
      if (flagFilter === 'review' && !u.needs_review && u.category_final !== 8) return false;
      if (flagFilter === 'low_confidence' && !u.low_confidence) return false;
      if (flagFilter === 'recovered' && !u.recovered) return false;
      return true;
    });
  }, [session.utterances, speakerFilter, flagFilter]);

  const selectedUtterance = useMemo(
    () => session.utterances.find((u) => u.id === selectedId) ?? null,
    [session.utterances, selectedId]
  );

  const playFromUtterance = (u: Utterance) => {
    setSelectedId(u.id);
    const el = audioRef.current;
    if (!el) return;

    if (activeFileId !== u.audio_file_id) {
      pendingSeekRef.current = u.start;
      setActiveFileId(u.audio_file_id);
      setTimeout(() => {
        if (audioRef.current) {
          audioRef.current.play().catch(() => {});
        }
      }, 120);
    } else {
      el.currentTime = u.start;
      el.play().catch(() => {});
    }
  };

  const togglePlayPause = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  };

  const activeAudioSrc = activeFileId
    ? `/api/sessions/${encodeURIComponent(session.id)}/audio/${encodeURIComponent(activeFileId)}`
    : '';
  const activeFileMeta = session.audio_files.find((f) => f.id === activeFileId);

  return (
    <div className="space-y-5">
      {/* Sticky Audio Bar */}
      <div className="sticky top-2 z-20 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={togglePlayPause}
              disabled={!activeAudioSrc}
              className="inline-flex h-10 w-10 items-center justify-center rounded-lg bg-blue-700 text-white hover:bg-blue-800 disabled:opacity-40"
              aria-label={isPlaying ? 'Pause audio' : 'Play audio'}
            >
              {isPlaying ? <Pause className="h-5 w-5" /> : <Play className="h-5 w-5" />}
            </button>
            <div>
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Volume2 className="h-4 w-4 text-slate-500" />
                <span>{activeFileMeta ? activeFileMeta.filename : 'Classroom audio'}</span>
                {activeFileMeta && (
                  <span className="text-slate-500 font-normal">· Topic: {activeFileMeta.topic}</span>
                )}
              </div>
              <div className="mt-0.5 font-mono-tabular text-xs text-slate-600">
                {formatTime(currentTime)} / {formatTime(duration || activeFileMeta?.duration_seconds || 0)} — Click any line below to play from that point
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {session.audio_files.length > 1 && (
              <select
                value={activeFileId}
                onChange={(e) => setActiveFileId(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900"
              >
                {session.audio_files.map((af, idx) => (
                  <option key={af.id} value={af.id}>
                    Part {idx + 1}: {af.topic}
                  </option>
                ))}
              </select>
            )}
            <button
              type="button"
              onClick={onGoSummary}
              className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
            >
              View Class Summary
            </button>
          </div>
        </div>

        <audio
          ref={audioRef}
          src={activeAudioSrc}
          onLoadedMetadata={() => {
            const el = audioRef.current;
            if (!el) return;
            setDuration(el.duration || 0);
            if (pendingSeekRef.current !== null) {
              el.currentTime = pendingSeekRef.current;
              pendingSeekRef.current = null;
              el.play().catch(() => {});
            }
          }}
          onTimeUpdate={() => {
            if (audioRef.current) setCurrentTime(audioRef.current.currentTime);
          }}
          onPlay={() => setIsPlaying(true)}
          onPause={() => setIsPlaying(false)}
          onEnded={() => setIsPlaying(false)}
          className="hidden"
        />
      </div>

      {/* Cloud Preview notice for uploaded files */}
      {isPreviewMode && !session.is_demo && (
        <div className="rounded-xl border border-blue-200 bg-blue-50 px-4 py-3 text-sm text-blue-950">
          <strong>Online preview mode:</strong> Full voice matching and speech-to-text run locally on your Windows 11 computer when launched with <code className="rounded bg-blue-100 px-1.5 py-0.5 text-xs">python start.py</code>. In this preview, matching Session 1 clips or sample lines are shown across all of your enrolled speakers.
        </div>
      )}

      {/* Removed Hallucinations notice */}
      {session.hallucinations.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-950">
          <div className="font-semibold">
            Removed {session.hallucinations.length} end-of-recording phrase(s) automatically:
          </div>
          <ul className="mt-1 list-disc pl-5 text-xs">
            {session.hallucinations.map((h, i) => (
              <li key={i}>
                [{h.scene} at {h.start.toFixed(1)} s] &ldquo;{h.text}&rdquo;
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-600">Speaker:</span>
          <button
            type="button"
            onClick={() => setSpeakerFilter('ALL')}
            className={`rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap ${
              speakerFilter === 'ALL' ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            All ({session.utterances.length})
          </button>
          {speakersList.map((sp) => (
            <button
              key={sp}
              type="button"
              onClick={() => setSpeakerFilter(sp)}
              className={`rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap ${
                speakerFilter === sp ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {sp}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              ['ALL', 'All lines'],
              ['review', 'Needs review'],
              ['low_confidence', 'Low confidence'],
              ['recovered', 'Recovered speech'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setFlagFilter(key)}
              className={`rounded-md px-3 py-1.5 text-xs font-semibold whitespace-nowrap ${
                flagFilter === key ? 'bg-blue-700 text-white' : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Split: Timeline + Detail Panel */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        <div className="lg:col-span-7 space-y-3">
          {filteredUtterances.length === 0 ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-600">
              No lines match the current filter. Try choosing <strong>All lines</strong> above.
            </div>
          ) : (
            filteredUtterances.map((u) => {
              const isSelected = u.id === selectedId;
              const isPlayingThis =
                isPlaying && activeFileId === u.audio_file_id && currentTime >= u.start && currentTime <= u.end;
              const spk = getSpeakerClasses(u.speaker_final);
              const isTeacher = u.speaker_final.toUpperCase() === 'T';

              return (
                <div
                  key={u.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => playFromUtterance(u)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      playFromUtterance(u);
                    }
                  }}
                  className={`cursor-pointer rounded-xl border p-4 transition-colors ${
                    isSelected
                      ? 'border-blue-700 bg-blue-50/40'
                      : isPlayingThis
                      ? 'border-emerald-500 bg-emerald-50/40'
                      : 'border-slate-200 bg-white hover:border-slate-300'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className={`inline-flex items-center rounded-md border px-2.5 py-0.5 text-xs font-bold ${spk.chip}`}>
                        {spk.label}
                      </span>
                      <span className="font-mono-tabular text-xs text-slate-500">
                        {formatTime(u.start)}–{formatTime(u.end)}
                      </span>
                      <span className="text-xs text-slate-500">· {u.topic}</span>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {!isTeacher && (
                        <span className={`rounded-md border px-2 py-0.5 text-xs font-semibold ${getCategoryStyle(u.category_final)}`}>
                          {u.form_final} · {u.category_name}
                        </span>
                      )}
                      {!isTeacher && (
                        <span className="font-mono-tabular text-sm font-bold text-slate-900">
                          {u.category_final === 8 || u.Q_final === null ? 'Review' : `${u.Q_final.toFixed(2)} / 5`}
                        </span>
                      )}
                    </div>
                  </div>

                  <p className="mt-2.5 text-base leading-relaxed text-slate-900">{u.text_final}</p>

                  {(u.low_confidence || u.recovered || u.needs_review || u.category_final === 8 || u.manual_ratings || u.edited) && (
                    <div className="mt-2.5 flex flex-wrap items-center gap-3 text-xs font-medium">
                      {u.low_confidence && (
                        <span className="inline-flex items-center gap-1 text-amber-800">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          Low speaker confidence
                        </span>
                      )}
                      {u.recovered && (
                        <span className="inline-flex items-center gap-1 text-blue-800">
                          <Sparkles className="h-3.5 w-3.5" />
                          Recovered missed speech
                        </span>
                      )}
                      {(u.needs_review || u.category_final === 8) && (
                        <span className="inline-flex items-center gap-1 font-semibold text-rose-800">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          Needs review (not scored)
                        </span>
                      )}
                      {u.manual_ratings && (
                        <span className="text-emerald-800 font-semibold">Teacher rated</span>
                      )}
                      {u.edited && !u.manual_ratings && (
                        <span className="text-slate-600">Edited &amp; re-scored</span>
                      )}
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        <div className="lg:col-span-5 lg:sticky lg:top-28">
          <UtteranceDetailPanel
            utterance={selectedUtterance}
            speakersList={speakersList}
            topicsList={topics}
            onPlay={playFromUtterance}
            onEditRescore={async (uttId, payload) => {
              const updated = await editAndRescoreUtterance(uttId, payload);
              onSessionUpdate(updated);
            }}
            onSaveManualRating={async (uttId, payload) => {
              const updated = await submitManualRating(uttId, payload);
              onSessionUpdate(updated);
            }}
          />
        </div>
      </div>
    </div>
  );
}
