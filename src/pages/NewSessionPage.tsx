import { useState } from 'react';
import { ArrowDown, ArrowUp, Play, Plus, Trash2, Upload } from 'lucide-react';
import { createClassSession } from '../api';
import type { TopicItem } from '../types';

interface StagedAudio {
  id: string;
  file: File;
  topic: string;
}

interface StagedSpeaker {
  id: string;
  speakerId: string;
  file: File;
}

interface NewSessionPageProps {
  topics: TopicItem[];
  defaultVocabHint: string;
  onSessionStarted: (sessionId: string) => void;
  onLoadDemo: () => Promise<void>;
  demoLoading: boolean;
}

const VALID_AUDIO_EXTS = new Set(['.mp3', '.m4a', '.wav', '.mpeg', '.aac', '.ogg', '.opus', '.mp4', '.flac']);

function hasValidAudioExt(filename: string): boolean {
  const dot = filename.lastIndexOf('.');
  if (dot < 0) return false;
  return VALID_AUDIO_EXTS.has(filename.slice(dot).toLowerCase());
}

export function NewSessionPage({
  topics,
  defaultVocabHint,
  onSessionStarted,
  onLoadDemo,
  demoLoading,
}: NewSessionPageProps) {
  const [title, setTitle] = useState('Class Session');
  const [vocabHint, setVocabHint] = useState(defaultVocabHint);
  const [autoTopic, setAutoTopic] = useState(false);
  const [consent, setConsent] = useState(false);
  const [stagedAudio, setStagedAudio] = useState<StagedAudio[]>([]);
  const [stagedSpeakers, setStagedSpeakers] = useState<StagedSpeaker[]>([]);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const defaultTopicName = topics[0]?.name ?? 'Decision Trees';

  const handleAddAudioFiles = (files: FileList | null) => {
    if (!files) return;
    setError('');
    const next: StagedAudio[] = [];
    for (const file of Array.from(files)) {
      if (!hasValidAudioExt(file.name)) {
        setError('We could not read this audio file. Try mp3, m4a or wav.');
        return;
      }
      next.push({
        id: `${Date.now()}-${Math.random()}`,
        file,
        topic: topics[stagedAudio.length + next.length]?.name ?? defaultTopicName,
      });
    }
    setStagedAudio((prev) => [...prev, ...next]);
  };

  const handleAddSpeakerClips = (files: FileList | null) => {
    if (!files) return;
    setError('');
    const next: StagedSpeaker[] = [];
    for (const file of Array.from(files)) {
      if (!hasValidAudioExt(file.name)) {
        setError('We could not read this audio file. Try mp3, m4a or wav.');
        return;
      }
      const totalIdx = stagedSpeakers.length + next.length;
      const defaultId = totalIdx === 0 ? 'T' : `S${String(totalIdx).padStart(2, '0')}`;
      next.push({
        id: `${Date.now()}-${Math.random()}`,
        speakerId: defaultId,
        file,
      });
    }
    setStagedSpeakers((prev) => [...prev, ...next]);
  };

  const moveAudio = (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= stagedAudio.length) return;
    const copy = [...stagedAudio];
    [copy[idx], copy[target]] = [copy[target], copy[idx]];
    setStagedAudio(copy);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');

    if (!consent) {
      setError('Please confirm that all speakers gave permission to be recorded and processed.');
      return;
    }
    if (stagedAudio.length === 0) {
      setError('Please upload at least one class audio recording.');
      return;
    }
    if (stagedSpeakers.length < 2) {
      setError('Please upload at least two speaker voice clips (for example T and S01).');
      return;
    }
    const cleanIds = stagedSpeakers.map((s) => s.speakerId.trim().toUpperCase());
    if (cleanIds.some((id) => !id) || new Set(cleanIds).size !== cleanIds.length) {
      setError('Each enrolled speaker needs a unique ID (such as T, S01, S02).');
      return;
    }

    const formData = new FormData();
    formData.append('title', title.trim() || 'Class Session');
    formData.append('vocab_hint', vocabHint.trim() || defaultVocabHint);
    formData.append('auto_topic', String(autoTopic));
    formData.append('consent_confirmed', String(consent));
    formData.append('audio_topics_json', JSON.stringify(stagedAudio.map((a) => a.topic)));
    formData.append('speaker_ids_json', JSON.stringify(cleanIds));

    for (const a of stagedAudio) {
      formData.append('audio_files', a.file);
    }
    for (const sp of stagedSpeakers) {
      formData.append('speaker_clips', sp.file);
    }

    setSubmitting(true);
    try {
      const res = await createClassSession(formData);
      onSessionStarted(res.session_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not start processing.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Intro & Quick Demo Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-stretch">
        <div className="lg:col-span-8 rounded-xl border border-slate-200 bg-white p-6">
          <h1 className="text-2xl font-bold text-slate-900 sm:text-3xl">New Class Session</h1>
          <p className="mt-2 text-base text-slate-600">
            Upload your class recording and one short voice clip (10–20 seconds) per person. Everything stays on your computer—nothing is uploaded to the cloud.
          </p>
        </div>

        <div className="lg:col-span-4 flex flex-col justify-between rounded-xl border border-blue-200 bg-blue-50/70 p-6">
          <div>
            <h2 className="text-lg font-bold text-slate-900">Instant Demo Mode</h2>
            <p className="mt-1 text-sm text-slate-700">
              Load the precomputed Session 1 class discussion right away for a live demonstration without waiting.
            </p>
          </div>
          <button
            type="button"
            onClick={onLoadDemo}
            disabled={demoLoading}
            className="mt-4 inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
          >
            <Play className="h-4 w-4" />
            {demoLoading ? 'Loading Demo...' : 'Load Session 1 Demo'}
          </button>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-6">
        {/* Step 1: Class Info & Audio */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <h2 className="text-xl font-bold text-slate-900">1. Class Audio Files (in order)</h2>
              <p className="text-sm text-slate-600">
                Add one or more recordings (mp3, m4a, wav, mpeg) and pick the topic discussed in each part.
              </p>
            </div>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800">
              <Upload className="h-4 w-4" />
              Add Class Audio
              <input
                type="file"
                multiple
                accept=".mp3,.m4a,.wav,.mpeg,.aac,.ogg,.opus,.mp4,.flac"
                onChange={(e) => handleAddAudioFiles(e.target.files)}
                className="sr-only"
              />
            </label>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="block text-sm font-semibold text-slate-800">Session title</label>
              <input
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="e.g., Week 4 — Decision Trees & Overfitting"
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-base text-slate-900"
              />
            </div>

            <div>
              <label className="block text-sm font-semibold text-slate-800">
                Class vocabulary hint (helps spelling technical terms)
              </label>
              <input
                type="text"
                value={vocabHint}
                onChange={(e) => setVocabHint(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              />
            </div>
          </div>

          {stagedAudio.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm text-slate-600">
              No class audio added yet. Click <strong>Add Class Audio</strong> above to select your recordings in order.
            </div>
          ) : (
            <div className="space-y-3">
              {stagedAudio.map((item, idx) => (
                <div
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3.5"
                >
                  <div className="flex items-center gap-3">
                    <span className="font-mono-tabular text-sm font-bold text-slate-500">
                      #{idx + 1}
                    </span>
                    <div>
                      <div className="text-sm font-semibold text-slate-900">{item.file.name}</div>
                      <div className="text-xs text-slate-500 font-mono-tabular">
                        {(item.file.size / (1024 * 1024)).toFixed(2)} MB
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <label className="text-xs font-medium text-slate-600">Topic:</label>
                    <select
                      value={item.topic}
                      onChange={(e) =>
                        setStagedAudio((prev) =>
                          prev.map((a) => (a.id === item.id ? { ...a, topic: e.target.value } : a))
                        )
                      }
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-sm text-slate-900"
                    >
                      {topics.map((t) => (
                        <option key={t.name} value={t.name}>
                          {t.name}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => moveAudio(idx, -1)}
                      disabled={idx === 0}
                      className="rounded-lg border border-slate-300 bg-white p-1.5 text-slate-700 hover:bg-slate-100 disabled:opacity-40"
                      aria-label="Move up"
                    >
                      <ArrowUp className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => moveAudio(idx, 1)}
                      disabled={idx === stagedAudio.length - 1}
                      className="rounded-lg border border-slate-300 bg-white p-1.5 text-slate-700 hover:bg-slate-100 disabled:opacity-40"
                      aria-label="Move down"
                    >
                      <ArrowDown className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setStagedAudio((prev) => prev.filter((a) => a.id !== item.id))}
                      className="rounded-lg border border-rose-200 bg-white p-1.5 text-rose-700 hover:bg-rose-50"
                      aria-label="Remove audio"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          <label className="flex items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-800">
            <input
              type="checkbox"
              checked={autoTopic}
              onChange={(e) => setAutoTopic(e.target.checked)}
              className="mt-1 h-4 w-4 accent-blue-700"
            />
            <span>
              <strong>Experimental: Auto-detect topic from teacher speech</strong> — switches topic automatically whenever a teacher utterance closely matches a topic description. You can always override any line later.
            </span>
          </label>
        </div>

        {/* Step 2: Speaker Enrollment */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <h2 className="text-xl font-bold text-slate-900">2. Speaker Voice Clips (10–20 seconds each)</h2>
              <p className="text-sm text-slate-600">
                Upload one clear voice clip per person. Use speaker IDs only (<strong>T</strong> for Teacher, <strong>S01</strong>, <strong>S02</strong>, ... for students — do not enter real names).
              </p>
            </div>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 hover:bg-slate-50">
              <Plus className="h-4 w-4" />
              Add Voice Clips
              <input
                type="file"
                multiple
                accept=".mp3,.m4a,.wav,.mpeg,.aac,.ogg,.opus,.mp4,.flac"
                onChange={(e) => handleAddSpeakerClips(e.target.files)}
                className="sr-only"
              />
            </label>
          </div>

          {stagedSpeakers.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm text-slate-600">
              No voice clips added yet. Add a clip for the teacher (<strong>T</strong>) and each student (<strong>S01</strong>, <strong>S02</strong>, ...).
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {stagedSpeakers.map((sp) => (
                <div key={sp.id} className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs font-semibold text-slate-700">Speaker ID</label>
                    <button
                      type="button"
                      onClick={() => setStagedSpeakers((prev) => prev.filter((x) => x.id !== sp.id))}
                      className="text-xs font-medium text-rose-700 hover:underline"
                    >
                      Remove
                    </button>
                  </div>
                  <input
                    type="text"
                    value={sp.speakerId}
                    onChange={(e) =>
                      setStagedSpeakers((prev) =>
                        prev.map((x) => (x.id === sp.id ? { ...x, speakerId: e.target.value.toUpperCase() } : x))
                      )
                    }
                    placeholder="T or S01"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono-tabular text-sm font-bold text-slate-900"
                  />
                  <div className="truncate text-xs text-slate-600" title={sp.file.name}>
                    Clip: {sp.file.name}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Step 3: Consent & Start */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <label className="flex items-start gap-3 text-base text-slate-900">
            <input
              type="checkbox"
              checked={consent}
              onChange={(e) => setConsent(e.target.checked)}
              className="mt-1 h-5 w-5 accent-blue-700"
            />
            <span className="font-medium">
              All speakers gave permission to be recorded and processed
            </span>
          </label>

          {error && (
            <div className="rounded-lg border border-rose-300 bg-rose-50 px-4 py-3 text-sm font-medium text-rose-900">
              {error}
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
            <p className="text-sm text-slate-600">
              Teacher utterances (<span className="font-mono-tabular font-semibold">T</span>) are kept for context only and are never scored.
            </p>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-blue-700 px-6 py-3 text-base font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
            >
              {submitting ? 'Starting...' : 'Start Processing'}
            </button>
          </div>
        </div>
      </form>
    </div>
  );
}
