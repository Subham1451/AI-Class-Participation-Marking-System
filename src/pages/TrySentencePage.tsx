import { useState } from 'react';
import { Sparkles } from 'lucide-react';
import { tryOneSentence } from '../api';
import { getCategoryStyle } from '../components/SpeakerStyle';
import type { TopicItem, TrySentenceResponse } from '../types';

const PRELOADED_EXAMPLES = [
  {
    label: 'Clarification question',
    text: 'Can you explain what overfitting means?',
    topic: 'Overfitting',
  },
  {
    label: 'Superficial remark',
    text: 'Sir, AI is everywhere nowadays.',
    topic: 'Decision Trees',
  },
  {
    label: 'Strong explanation',
    text: 'If the decision tree is allowed to keep splitting until every training observation is classified correctly, it may memorize noise and therefore perform poorly on unseen data.',
    topic: 'Overfitting',
  },
  {
    label: 'Real-world application',
    text: 'Can we use this clustering method to identify groups of households that need different government welfare interventions?',
    topic: 'Clustering',
  },
  {
    label: 'Unrelated question',
    text: 'What time is the next class?',
    topic: 'Clustering',
  },
];

export function TrySentencePage({ topics }: { topics: TopicItem[] }) {
  const [text, setText] = useState(PRELOADED_EXAMPLES[0].text);
  const [topic, setTopic] = useState(PRELOADED_EXAMPLES[0].topic);
  const [prevText, setPrevText] = useState('');
  const [result, setResult] = useState<TrySentenceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const runAnalysis = async (sentenceText: string, sentenceTopic: string, previous: string) => {
    setError('');
    if (!sentenceText.trim()) {
      setError('Please enter a sentence to analyse.');
      return;
    }
    setLoading(true);
    try {
      const res = await tryOneSentence({
        text: sentenceText.trim(),
        topic: sentenceTopic,
        previous_text: previous.trim(),
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not analyse sentence.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <h1 className="text-2xl font-bold text-slate-900">Try One Sentence</h1>
        <p className="mt-1 text-base text-slate-600">
          Test how the contribution rules and models evaluate a single spoken line without uploading audio.
        </p>

        {/* Preloaded 5 examples */}
        <div className="mt-5">
          <div className="text-xs font-semibold text-slate-600">Quick examples (click to load and test):</div>
          <div className="mt-2 flex flex-wrap gap-2">
            {PRELOADED_EXAMPLES.map((ex) => (
              <button
                key={ex.text}
                type="button"
                onClick={() => {
                  setText(ex.text);
                  setTopic(ex.topic);
                  runAnalysis(ex.text, ex.topic, prevText);
                }}
                className="rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-left text-xs font-semibold text-slate-800 hover:bg-slate-100"
              >
                {ex.label} ({ex.topic})
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runAnalysis(text, topic, prevText);
          }}
          className="lg:col-span-6 space-y-4 rounded-xl border border-slate-200 bg-white p-6"
        >
          <div>
            <label className="block text-sm font-semibold text-slate-800">Current topic</label>
            <select
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-base text-slate-900"
            >
              {topics.map((t) => (
                <option key={t.name} value={t.name}>
                  {t.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-sm font-semibold text-slate-800">Student sentence</label>
            <textarea
              rows={4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Type a student comment or question..."
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-3 text-base text-slate-900"
            />
          </div>

          <div>
            <label className="block text-sm font-semibold text-slate-800">
              Previous line (optional — used to check for repeats)
            </label>
            <input
              type="text"
              value={prevText}
              onChange={(e) => setPrevText(e.target.value)}
              placeholder="Paste the preceding teacher or student line..."
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
            />
          </div>

          {error && <p className="text-sm font-medium text-rose-700">{error}</p>}

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
          >
            <Sparkles className="h-4 w-4" />
            {loading ? 'Analysing...' : 'Analyse Sentence'}
          </button>
        </form>

        {/* Result Card */}
        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-6">
          {!result ? (
            <div className="py-12 text-center text-sm text-slate-600">
              Pick an example or enter a sentence on the left, then click <strong>Analyse Sentence</strong> to see the suggested category, score, and reason.
            </div>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4">
                <div>
                  <div className="text-xs font-medium text-slate-500">Suggested quality score</div>
                  <div className="font-mono-tabular text-3xl font-extrabold text-slate-900">
                    {result.category_pred === 8 || result.Q_pred === null ? (
                      <span className="text-lg font-bold text-amber-800">Needs review (no score)</span>
                    ) : (
                      <>
                        {result.Q_pred.toFixed(2)} <span className="text-sm font-normal text-slate-500">/ 5.00</span>
                      </>
                    )}
                  </div>
                </div>
                <div className="text-right">
                  <span className={`inline-block rounded-md border px-3 py-1 text-xs font-semibold ${getCategoryStyle(result.category_pred)}`}>
                    {result.category_name}
                  </span>
                  <div className="mt-1 text-xs text-slate-600">
                    Contribution type: <strong className="text-slate-900">{result.form_pred}</strong>
                  </div>
                </div>
              </div>

              <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-4">
                <div>
                  <div className="flex justify-between text-xs font-medium text-slate-700">
                    <span>How related to the topic ({topic})</span>
                    <span className="font-mono-tabular font-bold text-slate-900">
                      {Math.round(result.relevance_topic * 100)}%
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded bg-slate-200">
                    <div
                      className="h-full rounded bg-blue-700"
                      style={{ width: `${Math.min(100, Math.round(result.relevance_topic * 100))}%` }}
                    />
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-xs font-medium text-slate-700">
                    <span>How related to the whole course</span>
                    <span className="font-mono-tabular font-bold text-slate-900">
                      {Math.round(result.relevance_course * 100)}%
                    </span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded bg-slate-200">
                    <div
                      className="h-full rounded bg-slate-600"
                      style={{ width: `${Math.min(100, Math.round(result.relevance_course * 100))}%` }}
                    />
                  </div>
                </div>

                {result.connection_to_previous !== null && (
                  <div className="flex justify-between border-t border-slate-200 pt-2 text-xs text-slate-700">
                    <span>Similarity to the previous line</span>
                    <span className="font-mono-tabular font-bold text-slate-900">
                      {Math.round(result.connection_to_previous * 100)}%
                    </span>
                  </div>
                )}
              </div>

              <div>
                <div className="text-xs font-semibold text-slate-500">Reason</div>
                <p className="mt-1 text-base text-slate-900">{result.explanation}</p>
              </div>

              <div>
                <div className="text-xs font-semibold text-slate-500">Rules checked</div>
                <ul className="mt-1 list-disc space-y-1 pl-5 text-xs text-slate-700">
                  {result.rules_fired.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
