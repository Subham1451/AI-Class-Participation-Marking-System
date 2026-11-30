import { useState } from 'react';
import { Plus, Trash2, CheckCircle2 } from 'lucide-react';
import { deleteCustomTopic, saveTopic } from '../api';
import type { TopicItem } from '../types';

interface TopicsPageProps {
  topics: TopicItem[];
  onTopicsUpdated: (next: TopicItem[]) => void;
}

export function TopicsPage({ topics, onTopicsUpdated }: TopicsPageProps) {
  const [name, setName] = useState('');
  const [snippetsText, setSnippetsText] = useState('');
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setStatus('');
    const snippets = snippetsText
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (!name.trim() || snippets.length === 0) {
      setError('Enter a topic name and at least one short sentence or slide bullet.');
      return;
    }
    setSaving(true);
    try {
      const updated = await saveTopic(name.trim(), snippets);
      onTopicsUpdated(updated);
      setStatus(`Saved topic "${name.trim()}" (${snippets.length} description sentences).`);
      setName('');
      setSnippetsText('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save topic.');
    } finally {
      setSaving(false);
    }
  };

  const handleEditExisting = (t: TopicItem) => {
    setName(t.name);
    setSnippetsText(t.snippets.join('\n'));
    setStatus('');
    setError('');
  };

  const handleDelete = async (topicName: string) => {
    const updated = await deleteCustomTopic(topicName);
    onTopicsUpdated(updated);
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <h1 className="text-2xl font-bold text-slate-900">Topic Settings</h1>
        <p className="mt-1 text-base text-slate-600">
          Add new class topics or update existing descriptions by pasting a few short sentences or slide bullets. These guide how the system measures relevance to the topic.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-start">
        <form onSubmit={handleSave} className="lg:col-span-5 space-y-4 rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-lg font-bold text-slate-900">Add or edit a topic</h2>
          <div>
            <label className="block text-sm font-semibold text-slate-800">Topic name</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g., Logistic Regression"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-base text-slate-900"
            />
          </div>
          <div>
            <label className="block text-sm font-semibold text-slate-800">
              Short sentences or slide points (one per line)
            </label>
            <textarea
              rows={6}
              value={snippetsText}
              onChange={(e) => setSnippetsText(e.target.value)}
              placeholder="Paste 3 to 5 clear sentences describing the concept..."
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white p-3 text-sm text-slate-900"
            />
          </div>

          {error && <p className="text-sm font-medium text-rose-700">{error}</p>}
          {status && (
            <p className="inline-flex items-center gap-1.5 text-sm font-medium text-emerald-800">
              <CheckCircle2 className="h-4 w-4" />
              {status}
            </p>
          )}

          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
          >
            <Plus className="h-4 w-4" />
            {saving ? 'Saving...' : 'Save Topic'}
          </button>
        </form>

        <div className="lg:col-span-7 space-y-4">
          {topics.map((t) => (
            <div key={t.name} className="rounded-xl border border-slate-200 bg-white p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
                <div>
                  <h3 className="text-lg font-bold text-slate-900">{t.name}</h3>
                  <span className="text-xs text-slate-500">
                    {t.is_default ? 'Built-in course topic' : 'Custom topic'} · {t.snippets.length} sentences
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleEditExisting(t)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                  >
                    Edit sentences
                  </button>
                  {!t.is_default && (
                    <button
                      type="button"
                      onClick={() => handleDelete(t.name)}
                      className="rounded-lg border border-rose-200 bg-white p-1.5 text-rose-700 hover:bg-rose-50"
                      aria-label={`Delete ${t.name}`}
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>
              </div>
              <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
                {t.snippets.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
