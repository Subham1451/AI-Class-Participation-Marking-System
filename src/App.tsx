import { useEffect, useState } from 'react';
import { CheckCircle2, HelpCircle, Loader2, AlertCircle } from 'lucide-react';
import { fetchHealth, fetchSession, fetchTopics, loadDemoSession } from './api';
import { HowDecidedModal } from './components/HowDecidedModal';
import { AboutPage } from './pages/AboutPage';
import { NewSessionPage } from './pages/NewSessionPage';
import { ProcessingPage } from './pages/ProcessingPage';
import { SummaryPage } from './pages/SummaryPage';
import { TopicsPage } from './pages/TopicsPage';
import { TranscriptPage } from './pages/TranscriptPage';
import { TrySentencePage } from './pages/TrySentencePage';
import type { ClassSession, ModelStatus, TopicItem } from './types';

type PageId = 'new' | 'processing' | 'transcript' | 'summary' | 'try' | 'topics' | 'about';

export default function App() {
  const [page, setPage] = useState<PageId>('new');
  const [topics, setTopics] = useState<TopicItem[]>([]);
  const [defaultVocabHint, setDefaultVocabHint] = useState(
    'A class discussion about decision trees, random forests, overfitting, clustering and k-means.'
  );
  const [modelStatus, setModelStatus] = useState<ModelStatus>({
    overall: 'loading',
    text_models: 'loading',
    audio_models: 'loading',
  });
  const [activeSession, setActiveSession] = useState<ClassSession | null>(null);
  const [serverMode, setServerMode] = useState<string>('');
  const [demoLoading, setDemoLoading] = useState(false);
  const [howOpen, setHowOpen] = useState(false);

  useEffect(() => {
    let mounted = true;
    const pollHealth = async () => {
      try {
        const h = await fetchHealth();
        if (!mounted) return;
        setModelStatus(h.models);
        setServerMode(h.mode || '');
        if (h.default_vocab_hint) setDefaultVocabHint(h.default_vocab_hint);
      } catch {
        // retry on next interval
      }
    };

    pollHealth();
    fetchTopics().then((t) => mounted && setTopics(t)).catch(() => {});

    const timer = setInterval(() => {
      if (modelStatus.overall === 'loading') {
        pollHealth();
      }
    }, 2500);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [modelStatus.overall]);

  const handleLoadDemo = async () => {
    setDemoLoading(true);
    try {
      const demo = await loadDemoSession();
      setActiveSession(demo);
      setPage('transcript');
    } finally {
      setDemoLoading(false);
    }
  };

  const handleSessionStarted = async (sessionId: string) => {
    const s = await fetchSession(sessionId);
    setActiveSession(s);
    setPage('processing');
  };

  const navItems: Array<{ id: PageId; label: string }> = [
    { id: 'new', label: 'New Session' },
    { id: 'transcript', label: 'Transcript' },
    { id: 'summary', label: 'Class Summary' },
    { id: 'try', label: 'Try Sentence' },
    { id: 'topics', label: 'Topics' },
    { id: 'about', label: 'About' },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* 3-Zone Top Bar */}
      <header className="no-print border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-8 px-4 py-3.5 sm:px-6">
          <button
            type="button"
            onClick={() => setPage('new')}
            className="text-xl font-extrabold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            ClassVoice
          </button>

          <nav className="flex flex-wrap items-center gap-5 text-sm font-semibold">
            {navItems.map((item) => {
              const active = page === item.id || (page === 'processing' && item.id === 'new');
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setPage(item.id)}
                  className={`whitespace-nowrap shrink-0 border-b-2 py-1 transition-colors ${
                    active
                      ? 'border-blue-700 text-blue-800'
                      : 'border-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handleLoadDemo}
              disabled={demoLoading}
              className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {demoLoading ? 'Loading Demo...' : 'Load Demo'}
            </button>
          </div>
        </div>
      </header>

      {/* Workspace Status Bar: Model status + Session context + "How was this decided?" */}
      <div className="no-print border-b border-slate-200 bg-slate-100/80">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-2.5 text-sm sm:px-6">
          <div className="flex flex-wrap items-center gap-4">
            <div className="inline-flex items-center gap-2 font-medium text-slate-800">
              {modelStatus.overall === 'ready' ? (
                <>
                  <CheckCircle2 className="h-4 w-4 text-emerald-700" />
                  <span>Models ready</span>
                </>
              ) : modelStatus.overall === 'error' ? (
                <>
                  <AlertCircle className="h-4 w-4 text-rose-700" />
                  <span>Model load issue: {modelStatus.error || 'Check setup'}</span>
                </>
              ) : (
                <>
                  <Loader2 className="h-4 w-4 animate-spin text-blue-700" />
                  <span>Loading models in background</span>
                </>
              )}
            </div>

            {activeSession && (
              <span className="text-slate-600">
                · Session: <strong className="text-slate-900">{activeSession.title}</strong>
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={() => setHowOpen(true)}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-blue-800 hover:underline whitespace-nowrap"
          >
            <HelpCircle className="h-4 w-4" />
            How was this decided?
          </button>
        </div>
      </div>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
        {page === 'new' && (
          <NewSessionPage
            topics={topics}
            defaultVocabHint={defaultVocabHint}
            onSessionStarted={handleSessionStarted}
            onLoadDemo={handleLoadDemo}
            demoLoading={demoLoading}
          />
        )}

        {page === 'processing' && activeSession && (
          <ProcessingPage
            session={activeSession}
            onSessionUpdate={setActiveSession}
            onComplete={() => setPage('transcript')}
            onBackToNew={() => setPage('new')}
          />
        )}

        {page === 'transcript' &&
          (activeSession ? (
            <TranscriptPage
              session={activeSession}
              topics={topics}
              isPreviewMode={serverMode === 'preview-bridge'}
              onSessionUpdate={setActiveSession}
              onGoSummary={() => setPage('summary')}
            />
          ) : (
            <EmptySessionState onNew={() => setPage('new')} onDemo={handleLoadDemo} />
          ))}

        {page === 'summary' &&
          (activeSession ? (
            <SummaryPage session={activeSession} onSessionUpdate={setActiveSession} />
          ) : (
            <EmptySessionState onNew={() => setPage('new')} onDemo={handleLoadDemo} />
          ))}

        {page === 'try' && <TrySentencePage topics={topics} />}

        {page === 'topics' && <TopicsPage topics={topics} onTopicsUpdated={setTopics} />}

        {page === 'about' && (
          <AboutPage
            activeSession={activeSession}
            onSessionDeleted={(id) => {
              if (activeSession?.id === id) {
                setActiveSession(null);
              }
            }}
          />
        )}
      </main>

      <HowDecidedModal open={howOpen} onClose={() => setHowOpen(false)} />
    </div>
  );
}

function EmptySessionState({ onNew, onDemo }: { onNew: () => void; onDemo: () => void }) {
  return (
    <div className="mx-auto max-w-xl rounded-xl border border-slate-200 bg-white p-8 text-center space-y-4">
      <h2 className="text-xl font-bold text-slate-900">No Class Session Loaded Yet</h2>
      <p className="text-sm text-slate-600">
        Upload a class recording in <strong>New Session</strong> or load the precomputed Session 1 demonstration to inspect transcripts, audio playback, and student scores.
      </p>
      <div className="flex flex-wrap justify-center gap-3 pt-2">
        <button
          type="button"
          onClick={onNew}
          className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 hover:bg-slate-50"
        >
          Start New Session
        </button>
        <button
          type="button"
          onClick={onDemo}
          className="rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800"
        >
          Load Session 1 Demo
        </button>
      </div>
    </div>
  );
}
