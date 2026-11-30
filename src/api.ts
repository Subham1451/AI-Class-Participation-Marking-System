import type { ClassSession, ModelStatus, TopicItem, TrySentenceResponse } from './types';

async function handleJson<T>(res: Response): Promise<T> {
  const contentType = res.headers.get('content-type') || '';
  if (!res.ok) {
    let msg = 'Something went wrong. Please try again.';
    if (contentType.includes('application/json')) {
      try {
        const data = await res.json();
        if (data?.detail) msg = String(data.detail);
      } catch {
        // ignore parse failure
      }
    }
    throw new Error(msg);
  }
  if (!contentType.includes('application/json')) {
    throw new Error('The preview server is still waking up. Wait 2 seconds and try again.');
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<{
  ok: boolean;
  mode: string;
  models: ModelStatus;
  default_vocab_hint: string;
}> {
  const res = await fetch('/api/health');
  return handleJson(res);
}

export async function fetchTopics(): Promise<TopicItem[]> {
  const res = await fetch('/api/topics');
  const data = await handleJson<{ topics: TopicItem[] }>(res);
  return data.topics;
}

export async function saveTopic(name: string, snippets: string[]): Promise<TopicItem[]> {
  const res = await fetch('/api/topics', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, snippets }),
  });
  const data = await handleJson<{ topics: TopicItem[] }>(res);
  return data.topics;
}

export async function deleteCustomTopic(name: string): Promise<TopicItem[]> {
  const res = await fetch(`/api/topics/${encodeURIComponent(name)}`, { method: 'DELETE' });
  const data = await handleJson<{ topics: TopicItem[] }>(res);
  return data.topics;
}

export async function loadDemoSession(): Promise<ClassSession> {
  const res = await fetch('/api/demo', { method: 'POST' });
  return handleJson(res);
}

export async function createClassSession(formData: FormData): Promise<{ session_id: string; status: string }> {
  let res = await fetch('/api/sessions', {
    method: 'POST',
    body: formData,
  });
  if (!(res.headers.get('content-type') || '').includes('application/json')) {
    await new Promise((r) => setTimeout(r, 1500));
    res = await fetch('/api/sessions', {
      method: 'POST',
      body: formData,
    });
  }
  return handleJson(res);
}

export async function fetchSession(sessionId: string): Promise<ClassSession> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  return handleJson(res);
}

export async function editAndRescoreUtterance(
  utteranceId: string,
  payload: { text_final: string; speaker_final: string; topic?: string }
): Promise<ClassSession> {
  const res = await fetch(`/api/utterances/${encodeURIComponent(utteranceId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson(res);
}

export async function submitManualRating(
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
): Promise<ClassSession> {
  const res = await fetch(`/api/utterances/${encodeURIComponent(utteranceId)}/rate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson(res);
}

export async function overrideStudentScore(
  sessionId: string,
  payload: { speaker_id: string; final_score: number; reason: string }
): Promise<ClassSession> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/override`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson(res);
}

export async function deleteClassSession(sessionId: string): Promise<void> {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
  await handleJson(res);
}

export async function tryOneSentence(payload: {
  text: string;
  topic: string;
  previous_text?: string;
}): Promise<TrySentenceResponse> {
  const res = await fetch('/api/try-sentence', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson(res);
}
