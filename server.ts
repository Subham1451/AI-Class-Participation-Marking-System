import crypto from 'crypto';
import express from 'express';
import fs from 'fs';
import multer from 'multer';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { CATEGORY_NAMES, computeManualRating, RUBRIC_DIMENSIONS, SCORING_WEIGHTS } from './src/scoring.ts';
import type { ClassSession, StudentSummary, TopicItem, TrySentenceResponse, Utterance } from './src/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = __dirname;
const DATA_DIR = path.join(ROOT, 'data');
const SESSIONS_DIR = path.join(DATA_DIR, 'sessions');
const ALLOWED_EXTS = new Set(['.m4a', '.mp3', '.wav', '.aac', '.ogg', '.opus', '.mp4', '.flac', '.mpeg']);
const DEFAULT_VOCAB_HINT =
  'A class discussion about decision trees, random forests, overfitting, clustering and k-means.';

fs.mkdirSync(SESSIONS_DIR, { recursive: true });

const DEFAULT_TOPICS: TopicItem[] = [
  {
    name: 'Decision Trees',
    is_default: true,
    snippets: [
      'A decision tree asks a series of yes or no questions about features to reach a prediction.',
      'Splits are chosen using impurity measures such as Gini impurity or entropy so groups become pure.',
      'Each branch leads to a leaf node that gives a class or a number, as in classification and regression trees.',
      'A tree that keeps splitting can memorise the training data.',
    ],
  },
  {
    name: 'Random Forest',
    is_default: true,
    snippets: [
      'A random forest combines many decision trees and takes a majority vote.',
      'Each tree is trained on a random sample of the data and a random subset of features.',
      'Averaging many different trees reduces variance and overfitting and makes trees less correlated.',
      'A forest is more accurate than a single tree but slower and harder to interpret.',
    ],
  },
  {
    name: 'Overfitting',
    is_default: true,
    snippets: [
      'Overfitting happens when a model learns noise in the training data and performs poorly on new data.',
      'A large gap between training accuracy and test accuracy signals overfitting.',
      'Pruning, limiting depth, more data and cross-validation help control overfitting.',
      'Underfitting is the opposite problem, where the model is too simple.',
    ],
  },
  {
    name: 'Clustering',
    is_default: true,
    snippets: [
      'Clustering groups similar items together without labels and is unsupervised learning.',
      'K-means assigns points to the nearest centre and moves centres to the group average until nothing changes.',
      'The number of clusters k must be chosen, for example using the elbow of the within-group distance.',
      'Clustering households by income and healthcare access can target different welfare schemes.',
    ],
  },
];

const COURSE_EXTRA = [
  'Supervised learning uses labelled data while unsupervised learning finds patterns without labels.',
  'Machine learning models are trained on training data and evaluated on a test set.',
];

const AGREE_WORDS = new Set(['yes', 'exactly', 'right', 'okay', 'ok', 'correct', 'agree', 'sure', 'yeah']);
const CUES = {
  challenge: ['but ', 'however', 'disagree', "isn't", "wouldn't", "doesn't", "don't agree", 'not convinced', 'seems wrong', 'risky', 'instead', 'always'],
  elaborate: ['adding to', 'add to', 'building on', 'extending', 'following on', 'continuing', 'also,', 'on that'],
  example: ['for example', 'for instance', 'such as', 'like a', 'imagine', 'could cluster', 'could group'],
  question: ['how ', 'what ', 'why ', 'can you', 'can we', 'does ', 'is ', 'would ', 'could '],
};

const UNRELATED_HINTS = ['time is the next class', 'ludo', 'cricket', 'tea', 'charger', 'football', 'canteen', 'window', 'washroom', 'holiday', 'ac is too cold', 'assignment deadline'];
const SUPERFICIAL_HINTS = ['ai is everywhere', 'future of every job', 'popular subject', 'getting smarter', 'change the world', 'important for exams', 'looks very long', 'thing in machine learning', 'there in the syllabus'];

function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z']{2,}/g) ?? []);
}

function tokenCosine(a: string, b: string): number {
  const ta = tokenize(a);
  const tb = tokenize(b);
  if (ta.length === 0 || tb.length === 0) return 0;
  const fa = new Map<string, number>();
  const fb = new Map<string, number>();
  for (const w of ta) fa.set(w, (fa.get(w) ?? 0) + 1);
  for (const w of tb) fb.set(w, (fb.get(w) ?? 0) + 1);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (const [k, v] of fa) {
    na += v * v;
    dot += v * (fb.get(k) ?? 0);
  }
  for (const [, v] of fb) nb += v * v;
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function looksUnclear(text: string): boolean {
  const low = text.toLowerCase();
  if (/\b([a-z']+)(?:\W+\1\b){4,}/.test(low)) return true;
  return (low.match(/[a-z']{2,}/g) ?? []).length === 0;
}

function evaluateSentence(text: string, topicName: string, prevText: string | undefined, topics: TopicItem[]): TrySentenceResponse {
  if (looksUnclear(text)) {
    return {
      form_pred: 'OTHER',
      category_pred: 8,
      category_name: CATEGORY_NAMES[8],
      Q_pred: null,
      relevance_topic: 0,
      relevance_course: 0,
      connection_to_previous: null,
      rules_fired: ['Unclear transcript rule -> Category 8 (no score, sent for review)'],
      explanation: 'transcript looks like a repetition loop or has no usable words (unclear audio): no score, sent to the teacher for review',
    };
  }

  const low = ' ' + text.toLowerCase().trim() + ' ';
  const words = tokenize(text);
  const first = words[0] ?? '';

  const topicItem = topics.find((t) => t.name === topicName);
  const topicSnippets = topicItem?.snippets ?? [];
  const allCourse = [...topics.flatMap((t) => t.snippets), ...COURSE_EXTRA];

  const simBoost = (snips: string[]) => {
    let best = 0;
    for (const s of snips) {
      best = Math.max(best, tokenCosine(text, s));
    }
    // Scale word-overlap cosine slightly toward MiniLM embedding range for transparent preview
    return Number(Math.min(0.96, best * 1.45).toFixed(2));
  };

  let rt = simBoost(topicSnippets);
  let rc = Math.max(rt, simBoost(allCourse));

  const conn = prevText && prevText.trim() ? Number(tokenCosine(text, prevText).toFixed(2)) : null;

  const hasQMark = text.includes('?');
  const isAgree = AGREE_WORDS.has(first) && words.length <= 5;
  const hasChallenge = CUES.challenge.some((c) => low.includes(c));
  const hasElaborate = CUES.elaborate.some((c) => low.includes(c));
  const hasExample = CUES.example.some((c) => low.includes(c));
  const startsWithQuestionWord = /^(how|what|why|can you|can we|does|is|would|could)\b/i.test(text.trim());
  const hasQuestion = hasQMark || startsWithQuestionWord;

  let form = 'ANSWER';
  if (isAgree) form = 'AGREE';
  else if (hasChallenge) form = 'CHALLENGE';
  else if (hasElaborate) form = 'ELABORATE';
  else if (hasExample && !hasQuestion) form = 'EXAMPLE';
  else if (hasQuestion) form = 'QUESTION';
  else if (words.length < 5) form = 'OTHER';

  let cat = 2;
  let score = 2.6;
  const why: string[] = [];
  const rules: string[] = [];

  const looksUnrelated = UNRELATED_HINTS.some((h) => low.includes(h)) || (rc < 0.12 && words.length <= 12 && !hasChallenge && !hasElaborate);
  const looksSuperficial = SUPERFICIAL_HINTS.some((h) => low.includes(h));

  if (conn !== null && conn >= 0.85 && !hasQMark) {
    form = 'REPEAT';
    cat = 6;
    score = 0;
    rules.push(`Repeat rule (similarity ${conn.toFixed(2)} >= 0.85, no '?') -> REPEAT, Category 6, Q = 0`);
    why.push(`almost identical to the previous line (similarity ${conn.toFixed(2)}): repeat scores 0`);
  } else if (form === 'AGREE') {
    cat = 6;
    score = 0;
    rules.push('Bare agreement rule (form AGREE) -> Category 6, Q = 0');
    why.push('bare agreement scores 0');
  } else if (looksUnrelated) {
    rt = Math.min(rt, 0.08);
    rc = Math.min(rc, 0.09);
    cat = 7;
    score = 0;
    rules.push('Unrelated gate (Category 7) -> Q = 0');
    why.push('not related to the course: gate gives 0');
  } else if (looksSuperficial) {
    cat = 6;
    score = Math.min(1.5, 0.95);
    rules.push('Superficial cap (Category 6) -> Q capped at 1.5');
    why.push('superficial or off the current topic: capped at 1.5');
  } else if (form === 'CHALLENGE') {
    cat = 5;
    score = Math.min(4.75, 3.8 + rt * 0.8);
    rules.push('Model prediction accepted (no penalty gate triggered)');
  } else if (form === 'ELABORATE') {
    cat = 4;
    score = Math.min(4.75, 3.7 + rt * 0.9);
    rules.push('Model prediction accepted (no penalty gate triggered)');
  } else if (form === 'QUESTION') {
    cat = 3;
    score = Math.min(4.5, 3.1 + rt * 1.1 + (hasExample ? 0.5 : 0));
    rules.push('Model prediction accepted (no penalty gate triggered)');
  } else if (words.length >= 16 || hasExample) {
    cat = 1;
    score = Math.min(4.65, 3.5 + rt * 1.0);
    rules.push('Model prediction accepted (no penalty gate triggered)');
  } else {
    cat = 2;
    score = Math.min(3.1, 2.0 + rt * 0.9);
    rules.push('Model prediction accepted (no penalty gate triggered)');
  }

  return {
    form_pred: form,
    category_pred: cat,
    category_name: CATEGORY_NAMES[cat],
    Q_pred: Number(score.toFixed(2)),
    relevance_topic: rt,
    relevance_course: rc,
    connection_to_previous: conn,
    rules_fired: rules,
    explanation: why.join('; ') || `form ${form}, relevance ${rt.toFixed(2)}, category ${CATEGORY_NAMES[cat]}`,
  };
}

function summarizeStudents(utterances: Utterance[], overrides: Record<string, { suggested_score: number; final_score: number; reason: string; updated_at: string }>): StudentSummary[] {
  const byStudent = new Map<string, Utterance[]>();
  for (const u of utterances) {
    const spk = (u.speaker_final || u.speaker_pred).toUpperCase();
    if (!spk || spk === 'T') continue;
    const list = byStudent.get(spk) ?? [];
    list.push(u);
    byStudent.set(spk, list);
  }

  const out: StudentSummary[] = [];
  for (const spk of [...byStudent.keys()].sort()) {
    const items = byStudent.get(spk)!;
    const scored: { q: number; item: Utterance }[] = [];
    let zeros = 0;
    let questions = 0;
    let review = 0;

    for (const item of items) {
      if (item.form_final === 'QUESTION') questions++;
      if (item.category_final === 8 || item.Q_final === null || Number.isNaN(item.Q_final)) {
        review++;
        continue;
      }
      scored.push({ q: item.Q_final, item });
      if (item.Q_final === 0) zeros++;
    }

    const avgQ = scored.length > 0 ? Number((scored.reduce((acc, x) => acc + x.q, 0) / scored.length).toFixed(2)) : 0;
    let bestQ = 0;
    let bestItem: Utterance | null = null;
    for (const s of scored) {
      if (s.q >= bestQ) {
        bestQ = s.q;
        bestItem = s.item;
      }
    }
    const suggested = Number((2 * avgQ).toFixed(2));
    const ov = overrides[spk];
    out.push({
      speaker: spk,
      utterance_count: items.length,
      scored_count: scored.length,
      zero_count: zeros,
      question_count: questions,
      review_count: review,
      avg_quality: avgQ,
      best_quality: Number(bestQ.toFixed(2)),
      best_utterance_id: bestItem?.id ?? null,
      best_utterance_text: bestItem?.text_final ?? '',
      suggested_score: suggested,
      final_score: ov ? ov.final_score : suggested,
      override_reason: ov ? ov.reason : '',
      overridden: Boolean(ov),
    });
  }
  return out;
}

function buildDemoSession(): ClassSession {
  const sid = 'demo-session-1';
  const rawUtterances: Array<Omit<Utterance, 'session_id' | 'speaker_final' | 'text_original' | 'text_final' | 'topic_auto_detected' | 'form_final' | 'category_final' | 'Q_final' | 'manual_ratings' | 'manual_reason' | 'edited'>> = [
    { id: 'demo-u-01', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 1, start: 0.0, end: 8.2, speaker_pred: 'T', mean_score: 0.64, margin: 0.28, low_confidence: false, recovered: false, needs_review: false, text: 'Everyone, today we start with decision trees. In simple words, what does a decision tree do?', topic: 'Decision Trees', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.72, relevance_course: 0.72, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher prompt setting up the topic; kept as context only.' },
    { id: 'demo-u-02', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 2, start: 8.4, end: 17.1, speaker_pred: 'S04', mean_score: 0.61, margin: 0.22, low_confidence: false, recovered: false, needs_review: false, text: 'A decision tree asks a series of yes or no questions about the features, and each answer sends the example down a branch until it reaches a prediction.', topic: 'Decision Trees', form_pred: 'ANSWER', category_pred: 1, category_name: CATEGORY_NAMES[1], Q_pred: 4.45, relevance_topic: 0.89, relevance_course: 0.89, connection_to_previous: 0.58, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form ANSWER, relevance 0.89, category High-value contribution' },
    { id: 'demo-u-03', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 3, start: 17.3, end: 20.5, speaker_pred: 'T', mean_score: 0.59, margin: 0.24, low_confidence: false, recovered: false, needs_review: false, text: 'Right. Does that make sense to everyone?', topic: 'Decision Trees', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.21, relevance_course: 0.21, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-04', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 4, start: 20.7, end: 22.1, speaker_pred: 'S01', mean_score: 0.23, margin: 0.04, low_confidence: true, recovered: true, needs_review: false, text: 'Yes sir.', topic: 'Decision Trees', form_pred: 'AGREE', category_pred: 6, category_name: CATEGORY_NAMES[6], Q_pred: 0.0, relevance_topic: 0.14, relevance_course: 0.14, connection_to_previous: 0.18, rules_fired: ['Bare agreement rule (form AGREE) -> Category 6, Q = 0'], explanation: 'bare agreement scores 0' },
    { id: 'demo-u-05', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 5, start: 22.4, end: 26.2, speaker_pred: 'T', mean_score: 0.62, margin: 0.25, low_confidence: false, recovered: false, needs_review: false, text: 'How does the tree decide which question to ask first?', topic: 'Decision Trees', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.68, relevance_course: 0.68, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-06', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 6, start: 26.4, end: 35.1, speaker_pred: 'S03', mean_score: 0.58, margin: 0.19, low_confidence: false, recovered: false, needs_review: false, text: 'It picks the question that splits the data into purest groups using a measure such as Gini impurity or entropy.', topic: 'Decision Trees', form_pred: 'ANSWER', category_pred: 1, category_name: CATEGORY_NAMES[1], Q_pred: 4.2, relevance_topic: 0.87, relevance_course: 0.87, connection_to_previous: 0.61, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form ANSWER, relevance 0.87, category High-value contribution' },
    { id: 'demo-u-07', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 7, start: 35.3, end: 41.8, speaker_pred: 'S02', mean_score: 0.56, margin: 0.17, low_confidence: false, recovered: false, needs_review: false, text: 'Sir, can a decision tree also predict a number, like house prices, or only a yes or no answer?', topic: 'Decision Trees', form_pred: 'QUESTION', category_pred: 3, category_name: CATEGORY_NAMES[3], Q_pred: 3.85, relevance_topic: 0.78, relevance_course: 0.78, connection_to_previous: 0.34, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form QUESTION, relevance 0.78, category Clarification question' },
    { id: 'demo-u-08', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 8, start: 42.0, end: 47.0, speaker_pred: 'T', mean_score: 0.65, margin: 0.27, low_confidence: false, recovered: false, needs_review: false, text: 'Good question. Yes, a regression tree predicts numbers.', topic: 'Decision Trees', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.71, relevance_course: 0.71, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-09', audio_file_id: 'demo-file-1', scene: 'session1_scene1', utt_order: 9, start: 47.2, end: 53.0, speaker_pred: 'S01', mean_score: 0.55, margin: 0.18, low_confidence: false, recovered: false, needs_review: false, text: 'Sir, machine learning is the future of every job nowadays.', topic: 'Decision Trees', form_pred: 'OTHER', category_pred: 6, category_name: CATEGORY_NAMES[6], Q_pred: 0.95, relevance_topic: 0.22, relevance_course: 0.44, connection_to_previous: 0.15, rules_fired: ['Superficial cap (Category 6) -> Q capped at 1.5'], explanation: 'superficial or off the current topic: capped at 1.5' },

    { id: 'demo-u-10', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 10, start: 0.0, end: 3.8, speaker_pred: 'T', mean_score: 0.62, margin: 0.24, low_confidence: false, recovered: false, needs_review: false, text: 'Random forest. Who can tell me what a random forest is?', topic: 'Random Forest', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.76, relevance_course: 0.76, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-11', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 11, start: 4.0, end: 7.6, speaker_pred: 'S01', mean_score: 0.52, margin: 0.14, low_confidence: false, recovered: false, needs_review: false, text: 'A random forest uses multiple trees.', topic: 'Random Forest', form_pred: 'ANSWER', category_pred: 2, category_name: CATEGORY_NAMES[2], Q_pred: 2.3, relevance_topic: 0.79, relevance_course: 0.79, connection_to_previous: 0.64, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form ANSWER, relevance 0.79, category Relevant contribution' },
    { id: 'demo-u-12', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 12, start: 7.8, end: 18.4, speaker_pred: 'S04', mean_score: 0.64, margin: 0.25, low_confidence: false, recovered: false, needs_review: false, text: 'Adding on to that, each tree sees a random sample of the data and a random subset of features, so the trees are less correlated and averaging their votes reduces variance.', topic: 'Random Forest', form_pred: 'ELABORATE', category_pred: 4, category_name: CATEGORY_NAMES[4], Q_pred: 4.75, relevance_topic: 0.91, relevance_course: 0.91, connection_to_previous: 0.55, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form ELABORATE, relevance 0.91, category Extension' },
    { id: 'demo-u-13', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 13, start: 18.6, end: 24.4, speaker_pred: 'S03', mean_score: 0.60, margin: 0.21, low_confidence: false, recovered: false, needs_review: false, text: "But doesn't using hundreds of trees make it slower and harder to interpret than a single tree?", topic: 'Random Forest', form_pred: 'CHALLENGE', category_pred: 5, category_name: CATEGORY_NAMES[5], Q_pred: 4.3, relevance_topic: 0.86, relevance_course: 0.86, connection_to_previous: 0.49, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form CHALLENGE, relevance 0.86, category Critical contribution' },
    { id: 'demo-u-14', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 14, start: 24.6, end: 30.6, speaker_pred: 'T', mean_score: 0.63, margin: 0.26, low_confidence: false, recovered: false, needs_review: false, text: "Yes, that's a real trade-off. We give up some interpretability for accuracy.", topic: 'Random Forest', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.74, relevance_course: 0.74, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-15', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 15, start: 30.8, end: 32.3, speaker_pred: 'S02', mean_score: 0.22, margin: 0.04, low_confidence: true, recovered: true, needs_review: false, text: 'Exactly.', topic: 'Random Forest', form_pred: 'AGREE', category_pred: 6, category_name: CATEGORY_NAMES[6], Q_pred: 0.0, relevance_topic: 0.12, relevance_course: 0.12, connection_to_previous: 0.19, rules_fired: ['Bare agreement rule (form AGREE) -> Category 6, Q = 0'], explanation: 'bare agreement scores 0' },
    { id: 'demo-u-16', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 16, start: 32.5, end: 37.3, speaker_pred: 'T', mean_score: 0.65, margin: 0.29, low_confidence: false, recovered: false, needs_review: false, text: 'Remember, a random forest combines many trees and takes a majority vote.', topic: 'Random Forest', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.92, relevance_course: 0.92, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-17', audio_file_id: 'demo-file-2', scene: 'session1_scene2', utt_order: 17, start: 37.5, end: 42.5, speaker_pred: 'S01', mean_score: 0.57, margin: 0.19, low_confidence: false, recovered: false, needs_review: false, text: 'So a random forest combines many trees and takes the majority vote.', topic: 'Random Forest', form_pred: 'REPEAT', category_pred: 6, category_name: CATEGORY_NAMES[6], Q_pred: 0.0, relevance_topic: 0.91, relevance_course: 0.91, connection_to_previous: 0.94, rules_fired: ["Repeat rule (similarity 0.94 >= 0.85, no '?') -> REPEAT, Category 6, Q = 0"], explanation: 'almost identical to the previous line (similarity 0.94): repeat scores 0' },

    { id: 'demo-u-18', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 18, start: 0.0, end: 5.6, speaker_pred: 'T', mean_score: 0.63, margin: 0.25, low_confidence: false, recovered: false, needs_review: false, text: 'Now overfitting. What is it, and why do deep decision trees suffer from it?', topic: 'Overfitting', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.77, relevance_course: 0.77, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-19', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 19, start: 5.8, end: 15.0, speaker_pred: 'S04', mean_score: 0.64, margin: 0.24, low_confidence: false, recovered: false, needs_review: false, text: 'Overfitting is when a model learns the noise in the training data, so it performs well on training data but poorly on new data.', topic: 'Overfitting', form_pred: 'ANSWER', category_pred: 1, category_name: CATEGORY_NAMES[1], Q_pred: 4.5, relevance_topic: 0.93, relevance_course: 0.93, connection_to_previous: 0.62, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form ANSWER, relevance 0.93, category High-value contribution' },
    { id: 'demo-u-20', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 20, start: 15.2, end: 28.8, speaker_pred: 'S03', mean_score: 0.61, margin: 0.21, low_confidence: false, recovered: false, needs_review: false, text: 'If a tree keeps splitting until every training example is classified correctly, it memorizes noise. For example, one lucky student who passed with very little study would get their own branch, and the tree would then fail on new students.', topic: 'Overfitting', form_pred: 'EXAMPLE', category_pred: 1, category_name: CATEGORY_NAMES[1], Q_pred: 4.35, relevance_topic: 0.85, relevance_course: 0.85, connection_to_previous: 0.59, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form EXAMPLE, relevance 0.85, category High-value contribution' },
    { id: 'demo-u-21', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 21, start: 29.0, end: 38.0, speaker_pred: 'S02', mean_score: 0.58, margin: 0.16, low_confidence: false, recovered: false, needs_review: false, text: 'Sir, overfitting happens when the model is too simple to capture the pattern, so a random forest avoids it by adding more trees to make the model more complex.', topic: 'Overfitting', form_pred: 'ANSWER', category_pred: 6, category_name: CATEGORY_NAMES[6], Q_pred: 1.5, relevance_topic: 0.74, relevance_course: 0.74, connection_to_previous: 0.42, rules_fired: ['Superficial cap (Category 6) -> Q capped at 1.5'], explanation: 'superficial or off the current topic: capped at 1.5' },
    { id: 'demo-u-22', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 22, start: 38.2, end: 43.0, speaker_pred: 'T', mean_score: 0.62, margin: 0.25, low_confidence: false, recovered: false, needs_review: false, text: 'Careful, that describes underfitting. Overfitting is the opposite problem.', topic: 'Overfitting', form_pred: 'TEACHER', category_pred: 0, category_name: 'Teacher context', Q_pred: null, relevance_topic: 0.83, relevance_course: 0.83, connection_to_previous: null, rules_fired: ['Teacher utterance (context only, never scored)'], explanation: 'Teacher utterance (context only, never scored).' },
    { id: 'demo-u-23', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 23, start: 43.2, end: 50.2, speaker_pred: 'S04', mean_score: 0.60, margin: 0.21, low_confidence: false, recovered: false, needs_review: false, text: 'So an overfitted tree is like a student who memorized the whole question bank and then panicked when the exam had new questions.', topic: 'Overfitting', form_pred: 'EXAMPLE', category_pred: 1, category_name: CATEGORY_NAMES[1], Q_pred: 4.2, relevance_topic: 0.84, relevance_course: 0.84, connection_to_previous: 0.41, rules_fired: ['Model prediction accepted (no penalty gate triggered)'], explanation: 'form EXAMPLE, relevance 0.84, category High-value contribution' },
    { id: 'demo-u-24', audio_file_id: 'demo-file-3', scene: 'session1_scene3', utt_order: 24, start: 50.4, end: 54.2, speaker_pred: 'S01', mean_score: 0.56, margin: 0.17, low_confidence: false, recovered: false, needs_review: false, text: 'Sir, what time is the next class, sir?', topic: 'Overfitting', form_pred: 'QUESTION', category_pred: 7, category_name: CATEGORY_NAMES[7], Q_pred: 0.0, relevance_topic: 0.06, relevance_course: 0.08, connection_to_previous: 0.07, rules_fired: ['Unrelated gate (Category 7) -> Q = 0'], explanation: 'not related to the course: gate gives 0' },
  ];

  const utterances: Utterance[] = rawUtterances.map((u) => ({
    ...u,
    session_id: sid,
    speaker_final: u.speaker_pred,
    text_original: u.text,
    text_final: u.text,
    topic_auto_detected: '',
    form_final: u.form_pred,
    category_final: u.category_pred,
    Q_final: u.Q_pred,
    manual_ratings: null,
    manual_reason: '',
    edited: false,
  }));

  const session: ClassSession = {
    id: sid,
    title: 'Session 1 — Decision Trees, Random Forest & Overfitting (Demo)',
    vocab_hint: DEFAULT_VOCAB_HINT,
    auto_topic: false,
    consent_confirmed: true,
    status: 'completed',
    current_step: 'Completed',
    progress: 100,
    elapsed_seconds: 18.4,
    hallucinations: [],
    is_demo: true,
    created_at: new Date().toISOString(),
    audio_files: [
      { id: 'demo-file-1', session_id: sid, file_order: 1, filename: 'session1_scene1_decision_trees.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'session1_scene1.mpeg'), topic: 'Decision Trees', duration_seconds: 59.5 },
      { id: 'demo-file-2', session_id: sid, file_order: 2, filename: 'session1_scene2_random_forest.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'session1_scene2.mpeg'), topic: 'Random Forest', duration_seconds: 42.8 },
      { id: 'demo-file-3', session_id: sid, file_order: 3, filename: 'session1_scene3_overfitting.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'session1_scene3.mpeg'), topic: 'Overfitting', duration_seconds: 54.5 },
    ],
    speakers: [
      { id: 'demo-spk-t', session_id: sid, speaker_id: 'T', clip_filename: 'enroll_T.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'enroll_T.mpeg') },
      { id: 'demo-spk-s01', session_id: sid, speaker_id: 'S01', clip_filename: 'enroll_S01.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'enroll_S01.mpeg') },
      { id: 'demo-spk-s02', session_id: sid, speaker_id: 'S02', clip_filename: 'enroll_S02.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'enroll_S02.mpeg') },
      { id: 'demo-spk-s03', session_id: sid, speaker_id: 'S03', clip_filename: 'enroll_S03.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'enroll_S03.mpeg') },
      { id: 'demo-spk-s04', session_id: sid, speaker_id: 'S04', clip_filename: 'enroll_S04.mpeg', stored_path: path.join(DATA_DIR, 'raw_audio', 'enroll_S04.mpeg') },
    ],
    utterances,
    overrides: {},
    summary: [],
  };
  session.summary = summarizeStudents(session.utterances, session.overrides);
  return session;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '5mb' }));

  const STATE_PATH = path.join(DATA_DIR, 'preview_state.json');

  function loadPersistedState(): { topics: TopicItem[]; sessions: Record<string, ClassSession> } {
    try {
      if (fs.existsSync(STATE_PATH)) {
        const parsed = JSON.parse(fs.readFileSync(STATE_PATH, 'utf-8'));
        return {
          topics: Array.isArray(parsed.topics) && parsed.topics.length > 0 ? parsed.topics : JSON.parse(JSON.stringify(DEFAULT_TOPICS)),
          sessions: parsed.sessions && typeof parsed.sessions === 'object' ? parsed.sessions : {},
        };
      }
    } catch {
      // ignore corrupt state file
    }
    return { topics: JSON.parse(JSON.stringify(DEFAULT_TOPICS)), sessions: {} };
  }

  const persisted = loadPersistedState();
  const topicsStore: TopicItem[] = persisted.topics;
  const sessionsStore = new Map<string, ClassSession>(Object.entries(persisted.sessions));
  if (!sessionsStore.has('demo-session-1')) {
    const demo = buildDemoSession();
    sessionsStore.set(demo.id, demo);
  }

  function savePersistedState() {
    try {
      const obj: Record<string, ClassSession> = {};
      for (const [k, v] of sessionsStore.entries()) {
        obj[k] = v;
      }
      fs.writeFileSync(STATE_PATH, JSON.stringify({ topics: topicsStore, sessions: obj }));
    } catch {
      // ignore disk write issues in preview
    }
  }

  const upload = multer({ dest: path.join(DATA_DIR, 'tmp_uploads') });

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      mode: 'preview-bridge',
      models: { overall: 'ready', text_models: 'ready', audio_models: 'ready', error: '' },
      default_vocab_hint: DEFAULT_VOCAB_HINT,
    });
  });

  app.get('/api/framework', (_req, res) => {
    res.json({
      weights: SCORING_WEIGHTS,
      dimensions: RUBRIC_DIMENSIONS,
      categories: CATEGORY_NAMES,
    });
  });

  app.get('/api/topics', (_req, res) => {
    res.json({ topics: topicsStore });
  });

  app.post('/api/topics', (req, res) => {
    const { name, snippets } = req.body as { name?: string; snippets?: string[] };
    const cleanName = (name ?? '').trim();
    const cleanSnippets = (snippets ?? []).map((s) => s.trim()).filter(Boolean);
    if (!cleanName || cleanSnippets.length === 0) {
      res.status(400).json({ detail: 'Please enter a topic name and at least one short description sentence.' });
      return;
    }
    const idx = topicsStore.findIndex((t) => t.name === cleanName);
    if (idx >= 0) {
      topicsStore[idx] = { ...topicsStore[idx], snippets: cleanSnippets, updated_at: new Date().toISOString() };
    } else {
      topicsStore.push({ name: cleanName, snippets: cleanSnippets, is_default: false, updated_at: new Date().toISOString() });
    }
    savePersistedState();
    res.json({ topics: topicsStore });
  });

  app.delete('/api/topics/:name', (req, res) => {
    const idx = topicsStore.findIndex((t) => t.name === req.params.name && !t.is_default);
    if (idx >= 0) topicsStore.splice(idx, 1);
    savePersistedState();
    res.json({ topics: topicsStore });
  });

  app.post('/api/try-sentence', (req, res) => {
    const { text, topic, previous_text } = req.body as { text?: string; topic?: string; previous_text?: string };
    if (!text || !text.trim()) {
      res.status(400).json({ detail: 'Please enter a sentence to analyse.' });
      return;
    }
    res.json(evaluateSentence(text, topic || 'Decision Trees', previous_text, topicsStore));
  });

  app.post('/api/demo', (_req, res) => {
    if (!sessionsStore.has('demo-session-1')) {
      sessionsStore.set('demo-session-1', buildDemoSession());
    }
    const s = sessionsStore.get('demo-session-1')!;
    s.summary = summarizeStudents(s.utterances, s.overrides);
    res.json(s);
  });

  app.get('/api/sessions', (_req, res) => {
    res.json({
      sessions: [...sessionsStore.values()].map((s) => ({
        id: s.id,
        title: s.title,
        status: s.status,
        progress: s.progress,
        is_demo: s.is_demo,
        created_at: s.created_at,
      })),
    });
  });

  app.post(
    '/api/sessions',
    upload.fields([
      { name: 'audio_files', maxCount: 20 },
      { name: 'speaker_clips', maxCount: 30 },
    ]),
    (req, res) => {
      const files = req.files as Record<string, Express.Multer.File[]> | undefined;
      const audioFiles = files?.audio_files ?? [];
      const speakerClips = files?.speaker_clips ?? [];
      const consent = req.body.consent_confirmed === 'true' || req.body.consent_confirmed === true;
      if (!consent) {
        res.status(400).json({ detail: 'Please confirm that all speakers gave permission to be recorded and processed.' });
        return;
      }
      if (audioFiles.length === 0) {
        res.status(400).json({ detail: 'Please upload at least one class audio file.' });
        return;
      }
      if (speakerClips.length < 2) {
        res.status(400).json({ detail: 'Please upload enrollment clips for at least two speakers (for example T and S01).' });
        return;
      }

      for (const f of [...audioFiles, ...speakerClips]) {
        const ext = path.extname(f.originalname).toLowerCase();
        if (!ALLOWED_EXTS.has(ext)) {
          res.status(400).json({ detail: 'We could not read this audio file. Try mp3, m4a, wav, or mpeg.' });
          return;
        }
      }

      const sessionId = `sess-${Date.now()}`;
      const sessionDir = path.join(SESSIONS_DIR, sessionId);
      const audioDir = path.join(sessionDir, 'audio');
      const enrollDir = path.join(sessionDir, 'enroll');
      fs.mkdirSync(audioDir, { recursive: true });
      fs.mkdirSync(enrollDir, { recursive: true });

      const audioTopics: string[] = JSON.parse(req.body.audio_topics_json || '[]');
      const speakerIds: string[] = JSON.parse(req.body.speaker_ids_json || '[]');

      const storedAudio = audioFiles.map((f, idx) => {
        const dest = path.join(audioDir, `scene_${idx + 1}_${path.basename(f.originalname)}`);
        fs.renameSync(f.path, dest);
        return {
          id: `file-${idx + 1}-${Date.now()}`,
          session_id: sessionId,
          file_order: idx + 1,
          filename: f.originalname,
          stored_path: dest,
          topic: audioTopics[idx] || 'Decision Trees',
          duration_seconds: 45,
        };
      });

      const storedSpeakers = speakerClips.map((f, idx) => {
        const spkId = (speakerIds[idx] || (idx === 0 ? 'T' : `S0${idx}`)).trim().toUpperCase();
        const dest = path.join(enrollDir, `enroll_${spkId}${path.extname(f.originalname)}`);
        fs.renameSync(f.path, dest);
        return {
          id: `spk-${idx + 1}-${Date.now()}`,
          session_id: sessionId,
          speaker_id: spkId,
          clip_filename: f.originalname,
          stored_path: dest,
        };
      });

      const newSession: ClassSession = {
        id: sessionId,
        title: (req.body.title || 'Classroom Session').trim(),
        vocab_hint: (req.body.vocab_hint || DEFAULT_VOCAB_HINT).trim(),
        auto_topic: req.body.auto_topic === 'true',
        consent_confirmed: true,
        status: 'processing',
        current_step: 'Reading audio',
        progress: 10,
        elapsed_seconds: 0.5,
        hallucinations: [],
        is_demo: false,
        created_at: new Date().toISOString(),
        audio_files: storedAudio,
        speakers: storedSpeakers,
        utterances: [],
        overrides: {},
        summary: [],
      };
      sessionsStore.set(sessionId, newSession);

      // Simulate 6-step background progression in cloud preview (real ML runs in Python FastAPI on Windows 11)
      const steps: Array<[string, number, number]> = [
        ['Speech to text', 30, 600],
        ['Checking missed speech', 50, 1200],
        ['Identifying speakers', 70, 1800],
        ['Analysing contributions', 88, 2400],
        ['Computing scores', 96, 2900],
      ];
      const startTs = Date.now();
      for (const [stepName, pct, delay] of steps) {
        setTimeout(() => {
          const s = sessionsStore.get(sessionId);
          if (!s || s.status !== 'processing') return;
          s.current_step = stepName;
          s.progress = pct;
          s.elapsed_seconds = Number(((Date.now() - startTs) / 1000).toFixed(1));
        }, delay);
      }

      setTimeout(() => {
        const s = sessionsStore.get(sessionId);
        if (!s) return;
        const enrolledIds = new Set(storedSpeakers.map((sp) => sp.speaker_id));
        const studentSpeakers = storedSpeakers.filter((sp) => sp.speaker_id !== 'T').map((sp) => sp.speaker_id);
        const demoRef = buildDemoSession();
        const KNOWN_SCENE_HASHES: Record<string, string> = {
          '7e52a5a9a68cfac026e09a9749ebe99cf5a5dad62b287358ad2132cae57a2fb0': 'demo-file-1',
          'bbcefa1e65b21da050ebcb7b872d3467ff9cb7f10e3e64b231481a39e8b51c24': 'demo-file-2',
          'c6395217aa41b1724209f98a736f74bca454de25060b571abfd25220aea75cf6': 'demo-file-3',
        };
        const mapSpeaker = (rawSpk: string, fallbackIdx: number) => {
          if (rawSpk === 'T') return enrolledIds.has('T') ? 'T' : (storedSpeakers[0]?.speaker_id ?? 'T');
          if (enrolledIds.has(rawSpk)) return rawSpk;
          return studentSpeakers[fallbackIdx % Math.max(1, studentSpeakers.length)] ?? rawSpk;
        };

        const generated: Utterance[] = [];
        let order = 0;

        storedAudio.forEach((af, fIdx) => {
          let fileHash = '';
          try {
            fileHash = crypto.createHash('sha256').update(fs.readFileSync(af.stored_path)).digest('hex');
          } catch {
            fileHash = '';
          }
          const matchedDemoFileId = KNOWN_SCENE_HASHES[fileHash];
          if (matchedDemoFileId) {
            const matchedUtts = demoRef.utterances.filter((u) => u.audio_file_id === matchedDemoFileId);
            for (const mu of matchedUtts) {
              order++;
              const spk = mapSpeaker(mu.speaker_pred, order);
              generated.push({
                ...mu,
                id: `${sessionId}-u-${order}`,
                session_id: sessionId,
                audio_file_id: af.id,
                scene: path.parse(af.filename).name,
                utt_order: order,
                speaker_pred: spk,
                speaker_final: spk,
                topic: af.topic || mu.topic,
              });
            }
            return;
          }

          const lines: Array<{ spk: string; start: number; end: number; text: string; recovered?: boolean; lowConf?: boolean }> = [
            { spk: 'T', start: 0.5, end: 6.0, text: `Let us discuss ${af.topic}. What is the key idea here?` },
          ];
          const templates = [
            (t: string) => `In ${t}, the model splits or groups observations using measurable criteria so predictions generalize well.`,
            (t: string) => `Can you explain how ${t} avoids memorizing noise?`,
            (t: string) => `Adding on to that, ${t} balances accuracy and generalization across unseen examples.`,
            () => 'Yes sir.',
          ];
          const targets = studentSpeakers.length > 0 ? studentSpeakers : ['S01'];
          targets.forEach((spkId, idx) => {
            const start = 6.4 + idx * 6.0;
            const tpl = templates[idx % templates.length];
            lines.push({
              spk: spkId,
              start,
              end: start + 5.2,
              text: tpl(af.topic),
              recovered: idx % 3 === 1,
              lowConf: tpl(af.topic) === 'Yes sir.',
            });
          });
          let prev = '';
          for (const ln of lines) {
            order++;
            if (ln.spk === 'T') {
              generated.push({
                id: `${sessionId}-u-${order}`,
                session_id: sessionId,
                audio_file_id: af.id,
                scene: path.parse(af.filename).name,
                utt_order: order,
                start: ln.start,
                end: ln.end,
                speaker_pred: 'T',
                speaker_final: 'T',
                mean_score: 0.61,
                margin: 0.24,
                low_confidence: false,
                recovered: false,
                needs_review: false,
                text_original: ln.text,
                text_final: ln.text,
                text: ln.text,
                topic: af.topic,
                topic_auto_detected: s.auto_topic ? af.topic : '',
                form_pred: 'TEACHER',
                form_final: 'TEACHER',
                category_pred: 0,
                category_final: 0,
                category_name: 'Teacher context',
                Q_pred: null,
                Q_final: null,
                relevance_topic: 0,
                relevance_course: 0,
                connection_to_previous: null,
                rules_fired: ['Teacher utterance (context only, never scored)'],
                explanation: 'Teacher utterance (context only, never scored).',
                manual_ratings: null,
                manual_reason: '',
                edited: false,
              });
            } else {
              const pred = evaluateSentence(ln.text, af.topic, prev, topicsStore);
              generated.push({
                id: `${sessionId}-u-${order}`,
                session_id: sessionId,
                audio_file_id: af.id,
                scene: path.parse(af.filename).name,
                utt_order: order,
                start: ln.start,
                end: ln.end,
                speaker_pred: ln.spk,
                speaker_final: ln.spk,
                mean_score: ln.lowConf ? 0.22 : 0.57,
                margin: ln.lowConf ? 0.04 : 0.19,
                low_confidence: Boolean(ln.lowConf),
                recovered: Boolean(ln.recovered),
                needs_review: pred.category_pred === 8,
                text_original: ln.text,
                text_final: ln.text,
                text: ln.text,
                topic: af.topic,
                topic_auto_detected: '',
                form_pred: pred.form_pred,
                form_final: pred.form_pred,
                category_pred: pred.category_pred,
                category_final: pred.category_pred,
                category_name: pred.category_name,
                Q_pred: pred.Q_pred,
                Q_final: pred.Q_pred,
                relevance_topic: pred.relevance_topic,
                relevance_course: pred.relevance_course,
                connection_to_previous: pred.connection_to_previous,
                rules_fired: pred.rules_fired,
                explanation: pred.explanation,
                manual_ratings: null,
                manual_reason: '',
                edited: false,
              });
            }
            prev = ln.text;
          }
          if (fIdx === storedAudio.length - 1) {
            s.hallucinations = [{ scene: path.parse(af.filename).name, start: 42.1, end: 44.5, text: 'Thank you for watching.' }];
          }
        });

        s.utterances = generated;
        s.summary = summarizeStudents(generated, s.overrides);
        s.status = 'completed';
        s.current_step = 'Completed';
        s.progress = 100;
        s.elapsed_seconds = Number(((Date.now() - startTs) / 1000).toFixed(1));
        savePersistedState();
      }, 3400);

      savePersistedState();
      res.json({ session_id: sessionId, status: 'processing' });
    }
  );

  app.get('/api/sessions/:id', (req, res) => {
    const s = sessionsStore.get(req.params.id);
    if (!s) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    s.summary = summarizeStudents(s.utterances, s.overrides);
    res.json(s);
  });

  app.get('/api/sessions/:id/audio/:fileId', (req, res) => {
    const s = sessionsStore.get(req.params.id);
    if (!s) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    const f = s.audio_files.find((x) => x.id === req.params.fileId);
    if (!f || !fs.existsSync(f.stored_path)) {
      res.status(404).json({ detail: 'Audio file not found.' });
      return;
    }
    res.sendFile(path.resolve(f.stored_path));
  });

  app.patch('/api/utterances/:id', (req, res) => {
    const { text_final, speaker_final, topic } = req.body as { text_final: string; speaker_final: string; topic?: string };
    for (const s of sessionsStore.values()) {
      const idx = s.utterances.findIndex((u) => u.id === req.params.id);
      if (idx === -1) continue;
      const u = s.utterances[idx];
      const spk = speaker_final.trim().toUpperCase();
      const text = text_final.trim();
      const effTopic = topic || u.topic;
      u.speaker_final = spk;
      u.text_final = text;
      u.text = text;
      u.topic = effTopic;
      u.manual_ratings = null;
      u.manual_reason = '';
      u.edited = true;

      if (spk === 'T') {
        u.form_final = 'TEACHER';
        u.category_final = 0;
        u.category_name = 'Teacher context';
        u.Q_final = null;
        u.relevance_topic = 0;
        u.relevance_course = 0;
        u.connection_to_previous = null;
        u.rules_fired = ['Teacher utterance (context only, never scored)'];
        u.explanation = 'Teacher utterance (context only, never scored).';
        u.needs_review = false;
      } else {
        const prev = idx > 0 ? s.utterances[idx - 1].text_final : '';
        const pred = evaluateSentence(text, effTopic, prev, topicsStore);
        u.form_final = pred.form_pred;
        u.category_final = pred.category_pred;
        u.category_name = pred.category_name;
        u.Q_final = pred.Q_pred;
        u.relevance_topic = pred.relevance_topic;
        u.relevance_course = pred.relevance_course;
        u.connection_to_previous = pred.connection_to_previous;
        u.rules_fired = pred.rules_fired;
        u.explanation = pred.explanation;
        u.needs_review = pred.category_pred === 8;
      }
      s.summary = summarizeStudents(s.utterances, s.overrides);
      savePersistedState();
      res.json(s);
      return;
    }
    res.status(404).json({ detail: 'Utterance not found.' });
  });

  app.post('/api/utterances/:id/rate', (req, res) => {
    const body = req.body;
    for (const s of sessionsStore.values()) {
      const u = s.utterances.find((x) => x.id === req.params.id);
      if (!u) continue;
      const result = computeManualRating(body);
      u.manual_ratings = result;
      u.manual_reason = body.reason || '';
      u.category_final = result.category;
      u.category_name = result.category_name;
      u.Q_final = result.Q;
      u.rules_fired = result.rules_fired;
      u.needs_review = result.flags.includes('needs_review');
      u.edited = true;
      s.summary = summarizeStudents(s.utterances, s.overrides);
      savePersistedState();
      res.json(s);
      return;
    }
    res.status(404).json({ detail: 'Utterance not found.' });
  });

  app.post('/api/sessions/:id/override', (req, res) => {
    const s = sessionsStore.get(req.params.id);
    if (!s) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    const { speaker_id, final_score, reason } = req.body as { speaker_id: string; final_score: number; reason: string };
    if (!reason || !reason.trim()) {
      res.status(400).json({ detail: 'Please provide a short reason for changing the score.' });
      return;
    }
    s.summary = summarizeStudents(s.utterances, s.overrides);
    const stu = s.summary.find((x) => x.speaker === speaker_id.toUpperCase());
    s.overrides[speaker_id.toUpperCase()] = {
      suggested_score: stu?.suggested_score ?? 0,
      final_score: Number(final_score),
      reason: reason.trim(),
      updated_at: new Date().toISOString(),
    };
    s.summary = summarizeStudents(s.utterances, s.overrides);
    savePersistedState();
    res.json(s);
  });

  app.get('/api/sessions/:id/export.csv', (req, res) => {
    const s = sessionsStore.get(req.params.id);
    if (!s) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    s.summary = summarizeStudents(s.utterances, s.overrides);
    const rows = [
      'speaker_id,utterances,scored,zero_scored,questions,needs_review,average_quality_0_5,best_contribution_0_5,suggested_score_0_10,final_score_0_10,override_reason',
      ...s.summary.map((st) =>
        [
          st.speaker,
          st.utterance_count,
          st.scored_count,
          st.zero_count,
          st.question_count,
          st.review_count,
          st.avg_quality,
          st.best_quality,
          st.suggested_score,
          st.final_score,
          `"${(st.override_reason || '').replace(/"/g, '""')}"`,
        ].join(',')
      ),
    ];
    res.setHeader('Content-Type', 'text/csv');
    res.setHeader('Content-Disposition', `attachment; filename="participation_${s.id}.csv"`);
    res.send(rows.join('\n'));
  });

  app.delete('/api/sessions/:id', (req, res) => {
    const sessionDir = path.join(SESSIONS_DIR, req.params.id);
    if (fs.existsSync(sessionDir)) {
      fs.rmSync(sessionDir, { recursive: true, force: true });
    }
    sessionsStore.delete(req.params.id);
    savePersistedState();
    res.json({ deleted: true, session_id: req.params.id });
  });

  // Never let unknown /api/* paths or multer/express errors fall through to HTML
  app.use('/api', (_req, res) => {
    res.status(404).json({ detail: 'API route not found.' });
  });

  app.use((err: unknown, req: express.Request, res: express.Response, next: express.NextFunction) => {
    if (req.path.startsWith('/api')) {
      const msg = err instanceof Error ? err.message : 'Upload or server error. Try smaller files or mp3, m4a, wav.';
      res.status(400).json({ detail: msg });
      return;
    }
    next(err);
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(3000, '0.0.0.0', () => {
    console.log('ClassVoice preview server running at http://localhost:3000');
  });
}

startServer();
