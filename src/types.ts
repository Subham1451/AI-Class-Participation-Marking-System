export type ModelStatusValue = 'loading' | 'ready' | 'error';

export interface ModelStatus {
  overall: ModelStatusValue;
  text_models: ModelStatusValue;
  audio_models: ModelStatusValue;
  error?: string;
}

export interface TopicItem {
  name: string;
  snippets: string[];
  is_default: boolean;
  updated_at?: string;
}

export interface AudioFileItem {
  id: string;
  session_id: string;
  file_order: number;
  filename: string;
  stored_path: string;
  topic: string;
  duration_seconds: number;
}

export interface SpeakerItem {
  id: string;
  session_id: string;
  speaker_id: string;
  clip_filename: string;
  stored_path: string;
}

export interface ManualRatings {
  R: number;
  C: number;
  D: number;
  D_eff: number;
  CT: number;
  E: number;
  A: number;
  V: number;
  Q: number | null;
  category: number;
  category_name: string;
  flags: string[];
  rules_fired: string[];
}

export interface Utterance {
  id: string;
  session_id: string;
  audio_file_id: string;
  scene: string;
  utt_order: number;
  start: number;
  end: number;
  speaker_pred: string;
  speaker_final: string;
  mean_score: number;
  margin: number;
  low_confidence: boolean;
  recovered: boolean;
  needs_review: boolean;
  text_original: string;
  text_final: string;
  text: string;
  topic: string;
  topic_auto_detected: string;
  form_pred: string;
  form_final: string;
  category_pred: number;
  category_final: number;
  category_name: string;
  Q_pred: number | null;
  Q_final: number | null;
  relevance_topic: number;
  relevance_course: number;
  connection_to_previous: number | null;
  rules_fired: string[];
  explanation: string;
  manual_ratings: ManualRatings | null;
  manual_reason: string;
  edited: boolean;
}

export interface StudentSummary {
  speaker: string;
  utterance_count: number;
  scored_count: number;
  zero_count: number;
  question_count: number;
  review_count: number;
  avg_quality: number;
  best_quality: number;
  best_utterance_id: string | null;
  best_utterance_text: string;
  suggested_score: number;
  final_score: number;
  override_reason: string;
  overridden: boolean;
}

export interface HallucinationRemoved {
  scene: string;
  start: number;
  end: number;
  text: string;
}

export interface StudentOverride {
  suggested_score: number;
  final_score: number;
  reason: string;
  updated_at: string;
}

export interface ClassSession {
  id: string;
  title: string;
  vocab_hint: string;
  auto_topic: boolean;
  consent_confirmed: boolean;
  status: 'created' | 'processing' | 'completed' | 'error';
  current_step: string;
  progress: number;
  elapsed_seconds: number;
  error_message?: string;
  hallucinations: HallucinationRemoved[];
  is_demo: boolean;
  created_at: string;
  audio_files: AudioFileItem[];
  speakers: SpeakerItem[];
  utterances: Utterance[];
  overrides: Record<string, StudentOverride>;
  summary: StudentSummary[];
}

export interface TrySentenceResponse {
  form_pred: string;
  category_pred: number;
  category_name: string;
  Q_pred: number | null;
  relevance_topic: number;
  relevance_course: number;
  connection_to_previous: number | null;
  rules_fired: string[];
  explanation: string;
}

export interface RubricDimension {
  key: 'R' | 'C' | 'D' | 'CT' | 'E' | 'A';
  name: string;
  question: string;
  anchors: Record<number, string>;
}
