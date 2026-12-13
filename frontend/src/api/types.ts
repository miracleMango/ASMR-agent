export type ThemeName = 'midnight' | 'lab';
export type StudyMode = 'full' | 'global_only' | 'placebo' | 'blind_ab';
export type FeedbackMode = 'full' | 'global_only' | 'placebo';
export type TagPolarity = 'negative' | 'positive';
export type FeedbackPolarity = 'negative' | 'positive' | 'mixed';
export type TrackType = 'whisper' | 'trigger' | 'ambience';

export interface TagConfig {
  id: string;
  label: string;
  polarity: TagPolarity;
}

export interface AppConfig {
  tags: TagConfig[];
  themes: ThemeName[];
  modes: Record<StudyMode, string>;
  tts_backend: string;
}

export interface RunSummary {
  score_id: string;
  latest_version: number;
  prompt: string;
  duration_s: number;
  created_at: string;
}

export interface TrackMeta {
  id: string;
  type: TrackType;
  label: string;
  audio_url: string;
}

export interface RadarFrame {
  t_s: number;
  track_id: string;
  event_id: string;
  azimuth_deg: number;
  distance_m: number;
  active: number;
}

export interface FeedbackRecord {
  feedback_id: string;
  score_id: string;
  version: number;
  mode: FeedbackMode;
  participant_id: string | null;
  t_start: number | null;
  t_end: number | null;
  tags: string[];
  polarity: FeedbackPolarity;
  comment: string;
  overall_rating: number | null;
  created_at: string;
}

export interface ProposedEdit {
  op: string;
  args: Record<string, unknown>;
  target_track_id: string | null;
  target_event_id: string | null;
  confidence: number;
  rationale: string;
}

export interface EditRecord {
  from_version?: number;
  to_version: number;
  op: string;
  actor?: string;
  reason?: string;
  created_at?: string;
  args?: {
    feedback_id?: string;
    engine?: string;
    edits?: ProposedEdit[];
    summary?: string;
  };
}

export interface ScoreMeta {
  id: string;
  prompt: string;
  duration_s: number;
  version: number;
  seed?: number;
  language?: string;
}

export interface VersionMetadata {
  score: {
    meta: ScoreMeta;
    tracks: Array<{
      id: string;
      type: TrackType;
      label?: string;
      events?: Array<{ id: string; start_s: number; end_s: number }>;
    }>;
  };
  tracks: TrackMeta[];
  param_timeline: RadarFrame[];
  radar_step_s: number;
  audio_url: string;
  audio: {
    mp3: string;
    wav: string;
  };
  feedback: FeedbackRecord[];
  edits: EditRecord[];
}

export interface JobStatus {
  job_id: string;
  status: 'queued' | 'planning' | 'rendering' | 'done' | 'error';
  message: string;
  score_id?: string;
  version?: number;
  summary?: string;
}

export interface SubmitFeedbackPayload {
  mode: FeedbackMode;
  participant_id: string | null;
  t_start: number | null;
  t_end: number | null;
  tags: string[];
  polarity?: FeedbackPolarity;
  comment: string;
  overall_rating: number | null;
}

export interface SubmitFeedbackResponse {
  feedback_id: string;
  job_id?: string;
  score_id?: string;
  version?: number;
  summary?: string;
}

export type TelemetryEventType =
  | 'play'
  | 'pause'
  | 'seek'
  | 'region_select'
  | 'quick_mark'
  | 'tag_click'
  | 'submit_feedback'
  | 'version_switch'
  | 'ab_vote';

export interface TelemetryEvent {
  event_type: TelemetryEventType;
  t_audio_s: number;
  wall_ms: number;
  version: number;
  participant_id: string | null;
  payload: Record<string, unknown>;
}

export interface BlindABTrial {
  trial: number;
  audio: {
    A: string;
    B: string;
  };
}

export interface BlindABSession {
  session_id: string;
  trials: BlindABTrial[];
}
