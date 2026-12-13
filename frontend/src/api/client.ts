import type {
  AppConfig,
  BlindABSession,
  JobStatus,
  RunSummary,
  SubmitFeedbackPayload,
  SubmitFeedbackResponse,
  TelemetryEvent,
  VersionMetadata,
} from './types';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `请求失败 (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof body.detail === 'string') {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        detail = body.detail[0].msg;
      }
    } catch {
      // ignore non-json error body
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export function fetchConfig(): Promise<AppConfig> {
  return request<AppConfig>('/api/config');
}

export function fetchRuns(): Promise<RunSummary[]> {
  return request<RunSummary[]>('/api/runs');
}

export function fetchVersionMetadata(scoreId: string, version: number): Promise<VersionMetadata> {
  return request<VersionMetadata>(`/api/runs/${encodeURIComponent(scoreId)}/versions/${version}`);
}

export function startGenerate(body: {
  prompt: string;
  duration_s?: number;
  seed?: number;
}): Promise<{ job_id: string }> {
  return request<{ job_id: string }>('/api/generate', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function fetchJob(jobId: string): Promise<JobStatus> {
  return request<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
}

export function submitFeedback(
  scoreId: string,
  version: number,
  payload: SubmitFeedbackPayload,
): Promise<SubmitFeedbackResponse> {
  return request<SubmitFeedbackResponse>(
    `/api/runs/${encodeURIComponent(scoreId)}/versions/${version}/feedback`,
    {
      method: 'POST',
      body: JSON.stringify(payload),
    },
  );
}

export function sendTelemetry(scoreId: string, events: TelemetryEvent[]): Promise<{ recorded: number }> {
  return request<{ recorded: number }>('/api/telemetry', {
    method: 'POST',
    body: JSON.stringify({ score_id: scoreId, events }),
    keepalive: true,
  });
}

export function fetchBlindSessions(): Promise<BlindABSession[]> {
  return request<BlindABSession[]>('/api/blind_ab/sessions');
}

export function fetchBlindSession(sessionId: string): Promise<BlindABSession> {
  return request<BlindABSession>(
    `/api/blind_ab/sessions?session_id=${encodeURIComponent(sessionId)}`,
  );
}

export function submitBlindVote(body: {
  session_id: string;
  trial: number;
  participant_id: string;
  choice: 'A' | 'B' | 'tie';
  reason: string;
}): Promise<{ recorded: boolean }> {
  return request<{ recorded: boolean }>('/api/blind_ab/vote', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}
