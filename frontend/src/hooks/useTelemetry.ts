import { useCallback, useEffect, useRef } from 'react';
import { sendTelemetry } from '../api/client';
import type { TelemetryEvent, TelemetryEventType } from '../api/types';

interface UseTelemetryOptions {
  scoreId: string | null;
  version: number | null;
  participantId: string | null;
}

export function useTelemetry({ scoreId, version, participantId }: UseTelemetryOptions) {
  const queueRef = useRef<Array<{ scoreId: string; event: TelemetryEvent }>>([]);
  const metaRef = useRef({ scoreId, version, participantId });

  useEffect(() => {
    metaRef.current = { scoreId, version, participantId };
  }, [scoreId, version, participantId]);

  const flush = useCallback(() => {
    const groups = new Map<string, TelemetryEvent[]>();
    for (const { scoreId, event } of queueRef.current.splice(0)) {
      const events = groups.get(scoreId) ?? [];
      events.push(event);
      groups.set(scoreId, events);
    }
    for (const [id, events] of groups) {
      void sendTelemetry(id, events).catch(() => {
        // A failed study upload must not interrupt playback or other scores.
      });
    }
  }, []);

  useEffect(() => {
    const timer = window.setInterval(flush, 3000);
    const onHide = () => {
      if (document.visibilityState === 'hidden') flush();
    };
    window.addEventListener('visibilitychange', onHide);
    window.addEventListener('pagehide', flush);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('visibilitychange', onHide);
      window.removeEventListener('pagehide', flush);
      flush();
    };
  }, [flush]);

  const track = useCallback(
    (
      eventType: TelemetryEventType,
      tAudioS: number,
      payload: Record<string, unknown> = {},
      overrideVersion?: number,
    ) => {
      const { scoreId: sid, version: ver, participantId: pid } = metaRef.current;
      const effectiveVer = overrideVersion ?? ver;
      if (!sid || !effectiveVer) return;
      const event: TelemetryEvent = {
        event_type: eventType,
        t_audio_s: Math.max(0, Number.isFinite(tAudioS) ? Number(tAudioS.toFixed(3)) : 0),
        wall_ms: Math.max(0, Math.round(performance.now())),
        version: effectiveVer,
        participant_id: pid,
        payload,
      };
      queueRef.current.push({ scoreId: sid, event });
      if (queueRef.current.length >= 8) {
        flush();
      }
    },
    [flush],
  );

  return { track, flush };
}
