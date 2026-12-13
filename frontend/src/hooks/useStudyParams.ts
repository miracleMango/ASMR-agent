import { useMemo } from 'react';
import type { StudyMode } from '../api/types';

export interface StudyParams {
  mode: StudyMode;
  participantId: string | null;
  hideDebug: boolean;
  sessionId: string | null;
  initialRunId: string | null;
  initialVersion: number | null;
}

const VALID_MODES = new Set<StudyMode>(['full', 'global_only', 'placebo', 'blind_ab']);

export function useStudyParams(): StudyParams {
  return useMemo(() => {
    const params = new URLSearchParams(window.location.search);
    const rawMode = params.get('mode') as StudyMode | null;
    const mode: StudyMode = rawMode && VALID_MODES.has(rawMode) ? rawMode : 'full';
    const participantId = params.get('pid')?.trim() || null;
    const hideDebug = params.get('hide_debug') === '1' || params.get('hide_debug') === 'true';
    const sessionId = params.get('session')?.trim() || params.get('session_id')?.trim() || null;
    const initialRunId = params.get('run')?.trim() || null;
    const rawVer = params.get('v');
    const parsedVer = rawVer ? Number.parseInt(rawVer, 10) : NaN;
    const initialVersion = Number.isInteger(parsedVer) && parsedVer >= 1 ? parsedVer : null;
    return { mode, participantId, hideDebug, sessionId, initialRunId, initialVersion };
  }, []);
}
