import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Headphones, Plus } from 'lucide-react';
import {
  ApiError,
  fetchConfig,
  fetchJob,
  fetchRuns,
  fetchVersionMetadata,
  submitFeedback,
} from './api/client';
import type {
  AppConfig,
  FeedbackMode,
  FeedbackPolarity,
  RunSummary,
  VersionMetadata,
} from './api/types';
import { BlindABView } from './components/BlindABView';
import { EvolutionHistory } from './components/EvolutionHistory';
import { FeedbackDrawer } from './components/FeedbackDrawer';
import { GenerateModal } from './components/GenerateModal';
import { GlobalOnlyPanel } from './components/GlobalOnlyPanel';
import { MobileThumbBar } from './components/MobileThumbBar';
import { SpatialRadar } from './components/SpatialRadar';
import { SceneMenu } from './components/SceneMenu';
import { Brand, ThemeToggle } from './components/ThemeToggle';
import { VersionToggle } from './components/VersionToggle';
import { WaveformEditor, type TimeSelection } from './components/WaveformEditor';
import { useMediaSession } from './hooks/useMediaSession';
import { useStudyParams } from './hooks/useStudyParams';
import { useTelemetry } from './hooks/useTelemetry';
import { useTheme } from './hooks/useTheme';
import { clamp, formatTime } from './utils/format';

export function App() {
  const study = useStudyParams();
  const { theme, toggleTheme } = useTheme();

  // Blind A/B mode renders its own minimal dedicated experience
  if (study.mode === 'blind_ab') {
    return (
      <BlindABView
        sessionId={study.sessionId}
        participantId={study.participantId}
        theme={theme}
        onToggleTheme={toggleTheme}
      />
    );
  }

  return <StudioWorkspace study={study} theme={theme} onToggleTheme={toggleTheme} />;
}

interface StudioWorkspaceProps {
  study: ReturnType<typeof useStudyParams>;
  theme: 'midnight' | 'lab';
  onToggleTheme: () => void;
}

function StudioWorkspace({ study, theme, onToggleTheme }: StudioWorkspaceProps) {
  const feedbackMode: FeedbackMode =
    study.mode === 'global_only' || study.mode === 'placebo' ? study.mode : 'full';
  const allowRegionSelect = feedbackMode !== 'global_only';
  const showHistory = feedbackMode === 'full' && !study.hideDebug;
  const showGenerateButton = !study.hideDebug;

  const [config, setConfig] = useState<AppConfig | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeScoreId, setActiveScoreId] = useState<string | null>(null);
  const [activeVersion, setActiveVersion] = useState<number>(1);
  const [metadata, setMetadata] = useState<VersionMetadata | null>(null);

  const [expanded, setExpanded] = useState(false);
  const [loadingInit, setLoadingInit] = useState(true);
  const [loadingVersion, setLoadingVersion] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  // Playback & selection state
  const audioElementRef = useRef<HTMLAudioElement | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [selection, setSelection] = useState<TimeSelection | null>(null);

  // Modals & feedback submission state
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [generateOpen, setGenerateOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [progressText, setProgressText] = useState<string | null>(null);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  const { track } = useTelemetry({
    scoreId: activeScoreId,
    version: metadata?.score.meta.version ?? activeVersion,
    participantId: study.participantId,
  });

  const activeRun = useMemo(
    () => runs.find((r) => r.score_id === activeScoreId) ?? null,
    [runs, activeScoreId],
  );
  const latestVersion = Math.max(activeRun?.latest_version ?? 1, activeVersion);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => setToast(null), 5000);
    return () => window.clearTimeout(id);
  }, [toast]);

  // Initial load: config + runs
  const refreshRuns = useCallback(async () => {
    const list = await fetchRuns();
    setRuns(list);
    return list;
  }, []);

  useEffect(() => {
    let alive = true;
    setLoadingInit(true);
    setLoadError(null);
    Promise.all([fetchConfig(), fetchRuns()])
      .then(([cfg, list]) => {
        if (!alive) return;
        setConfig(cfg);
        setRuns(list);
        if (list.length > 0) {
          const picked =
            (study.initialRunId && list.find((r) => r.score_id === study.initialRunId)) || list[0];
          const ver =
            study.initialVersion && study.initialVersion <= picked.latest_version
              ? study.initialVersion
              : picked.latest_version;
          setActiveScoreId(picked.score_id);
          setActiveVersion(ver);
        }
      })
      .catch((err) => {
        if (!alive) return;
        setLoadError(err instanceof Error ? err.message : '无法连接后端服务');
      })
      .finally(() => {
        if (alive) setLoadingInit(false);
      });
    return () => {
      alive = false;
    };
  }, [study.initialRunId, study.initialVersion]);

  // Load version metadata when activeScoreId or activeVersion changes
  useEffect(() => {
    if (!activeScoreId || !activeVersion) return;
    let alive = true;
    setLoadingVersion(true);
    setLoadError(null);
    fetchVersionMetadata(activeScoreId, activeVersion)
      .then((meta) => {
        if (!alive) return;
        setMetadata(meta);
      })
      .catch((err) => {
        if (!alive) return;
        setLoadError(err instanceof Error ? err.message : '无法加载版本元数据');
      })
      .finally(() => {
        if (alive) setLoadingVersion(false);
      });
    return () => {
      alive = false;
    };
  }, [activeScoreId, activeVersion]);

  // Playback handlers for MediaSession & MobileThumbBar
  const handlePlay = useCallback(() => {
    void audioElementRef.current?.play().catch(() => {});
  }, []);

  const handlePause = useCallback(() => {
    audioElementRef.current?.pause();
  }, []);

  const handleTogglePlay = useCallback(() => {
    const el = audioElementRef.current;
    if (!el) return;
    if (el.paused) void el.play().catch(() => {});
    else el.pause();
  }, []);

  const handleSeekRelative = useCallback(
    (delta: number) => {
      const el = audioElementRef.current;
      if (!el) return;
      const dur = el.duration || metadata?.score.meta.duration_s || 0;
      const next = clamp(el.currentTime + delta, 0, Math.max(0, dur - 0.05));
      el.currentTime = next;
      setCurrentTime(next);
      track('seek', next, { delta });
    },
    [metadata?.score.meta.duration_s, track],
  );

  const handleSeekTo = useCallback(
    (time: number) => {
      const el = audioElementRef.current;
      if (!el) return;
      const dur = el.duration || metadata?.score.meta.duration_s || 0;
      const next = clamp(time, 0, Math.max(0, dur - 0.05));
      el.currentTime = next;
      setCurrentTime(next);
      track('seek', next, {});
    },
    [metadata?.score.meta.duration_s, track],
  );

  useMediaSession({
    title: metadata?.score.meta.prompt ?? activeRun?.prompt ?? 'ASMRAgent',
    version: activeVersion,
    isPlaying,
    onPlay: handlePlay,
    onPause: handlePause,
    onSeekRelative: handleSeekRelative,
    onSeekTo: handleSeekTo,
  });

  const handlePlayingChange = useCallback(
    (playing: boolean) => {
      setIsPlaying(playing);
      track(playing ? 'play' : 'pause', audioElementRef.current?.currentTime ?? currentTime, {});
    },
    [currentTime, track],
  );

  const handleSwitchVersion = useCallback(
    (nextVersion: number) => {
      if (nextVersion === activeVersion || loadingVersion || submitting) return;
      const t = audioElementRef.current?.currentTime ?? currentTime;
      track('version_switch', t, { from: activeVersion, to: nextVersion }, activeVersion);
      setActiveVersion(nextVersion);
      setSelection(null);
    },
    [activeVersion, currentTime, loadingVersion, submitting, track],
  );

  const handleSelectRun = (scoreId: string) => {
    const target = runs.find((r) => r.score_id === scoreId);
    if (!target || target.score_id === activeScoreId) return;
    setExpanded(false);
    setFeedbackError(null);
    setMetadata(null);
    setIsPlaying(false);
    setActiveScoreId(target.score_id);
    setActiveVersion(target.latest_version);
    setSelection(null);
    setCurrentTime(0);
  };

  const handleSelectionChange = useCallback(
    (sel: TimeSelection | null, source: 'drag' | 'quick' | 'clear') => {
      setSelection(sel);
      setFeedbackError(null);
      if (sel && source === 'drag') {
        track('region_select', currentTime, { t_start: sel.start, t_end: sel.end });
      }
    },
    [currentTime, track],
  );

  const handleQuickMark = useCallback(() => {
    if (!metadata) return;
    const dur = metadata.score.meta.duration_s;
    const tNow = audioElementRef.current?.currentTime ?? currentTime;
    const end = Number(clamp(tNow > 0.5 ? tNow : Math.min(5, dur), 0.5, dur).toFixed(2));
    const start = Number(Math.max(0, end - 5).toFixed(2));
    const sel = { start, end: Math.max(start + 0.5, end) };
    setSelection(sel);
    setFeedbackError(null);
    setProgressText(null);
    setDrawerOpen(true);
    track('quick_mark', tNow, { t_start: sel.start, t_end: sel.end });
  }, [currentTime, metadata, track]);

  const handleOpenFeedbackForSelection = useCallback((sel: TimeSelection) => {
    setSelection(sel);
    setFeedbackError(null);
    setProgressText(null);
    setDrawerOpen(true);
  }, []);

  // Shared polling helper for feedback evolution
  const executeFeedbackSubmission = useCallback(
    async (payload: {
      tStart: number | null;
      tEnd: number | null;
      tags: string[];
      polarity: FeedbackPolarity;
      overallRating: number | null;
      comment: string;
    }) => {
      if (!activeScoreId || !metadata || submitting || loadingVersion) return;
      setSubmitting(true);
      setFeedbackError(null);
      setProgressText('正在分析声学特征并归因…');

      track('submit_feedback', audioElementRef.current?.currentTime ?? currentTime, {
        mode: feedbackMode,
        tags: payload.tags,
        overall_rating: payload.overallRating,
        t_start: payload.tStart,
        t_end: payload.tEnd,
      });

      try {
        const res = await submitFeedback(activeScoreId, activeVersion, {
          mode: feedbackMode,
          participant_id: study.participantId,
          t_start: payload.tStart,
          t_end: payload.tEnd,
          tags: payload.tags,
          polarity: payload.polarity,
          comment: payload.comment,
          overall_rating: payload.overallRating,
        });

        // Synchronous positive anchor (200)
        if (!res.job_id) {
          setDrawerOpen(false);
          setSelection(null);
          const refreshed = await fetchVersionMetadata(activeScoreId, activeVersion);
          setMetadata(refreshed);
          showToast(res.summary || '已记住你的正向偏好，将应用到后续生成');
          return;
        }

        // Asynchronous evolution job (202)
        for (;;) {
          await new Promise((r) => setTimeout(r, 450));
          const job = await fetchJob(res.job_id);
          setProgressText(job.message || '正在渲染演化后的音频…');
          if (job.status === 'done') {
            const nextVer = job.version ?? activeVersion;
            await refreshRuns();
            setDrawerOpen(false);
            setSelection(null);
            if (nextVer !== activeVersion) {
              setActiveVersion(nextVer);
              showToast(`已生成 v${nextVer}，可切回 v${activeVersion} 对比`);
            } else {
              const refreshed = await fetchVersionMetadata(activeScoreId, activeVersion);
              setMetadata(refreshed);
              showToast(job.summary || '已记录你的反馈');
            }
            break;
          }
          if (job.status === 'error') {
            setFeedbackError(job.message || '演化失败，请重试');
            break;
          }
        }
      } catch (err) {
        if (err instanceof ApiError && err.status === 409) {
          setFeedbackError('当前版本已存在更新版本，请切换到最新版本后再提交反馈');
          await refreshRuns().catch(() => {});
        } else {
          setFeedbackError(err instanceof Error ? err.message : '提交反馈失败');
        }
      } finally {
        setSubmitting(false);
        setProgressText(null);
      }
    },
    [
      activeScoreId,
      activeVersion,
      currentTime,
      feedbackMode,
      submitting,
      loadingVersion,
      metadata,
      refreshRuns,
      showToast,
      study.participantId,
      track,
    ],
  );

  const handleGenerated = async (scoreId: string, version: number) => {
    await refreshRuns();
    setMetadata(null);
    setExpanded(false);
    setIsPlaying(false);
    setCurrentTime(0);
    setActiveScoreId(scoreId);
    setActiveVersion(version);
    setSelection(null);
    showToast('新场景已渲染完成，戴上耳机开始试听吧');
  };

  const version = {
    currentVersion: activeVersion, latestVersion, onSelectVersion: handleSwitchVersion,
    disabled: loadingVersion || submitting || !metadata || !!loadError,
  };
  const prompt = metadata?.score.meta.prompt ?? '';
  const title = prompt.length > 24 ? prompt.split(/[，。！？,]/)[0] || prompt : prompt;
  const side = showHistory || feedbackMode === 'global_only';

  return (
    <>
      <header className="topbar">
        <Brand />
        {(runs.length > 0 || showGenerateButton) && <SceneMenu runs={runs} active={activeRun}
          disabled={submitting || loadingInit} select={handleSelectRun}
          create={showGenerateButton ? () => setGenerateOpen(true) : undefined} />}
        {activeScoreId && <VersionToggle {...version} />}
        <ThemeToggle theme={theme} onToggle={onToggleTheme} />
      </header>
      {toast && <div role="status" className="toast"><CheckCircle2 size={16}/>{toast}</div>}
      {loadError && <div className="empty" role="alert">
        <p className="error">{loadError}</p><button className="primary" onClick={() => location.reload()}>重新加载</button>
      </div>}
      {!loadError && !metadata && (
        <div className="empty"><Headphones size={42} strokeWidth={1.2}/>
          {loadingInit || activeScoreId ? <p role="status">正在载入声场…</p> :
            <><h1>还没有声音场景</h1>
              {showGenerateButton && <button className="primary" onClick={() => setGenerateOpen(true)}>
                <Plus size={16}/>新建场景
              </button>}
            </>}
        </div>
      )}
      {metadata && !loadError && <>
        <main className={side ? 'workspace' : 'workspace solo'}>
          <section className="stage">
            <div className="headline">
              <div className="scene-meta">
                <Headphones size={15}/>双耳声场<i/>{metadata.tracks.length} 条音轨<i/>{formatTime(metadata.score.meta.duration_s)}
                {study.participantId && <><i/>{study.participantId}</>}
              </div>
              <h1>{prompt.length > 24 ?
                <button aria-expanded={expanded} title={prompt} onClick={() => setExpanded(!expanded)}>
                  <span>{expanded ? prompt : title}</span><small>{expanded ? '收起' : '全文'}</small>
                </button> : prompt}</h1>
            </div>
            <SpatialRadar tracks={metadata.tracks} paramTimeline={metadata.param_timeline}
              radarStepS={metadata.radar_step_s} currentTime={currentTime} isPlaying={isPlaying} theme={theme} />
            <WaveformEditor
              audioUrl={metadata.audio_url} durationS={metadata.score.meta.duration_s}
              theme={theme} tracks={metadata.tracks} paramTimeline={metadata.param_timeline}
              radarStepS={metadata.radar_step_s} feedbackHistory={metadata.feedback}
              allowRegionSelect={allowRegionSelect} selection={selection}
              onSelectionChange={handleSelectionChange} onOpenFeedback={handleOpenFeedbackForSelection}
              currentTime={currentTime} isPlaying={isPlaying} onTimeUpdate={setCurrentTime}
              onPlayingChange={handlePlayingChange} onSeekTelemetry={t => track('seek', t)}
              audioElementRef={audioElementRef} onQuickMark={handleQuickMark}
              tags={config?.tags ?? []} disabled={version.disabled}
              message={progressText} error={feedbackError}
              onTag={(tag, range) => {
                track('tag_click', currentTime, { tag_id: tag.id, selected: true });
                void executeFeedbackSubmission({ tStart: range.start, tEnd: range.end,
                  tags: [tag.id], polarity: tag.polarity, overallRating: null, comment: '' });
              }}
            />
          </section>
          {side && <aside className="inspector">
            {showHistory ? <EvolutionHistory metadata={metadata} tags={config?.tags ?? []}
              onSeek={handleSeekTo} /> :
              <GlobalOnlyPanel key={activeScoreId} submitting={version.disabled} progressText={progressText}
                errorText={feedbackError} onSubmit={data => executeFeedbackSubmission({
                  ...data, tStart: null, tEnd: null, tags: [],
                })} />}
          </aside>}
        </main>
        <MobileThumbBar isPlaying={isPlaying} onTogglePlay={handleTogglePlay}
          onSeekRelative={handleSeekRelative} mark={allowRegionSelect ? handleQuickMark : undefined}
          version={version} />
      </>}

      {/* Native <dialog> Bottom Sheet for timestamped feedback */}
      {metadata && selection && (
        <FeedbackDrawer
          open={drawerOpen}
          onClose={() => {
            if (!submitting) setDrawerOpen(false);
          }}
          tStart={selection.start}
          tEnd={selection.end}
          durationS={metadata.score.meta.duration_s}
          onAdjustRange={(start, end) => setSelection({ start, end })}
          tags={config?.tags ?? []}
          onTagClickTelemetry={(tagId, selected) =>
            track('tag_click', currentTime, { tag_id: tagId, selected })
          }
          onSubmit={executeFeedbackSubmission}
          submitting={submitting}
          progressText={progressText}
          errorText={feedbackError}
        />
      )}

      {/* Native <dialog> modal for creating a new ASMR scene */}
      {showGenerateButton && (
        <GenerateModal
          open={generateOpen}
          onClose={() => setGenerateOpen(false)}
          onGenerated={handleGenerated}
        />
      )}
    </>
  );
}

export default App;
