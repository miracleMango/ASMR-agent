import { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, Headphones } from 'lucide-react';
import { fetchBlindSession, fetchBlindSessions, submitBlindVote } from '../api/client';
import type { BlindABSession, ThemeName } from '../api/types';
import { clamp, formatTime } from '../utils/format';
import { useMediaSession } from '../hooks/useMediaSession';
import { Transport } from './MobileThumbBar';
import { Brand, ThemeToggle } from './ThemeToggle';

interface BlindABViewProps {
  sessionId: string | null;
  participantId: string | null;
  theme: ThemeName;
  onToggleTheme: () => void;
}

export function BlindABView({
  sessionId: initialSessionId,
  participantId: initialPid,
  theme,
  onToggleTheme,
}: BlindABViewProps) {
  const [session, setSession] = useState<BlindABSession | null>(null);
  const [availableSessions, setAvailableSessions] = useState<BlindABSession[]>([]);
  const [pid, setPid] = useState(initialPid ?? '');
  const [trialIndex, setTrialIndex] = useState(0);
  const [activeSide, setActiveSide] = useState<'A' | 'B'>('A');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [choice, setChoice] = useState<'A' | 'B' | 'tie' | null>(null);
  const [reason, setReason] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [completed, setCompleted] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const audioARef = useRef<HTMLAudioElement | null>(null);
  const audioBRef = useRef<HTMLAudioElement | null>(null);

  const pendingSeekRef = useRef<{ audio: HTMLAudioElement; time: number; resume: boolean } | null>(null);

  // Load session
  useEffect(() => {
    let active = true;
    setLoading(true);
    setErrorText(null);
    const load = async () => {
      try {
        if (initialSessionId) {
          const s = await fetchBlindSession(initialSessionId);
          if (active) setSession(s);
        } else {
          const list = await fetchBlindSessions();
          if (active) {
            setAvailableSessions(list);
            if (list.length === 1) setSession(list[0]);
          }
        }
      } catch (err) {
        if (active) setErrorText(err instanceof Error ? err.message : '无法加载双盲试听任务');
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [initialSessionId]);

  const currentTrial = session?.trials[trialIndex] ?? null;

  // Reset playback on trial change
  useEffect(() => {
    pendingSeekRef.current = null;
    setActiveSide('A');
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setChoice(null);
    setReason('');
  }, [trialIndex, session?.session_id]);

  const getActiveAudio = useCallback(
    () => (activeSide === 'A' ? audioARef.current : audioBRef.current),
    [activeSide],
  );

  function play(audio: HTMLAudioElement) {
    void audio.play().catch(err => {
      if (err.name !== 'AbortError') setIsPlaying(false);
    });
  }

  function restore(audio: HTMLAudioElement) {
    if (audio.readyState < 1 || !Number.isFinite(audio.duration)) return;
    const pending = pendingSeekRef.current;
    setDuration(audio.duration);
    if (!pending || pending.audio !== audio) return;
    const target = clamp(pending.time, 0, Math.max(0, audio.duration - .05));
    try {
      audio.currentTime = target;
    } catch {
      return; // Some mobile browsers defer seeking until canplay.
    }
    if (Math.abs(audio.currentTime - target) > .1) return;
    pendingSeekRef.current = null;
    setCurrentTime(target);
    audio.muted = false;
    if (pending.resume && audio.paused) play(audio);
  }

  function switchSide(side: 'A' | 'B') {
    if (side === activeSide) return;
    const from = getActiveAudio();
    const to = side === 'A' ? audioARef.current : audioBRef.current;
    if (!from || !to) return;
    const time = pendingSeekRef.current?.time ?? from.currentTime;
    const resume = pendingSeekRef.current?.resume ?? !from.paused;
    from.pause();
    setActiveSide(side);
    setCurrentTime(time);
    pendingSeekRef.current = { audio: to, time, resume };
    restore(to);
    // Use this tap to unlock playback on mobile, keeping it silent until seek succeeds.
    if (pendingSeekRef.current) {
      to.muted = true;
      if (resume) play(to);
      else to.load();
    }
  }

  function setPlayback(shouldPlay: boolean) {
    const audio = getActiveAudio();
    if (!audio) return;
    if (pendingSeekRef.current) pendingSeekRef.current.resume = shouldPlay;
    if (shouldPlay) play(audio);
    else audio.pause();
  }

  function seekTo(t: number) {
    const audio = getActiveAudio();
    if (!audio) return;
    const time = clamp(t, 0, Math.max(0, duration - .05));
    setCurrentTime(time);
    pendingSeekRef.current = { audio, time, resume: pendingSeekRef.current?.resume ?? !audio.paused };
    restore(audio);
  }

  const skip = (delta: number) => {
    const time = pendingSeekRef.current?.time ?? getActiveAudio()?.currentTime ?? currentTime;
    seekTo(time + delta);
  };
  useMediaSession({ title: '双盲试听 · ' + activeSide, version: null, isPlaying,
    onPlay: () => setPlayback(true), onPause: () => setPlayback(false),
    onSeekRelative: skip, onSeekTo: seekTo });

  const handleVote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!session || !currentTrial || !choice || !pid.trim() || submitting) return;
    setSubmitting(true);
    setErrorText(null);
    try {
      await submitBlindVote({
        session_id: session.session_id,
        trial: currentTrial.trial,
        participant_id: pid.trim(),
        choice,
        reason: reason.trim(),
      });
      audioARef.current?.pause();
      audioBRef.current?.pause();
      pendingSeekRef.current = null;
      setIsPlaying(false);
      if (trialIndex + 1 >= session.trials.length) {
        setCompleted(true);
      } else {
        setTrialIndex((idx) => idx + 1);
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : '投票提交失败');
    } finally {
      setSubmitting(false);
    }
  };

  return <>
    <header className="topbar"><Brand/><span className="blind-name">双盲试听</span>
      <ThemeToggle theme={theme} onToggle={onToggleTheme}/></header>
    <main className="blind">
      {loading && <p className="empty">正在加载试听任务…</p>}
      {!loading && !session && <section>
        <h1>选择试听任务</h1>
        {availableSessions.length === 0 && !errorText && <p>暂无试听任务，请使用研究者提供的链接进入。</p>}
        {availableSessions.map(s => <button className="session" key={s.session_id} onClick={() => setSession(s)}>
          <code>{s.session_id}</code>{s.trials.length} 轮</button>)}
      </section>}
      {session && completed && <section className="empty"><CheckCircle2 size={32}/>
        <h1>试听完成</h1><p>已记录全部 {session.trials.length} 轮选择，感谢参与。</p></section>}
      {session && currentTrial && !completed && <>
        <div className="trial"><Headphones size={16}/>戴上耳机，点击唱片在同一进度切换
          <code>{trialIndex + 1} / {session.trials.length}</code></div>
        <div className="trial-line"><div style={{width: (trialIndex+1)/session.trials.length*100+'%'}}/></div>
        <div className="records">
          {(['A','B'] as const).map(side => {
            const active = activeSide === side;
            return <div key={side}>
              <audio key={trialIndex} ref={side === 'A' ? audioARef : audioBRef}
                src={currentTrial.audio[side]} preload="metadata"
                onLoadedMetadata={e => active && restore(e.currentTarget)}
                onCanPlay={e => active && restore(e.currentTarget)}
                onTimeUpdate={e => active && !pendingSeekRef.current && setCurrentTime(e.currentTarget.currentTime)}
                onPlay={() => active && setIsPlaying(true)}
                onPause={() => active && setIsPlaying(false)}
                onError={() => setErrorText('试听音频加载失败，请刷新重试')}/>
              <button aria-label={'音频 '+side} aria-pressed={active} data-playing={active && isPlaying}
                onClick={() => active ? setPlayback(!isPlaying) : switchSide(side)}>
                <span className="record"><b>{side}</b></span>
                {active ? (isPlaying ? '正在试听' : '点击播放') : '切换试听'}
              </button>
            </div>;
          })}
        </div>
        <div className="scrub"><code>{formatTime(currentTime)}</code>
          <input type="range" aria-label="播放进度" min={0} max={duration || 1} step={.1}
            value={currentTime} onChange={e => seekTo(Number(e.target.value))}/>
          <code>{formatTime(duration)}</code>
        </div>
        <Transport isPlaying={isPlaying} onTogglePlay={() => setPlayback(!isPlaying)} onSeekRelative={skip}/>
        <form onSubmit={handleVote}>
          <h2>哪一段听起来更舒服？</h2>
          <div className="choices">
            {([['A','A 更舒服'],['tie','差不多'],['B','B 更舒服']] as const).map(([val,label]) =>
              <button key={val} type="button" aria-pressed={choice === val} onClick={() => setChoice(val)}>{label}</button>)}
          </div>
          {!initialPid && <input type="text" value={pid} onChange={e => setPid(e.target.value)}
            aria-label="被试编号" placeholder="被试编号"/>}
          <input type="text" value={reason} onChange={e => setReason(e.target.value)}
            aria-label="选择原因" placeholder="选择原因（可选）"/>
          <button className="primary" disabled={!choice || !pid.trim() || submitting}>
            {submitting ? '正在提交…' : trialIndex+1 === session.trials.length ? '提交并完成' : '提交并进入下一轮'}
          </button>
        </form>
      </>}
      {errorText && <p className="error" role="alert">{errorText}</p>}
    </main>
  </>;
}
