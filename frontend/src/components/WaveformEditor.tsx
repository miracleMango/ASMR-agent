import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin, { type Region } from 'wavesurfer.js/dist/plugins/regions.esm.js';
import { Repeat, Volume2, VolumeX, X, MousePointer2 } from 'lucide-react';
import { Mark, Transport } from './MobileThumbBar';
import { useCanvasSize } from '../hooks/useCanvasSize';
import type { FeedbackRecord, TagConfig, RadarFrame, ThemeName, TrackMeta, TrackType } from '../api/types';
import { clamp, formatTime, formatTimePrecise } from '../utils/format';

export interface TimeSelection {
  start: number;
  end: number;
}

interface WaveformEditorProps {
  audioUrl: string;
  durationS: number;
  theme: ThemeName;
  tracks: TrackMeta[];
  paramTimeline: RadarFrame[];
  radarStepS: number;
  feedbackHistory: FeedbackRecord[];
  allowRegionSelect: boolean;
  selection: TimeSelection | null;
  onSelectionChange: (sel: TimeSelection | null, source: 'drag' | 'quick' | 'clear') => void;
  onOpenFeedback: (sel: TimeSelection) => void;
  currentTime: number;
  isPlaying: boolean;
  onTimeUpdate: (time: number) => void;
  onPlayingChange: (playing: boolean) => void;
  onSeekTelemetry: (time: number) => void;
  audioElementRef: React.RefObject<HTMLAudioElement>;
  tags: TagConfig[];
  onTag: (tag: TagConfig, selection: TimeSelection) => void;
  disabled: boolean;
  message: string | null;
  error: string | null;
  onQuickMark: () => void;
}

const TRACK_ORDER: TrackType[] = ['whisper', 'trigger', 'ambience'];

function readCssVar(name: string, fallback: string): string {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

// Combine stereo RMS with short peaks. A compressed display range keeps quiet
// ambience legible without changing the audio or exaggerating isolated clicks.
function drawWave(channels: Array<Float32Array | number[]>, ctx: CanvasRenderingContext2D) {
  const { width, height } = ctx.canvas;
  const dpr = window.devicePixelRatio || 1;
  const bars = Math.max(1, Math.floor(width / (2.5 * dpr)));
  const samples = channels[0].length / bars;
  const levels = new Float32Array(bars);
  let max = .00001;
  for (let i = 0; i < bars; i++) {
    const start = Math.floor(i * samples);
    const end = Math.floor((i+1) * samples);
    let power = 0;
    let peak = 0;
    for (const channel of channels) {
      for (let j = start; j < end; j++) {
        const value = channel[j];
        power += value * value;
        peak = Math.max(peak, Math.abs(value));
      }
    }
    const rms = Math.sqrt(power / Math.max(1, (end-start)*channels.length));
    levels[i] = Math.sqrt(rms + .07 * peak);
    max = Math.max(max, levels[i]);
  }
  ctx.beginPath();
  for (let i = 0; i < bars; i++) {
    const h = Math.max(1.6*dpr, levels[i] / max * height * .94);
    ctx.roundRect(i * width / bars, (height-h)/2, 1.5*dpr, h, dpr);
  }
  ctx.fill();
}

export function WaveformEditor({
  audioUrl,
  durationS,
  theme,
  tracks,
  paramTimeline,
  radarStepS,
  feedbackHistory,
  allowRegionSelect,
  selection,
  onSelectionChange,
  onOpenFeedback,
  currentTime,
  isPlaying,
  onTimeUpdate,
  onPlayingChange,
  onSeekTelemetry,
  audioElementRef,
  tags, onTag, disabled, message, error,
  onQuickMark,
}: WaveformEditorProps) {
  const quickRef = useRef<HTMLDivElement>(null);
  const waveContainerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);
  const selectionRegionRef = useRef<Region | null>(null);
  const stripCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const size = useCanvasSize(stripCanvasRef);
  const [isReady, setIsReady] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loopSelection, setLoopSelection] = useState(false);
  const [volume, setVolume] = useState(0.85);
  const [muted, setMuted] = useState(false);

  // Refs for latest callbacks inside Wavesurfer listeners
  const selectionRef = useRef(selection);
  selectionRef.current = selection;
  const loopRef = useRef(loopSelection);
  loopRef.current = loopSelection;
  const allowRegionRef = useRef(allowRegionSelect);
  allowRegionRef.current = allowRegionSelect;
  const onSelectionChangeRef = useRef(onSelectionChange);
  onSelectionChangeRef.current = onSelectionChange;
  const onTimeUpdateRef = useRef(onTimeUpdate);
  onTimeUpdateRef.current = onTimeUpdate;
  const onPlayingChangeRef = useRef(onPlayingChange);
  onPlayingChangeRef.current = onPlayingChange;
  const onSeekTelemetryRef = useRef(onSeekTelemetry);
  onSeekTelemetryRef.current = onSeekTelemetry;

  // Seamless version switch state: preserve time & play state across audioUrl swaps
  const pendingResumeRef = useRef<{ time: number; shouldPlay: boolean } | null>(null);
  const lastUrlRef = useRef<string | null>(null);

  const durationRef = useRef(durationS);
  durationRef.current = durationS;

  // Initialize WaveSurfer once
  useEffect(() => {
    const container = waveContainerRef.current;
    const mediaEl = audioElementRef.current;
    if (!container || !mediaEl) return;

    const regions = RegionsPlugin.create();
    const ws = WaveSurfer.create({
      container,
      media: mediaEl,
      height: 94,
      renderFunction: drawWave,
      cursorWidth: 0,
      dragToSeek: !allowRegionSelect,
      waveColor: readCssVar('--wave-base', '#76767E'),
      progressColor: readCssVar('--wave-progress', '#F4F3EE'),
      cursorColor: readCssVar('--wave-cursor', '#E6C79C'),
      plugins: [regions],
    });

    wsRef.current = ws;
    regionsRef.current = regions;

    let disableDrag: (() => void) | null = null;
    if (allowRegionRef.current) {
      disableDrag = regions.enableDragSelection({
        color: 'var(--wave-selection)',
      });
    }

    const onReady = () => {
      setIsReady(true);
      setLoadError(null);
    };

    const onError = () => {
      setIsReady(false);
      setLoadError('音频加载失败，请检查网络连接或刷新重试');
    };

    const onPlay = () => onPlayingChangeRef.current(true);
    const onPause = () => onPlayingChangeRef.current(false);

    const onTime = (time: number) => {
      const sel = selectionRef.current;
      if (loopRef.current && sel && ws.isPlaying() && time >= sel.end) {
        ws.setTime(sel.start);
        onTimeUpdateRef.current(sel.start);
        return;
      }
      onTimeUpdateRef.current(time);
    };

    const onInteraction = (newTime: number) => {
      onSeekTelemetryRef.current(newTime);
    };

    const reportDrag = (region: Region) => {
      const limit = durationRef.current;
      const start = clamp(Number(region.start.toFixed(2)), 0, limit - .5);
      const end = clamp(Number(region.end.toFixed(2)), start + .5, limit);
      onSelectionChangeRef.current({ start, end }, 'drag');
      requestAnimationFrame(() => {
        const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
        quickRef.current?.scrollIntoView({ block: 'nearest', behavior: reduced ? 'instant' : 'smooth' });
      });
    };

    const onRegionCreated = (region: Region) => {
      if (region.id === 'active-selection' || region.id.startsWith('fb-')) return;
      // Keep only one active user selection region
      if (selectionRegionRef.current && selectionRegionRef.current.id !== region.id) {
        selectionRegionRef.current.remove();
      }
      selectionRegionRef.current = region;
      reportDrag(region);
    };

    const onRegionUpdated = (region: Region) => {
      if (region.id.startsWith('fb-')) return;
      reportDrag(region);
    };

    const onRegionClicked = (region: Region, e: MouseEvent) => {
      e.stopPropagation();
      ws.setTime(region.start);
      onTimeUpdateRef.current(region.start);
    };

    ws.on('finish', () => {
      const sel = selectionRef.current;
      if (loopRef.current && sel && sel.end >= durationRef.current - .05) {
        ws.setTime(sel.start);
        void ws.play().catch(() => setLoopSelection(false));
      }
    });
    ws.on('ready', onReady);
    ws.on('error', onError);
    ws.on('play', onPlay);
    ws.on('pause', onPause);
    ws.on('timeupdate', onTime);
    ws.on('interaction', onInteraction);
    regions.on('region-created', onRegionCreated);
    regions.on('region-updated', onRegionUpdated);
    regions.on('region-clicked', onRegionClicked);

    return () => {
      mediaEl.pause();
      disableDrag?.();
      ws.destroy();
      wsRef.current = null;
      regionsRef.current = null;
      selectionRegionRef.current = null;
    };
  }, [audioElementRef, allowRegionSelect]);

  // Load audioUrl seamlessly when version or run changes
  useEffect(() => {
    const ws = wsRef.current;
    const mediaEl = audioElementRef.current;
    if (!ws || !audioUrl || !mediaEl) return;
    const last = lastUrlRef.current;
    const sameRun = last && last.split('/versions/')[0] === audioUrl.split('/versions/')[0];
    if (!pendingResumeRef.current || !sameRun) {
      pendingResumeRef.current = sameRun
        ? { time: mediaEl.currentTime, shouldPlay: !mediaEl.paused }
        : { time: 0, shouldPlay: false };
    }
    lastUrlRef.current = audioUrl;
    setIsReady(false);
    setLoadError(null);
    const restore = () => {
      const pending = pendingResumeRef.current;
      if (!pending || mediaEl.readyState < 1) return;
      pendingResumeRef.current = null;
      const target = clamp(pending.time, 0, Math.max(0, mediaEl.duration - .05));
      if (target) mediaEl.currentTime = target;
      onTimeUpdateRef.current(target);
      if (pending.shouldPlay) void mediaEl.play().catch(() => onPlayingChangeRef.current(false));
    };
    mediaEl.addEventListener('loadedmetadata', restore);
    // Match the absolute media URL so WaveSurfer keeps the native Range-capable src
    // when its separate waveform decode finishes.
    mediaEl.src = new URL(audioUrl, document.baseURI).href;
    void ws.load(mediaEl.src, undefined, durationS).catch(() => {});
    return () => mediaEl.removeEventListener('loadedmetadata', restore);
  }, [audioUrl, audioElementRef, durationS]);

  // Update waveform colors when theme changes
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws) return;
    ws.setOptions({
      waveColor: readCssVar('--wave-base', '#76767E'),
      progressColor: readCssVar('--wave-progress', '#F4F3EE'),
      cursorColor: readCssVar('--wave-cursor', '#E6C79C'),
    });
  }, [theme]);

  // Sync volume & mute to <audio>
  useEffect(() => {
    const mediaEl = audioElementRef.current;
    if (!mediaEl) return;
    mediaEl.volume = muted ? 0 : volume;
  }, [volume, muted, audioElementRef]);

  // Sync historical feedback regions + active selection region
  useEffect(() => {
    const regions = regionsRef.current;
    if (!regions || !isReady) return;

    // Clear old feedback regions
    for (const r of regions.getRegions()) {
      if (r.id.startsWith('fb-')) r.remove();
    }

    const negBg = readCssVar('--feedback-neg-bg', '#c83e3b25');
    const posBg = readCssVar('--feedback-pos-bg', '#237a5725');
    const mixBg = readCssVar('--accent-soft', '#e6c79c20');

    for (const fb of feedbackHistory) {
      if (fb.t_start === null || fb.t_end === null) continue;
      regions.addRegion({
        id: `fb-${fb.feedback_id}`,
        start: fb.t_start,
        end: fb.t_end,
        color: fb.polarity === 'negative' ? negBg : fb.polarity === 'positive' ? posBg : mixBg,
        drag: false,
        resize: false,
      });
    }
  }, [feedbackHistory, isReady, theme]);

  // Sync programmatic selection (e.g. "Mark last 5s") into Wavesurfer region
  useEffect(() => {
    const regions = regionsRef.current;
    if (!regions || !isReady) return;

    if (!selection) {
      if (selectionRegionRef.current) {
        selectionRegionRef.current.remove();
        selectionRegionRef.current = null;
      }
      setLoopSelection(false);
      return;
    }

    const existing = selectionRegionRef.current;
    if (
      existing &&
      Math.abs(existing.start - selection.start) < 0.05 &&
      Math.abs(existing.end - selection.end) < 0.05
    ) {
      return;
    }

    if (existing) {
      existing.remove();
      selectionRegionRef.current = null;
    }

    const created = regions.addRegion({
      id: 'active-selection',
      start: selection.start,
      end: selection.end,
      color: 'var(--wave-selection)',
      drag: allowRegionSelect,
      resize: allowRegionSelect,
    });
    selectionRegionRef.current = created;
  }, [selection, isReady, allowRegionSelect, theme]);

  // Build active track activity intervals for the compact strip beneath waveform
  const trackTypeById = useMemo(() => {
    const map = new Map<string, TrackType>();
    for (const t of tracks) map.set(t.id, t.type);
    return map;
  }, [tracks]);

  const activeBands = useMemo(() => {
    const byType: Record<TrackType, Array<[number, number]>> = {
      whisper: [],
      trigger: [],
      ambience: [],
    };
    const step = radarStepS || 0.1;
    const seen = new Map<TrackType, number[]>();
    for (const type of TRACK_ORDER) seen.set(type, []);

    for (const frame of paramTimeline) {
      if (!frame.active) continue;
      const type = trackTypeById.get(frame.track_id);
      if (!type) continue;
      seen.get(type)?.push(frame.t_s);
    }

    for (const type of TRACK_ORDER) {
      const times = Array.from(new Set(seen.get(type) ?? [])).sort((a, b) => a - b);
      let segStart: number | null = null;
      let prev = -1;
      for (const t of times) {
        if (segStart === null) {
          segStart = t;
        } else if (t - prev > step * 1.8) {
          byType[type].push([segStart, prev + step]);
          segStart = t;
        }
        prev = t;
      }
      if (segStart !== null) {
        byType[type].push([segStart, prev + step]);
      }
    }
    return byType;
  }, [paramTimeline, radarStepS, trackTypeById]);

  // Keep static lanes independent of the moving playhead.
  useLayoutEffect(() => {
    const ctx = stripCanvasRef.current?.getContext('2d');
    const { width, height, dpr } = size;
    if (!ctx || !width || !durationS) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    TRACK_ORDER.forEach((type, idx) => {
      const y = 2 + idx * 8;
      ctx.fillStyle = readCssVar('--border-default', '#8882');
      ctx.fillRect(0, y, width, 3);
      ctx.fillStyle = readCssVar('--track-' + type, '#888');
      for (const [s, e] of activeBands[type]) {
        ctx.fillRect(s / durationS * width, y, Math.max(1, (e - s) / durationS * width), 3);
      }
    });
  }, [activeBands, durationS, size, theme]);

  const seek = (time: number) => {
    const next = clamp(time, 0, durationS - .05);
    wsRef.current?.setTime(next);
    onTimeUpdate(next);
    onSeekTelemetry(next);
  };
  const toggleLoop = () => {
    if (!selection) return;
    if (!loopSelection) {
      seek(selection.start);
      void wsRef.current?.play().catch(() => setLoopSelection(false));
    }
    setLoopSelection(!loopSelection);
  };
  const loop = <button className="icon loop" title="循环选段" aria-label="循环选段"
    disabled={!selection} aria-pressed={loopSelection} onClick={toggleLoop}><Repeat size={18}/></button>;
  const interval = [1, 2, 5, 10, 15, 30, 60, 120].find(n => n * size.width >= 78 * durationS) ?? 180;
  const slots = Math.ceil(durationS / interval);
  const quick = ['harsh', 'too_loud', 'too_close', 'soothing']
    .flatMap(id => tags.filter(t => t.id === id));
  return (
    <section aria-label="主波形与多轨时间轴" className="editor">
      <audio ref={audioElementRef} preload="metadata" hidden />
      <div className="editor-head">
        <code><strong>{formatTimePrecise(currentTime)}</strong> / {formatTime(durationS)}</code>
        {allowRegionSelect && <span><MousePointer2 size={13}/>拖选波形，标记听感</span>}
      </div>
      <div className="timeline">
        <div className="ruler" style={{ backgroundSize: (interval * 10 / durationS) + '% 6px' }}>
          {Array.from({length:slots},(_,i) => i*interval).filter(t => (1-t/durationS)*size.width > 46)
            .map(t => <span key={t} style={{left:t/durationS*100+'%'}}>{formatTime(t)}</span>)}
          <span>{formatTime(durationS)}</span>
        </div>
        <div className="wave" ref={waveContainerRef} style={{ pointerEvents: disabled || !isReady ? 'none' : undefined }}/>
        {!isReady && <span className="wave-status" role="status">{loadError || '正在载入波形…'}</span>}
        <canvas ref={stripCanvasRef} className="lanes"
          onClick={e => seek((e.clientX - e.currentTarget.getBoundingClientRect().left) / size.width * durationS)}
          aria-label="音轨活动时间，点击跳转"/>
        <div className="needle" style={{left:clamp(currentTime/durationS*100,0,100)+'%'}}/>
      </div>
      {allowRegionSelect && selection && <div className="quick" ref={quickRef}>
        <code>{formatTimePrecise(selection.start)}–{formatTimePrecise(selection.end)}</code>
        {loop}
        {quick.map(tag => <button key={tag.id} className={'tag '+tag.polarity} disabled={disabled}
          onClick={() => onTag(tag, selection)}>{tag.label}</button>)}
        <button className="more" disabled={disabled} onClick={() => onOpenFeedback(selection)}>更多标签与说明</button>
        <button className="icon" disabled={disabled} aria-label="清除当前框选"
          onClick={() => onSelectionChange(null,'clear')}><X size={16}/></button>
        {(message || error) && <p role="status" className={error ? 'error' : ''}>{error || message}</p>}
      </div>}
      <div className="desktop-controls">
        <div className="volume">
          <button className="icon" aria-label={muted ? '取消静音' : '静音'} onClick={() => setMuted(!muted)}>
            {muted || !volume ? <VolumeX size={18}/> : <Volume2 size={18}/>}
          </button>
          <input type="range" aria-label="音量调节" min="0" max="1" step=".02" value={muted ? 0 : volume}
            onChange={e => { setMuted(false); setVolume(Number(e.target.value)); }}/>
          {allowRegionSelect && !selection && loop}
        </div>
        <Transport isPlaying={isPlaying} onTogglePlay={() => void wsRef.current?.playPause().catch(() => {})}
          onSeekRelative={d => seek(currentTime+d)} />
        {allowRegionSelect && <Mark onMark={onQuickMark} disabled={disabled}/>}
      </div>
    </section>
  );
}
