import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { RadarFrame, ThemeName, TrackMeta } from '../api/types';
import { useCanvasSize } from '../hooks/useCanvasSize';
import { clamp, formatTime } from '../utils/format';

interface SpatialRadarProps {
  tracks: TrackMeta[];
  paramTimeline: RadarFrame[];
  radarStepS: number;
  currentTime: number;
  isPlaying: boolean;
  theme: ThemeName;
}

const names = { whisper: '耳语', trigger: '触发音', ambience: '环境音' };
const radians = Math.PI / 180;
function point(angle: number, r: number) {
  return [Math.sin(angle * radians) * r, -Math.cos(angle * radians) * r] as const;
}
function position(frame: RadarFrame, r: number) {
  return point(frame.azimuth_deg, r * (.23 + .68 * Math.log1p(clamp(frame.distance_m, 0, 4) * 3) / Math.log(13)));
}

function Listener() {
  return <svg className="listener" viewBox="-32 -32 64 64" fill="none" stroke="currentColor" strokeWidth="1.6">
    <path d="M-18 1C-18-20-7-16-3-21L0-25 3-21C7-16 18-20 18 1Q18 23 0 23T-18 1Z"
      fill="currentColor" fillOpacity=".07" strokeOpacity=".38"/>
    <path d="M-24 2C-24-12 24-12 24 2M-24 1C-24-5 24-5 24 1"/>
    {[-1,1].map(s => <g key={s} transform={'scale('+s+' 1)'}>
      <rect x="17" y="-8" width="9" height="20" rx="4" fill="var(--bg-page)"/>
      <path d="M21-7V11M27-4Q32 2 27 8"/>
    </g>)}
  </svg>;
}

export function SpatialRadar({ tracks, paramTimeline, radarStepS, currentTime, isPlaying, theme }: SpatialRadarProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useCanvasSize(ref);
  const [collapsed, setCollapsed] = useState(false);
  const step = radarStepS || .1;
  const channels = useMemo(() => {
    const frames = new Map(tracks.map(t => [t.id, new Map<number, RadarFrame>()]));
    for (const f of paramTimeline) {
      if (f.active) frames.get(f.track_id)?.set(Math.round(f.t_s / step), f);
    }
    return tracks.map(track => {
      const map = frames.get(track.id)!;
      return { track, map, first: map.values().next().value };
    }).sort((a,b) => Object.keys(names).indexOf(a.track.type) - Object.keys(names).indexOf(b.track.type));
  }, [paramTimeline, tracks, step]);

  const sources = useMemo(() => channels.map(({track,map,first}) => {
    const idx = Math.floor(currentTime / step);
    const now = map.get(idx);
    // Outline the first position on the paused opening frame, including delayed entries.
    const preview = !now && !isPlaying && currentTime === 0 ? first : undefined;
    const at = (t: number) => {
      const i = Math.floor(t / step);
      const a = map.get(i);
      const b = map.get(i+1);
      if (!a || !b || a.event_id !== b.event_id) return a;
      const frac = t / step - i;
      const az = a.azimuth_deg + frac * ((b.azimuth_deg - a.azimuth_deg + 540) % 360 - 180);
      return { ...a, azimuth_deg: (az + 540) % 360 - 180,
        distance_m: a.distance_m + frac * (b.distance_m - a.distance_m) };
    };
    const trail: RadarFrame[] = [];
    if (now) for (let j = 0; j < 48; j++) {
      const f = at(currentTime - j / 24);
      if (!f || f.event_id !== now.event_id) break;
      trail.push(f);
    }
    return { track, frame: trail[0] ?? preview, preview, trail };
  }), [channels, step, currentTime, isPlaying]);

  useLayoutEffect(() => {
    const ctx = ref.current?.getContext('2d');
    const { width, height, dpr } = size;
    if (!ctx || !width || !height) return;
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue('--text-primary');
    const r = Math.min(width, height) / 2 - 30;
    if (r < 10) return;
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,width,height);
    ctx.save();
    ctx.translate(width/2,height/2);
    const circle = (x: number, y: number, radius: number) => {
      ctx.beginPath();
      ctx.arc(x,y,radius,0,2*Math.PI);
    };
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.lineWidth = .8;
    for (let i = 1; i <= 5; i++) {
      ctx.globalAlpha = i === 5 ? .32 : .15;
      ctx.setLineDash(i % 2 === 0 ? [2,3] : []);
      circle(0,0,r*i/5);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = (r < 120 ? 10 : 11) + 'px Consolas, monospace';
    for (let angle = -180; angle < 180; angle++) {
      const major = angle % 45 === 0;
      const mid = angle % 5 === 0;
      ctx.globalAlpha = major ? .78 : mid ? .48 : .21;
      ctx.beginPath();
      ctx.moveTo(...point(angle, r + 3));
      ctx.lineTo(...point(angle, r + (major ? 13 : mid ? 9 : 5)));
      ctx.stroke();
      if (!major) continue;
      const label = angle === 90 ? 'R' : angle === -90 ? 'L' : (angle === -180 ? 180 : angle) + '°';
      ctx.fillText(label, ...point(angle, r + 23));
      ctx.globalAlpha = angle % 90 ? .07 : .18;
      ctx.beginPath();
      ctx.moveTo(...point(angle,r*.2));
      ctx.lineTo(...point(angle,r));
      ctx.stroke();
    }
    for (const { track, frame, preview, trail } of sources) {
      if (!frame) continue;
      const color = css.getPropertyValue('--track-' + track.type).trim();
      const [x,y] = position(frame,r);
      ctx.strokeStyle = color;
      ctx.lineCap = 'round';
      for (let i=trail.length-1; i>0; i--) {
        ctx.globalAlpha = .72 * (1-i/trail.length);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(...position(trail[i], r));
        ctx.lineTo(...position(trail[i-1], r));
        ctx.stroke();
      }
      const glow = ctx.createRadialGradient(x,y,0,x,y,r*.27);
      glow.addColorStop(0,color);
      glow.addColorStop(1,color+'00');
      ctx.fillStyle = glow;
      ctx.globalAlpha = preview ? .16 : .35;
      circle(x,y,r*.27);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.globalAlpha = .52;
      circle(x,y,10);
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = color;
      circle(x,y,4.5);
      if (preview) ctx.stroke(); else ctx.fill();
    }
    ctx.restore();
  }, [size, sources, theme]);

  const main = sources.filter(s => s.frame && !s.preview)
    .sort((a,b) => a.frame.distance_m - b.frame.distance_m)[0];
  const pan = main ? Math.sin(main.frame.azimuth_deg * radians) : 0;
  return <section aria-label="空间声源分布" className="field" data-collapsed={collapsed}
    data-pan={isPlaying && Math.abs(pan) > .08 ? (pan < 0 ? 'left' : 'right') : undefined}>
    <button className="fold" aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}>
      {collapsed ? '展开声场' : '收起声场'} <ChevronDown size={14}/>
    </button>
    <div className="radar">
      <canvas ref={ref} aria-label="俯视声场，正前方为零度"/>
      <Listener/>
    </div>
    <div className="sources">
      <div className="source-header"><span>声源</span><span>AZ</span><span>DIST</span></div>
      {sources.map(({track,frame,preview}) =>
        <div key={track.id} className="source" style={{'--voice':'var(--track-'+track.type+')'} as React.CSSProperties}>
          <span title={track.label || track.id}><i className={frame && !preview ? 'live' : ''}/>{names[track.type]}</span>
          <code>{frame ? Math.round(frame.azimuth_deg)+'°' : '—'}</code>
          <code>{frame ? frame.distance_m.toFixed(2)+'m' : '—'}</code>
          <small>{track.label || track.id}{preview && <> · <code>{formatTime(preview.t_s)}</code> 进入</>}</small>
        </div>)}
    </div>
  </section>;
}
