import { memo, useEffect, useState } from 'react';
import { History, SlidersHorizontal } from 'lucide-react';
import { fetchVersionMetadata } from '../api/client';
import type { EditRecord, TagConfig, VersionMetadata } from '../api/types';
import { formatTime } from '../utils/format';

interface Props {
  metadata: VersionMetadata;
  tags: TagConfig[];
  onSeek: (time: number) => void;
}

type Score = VersionMetadata['score'];
function readPath(score: Score | undefined, path: string): unknown {
  const [id, ...parts] = path.split('.');
  let value: unknown = score?.tracks.find(t => t.id === id);
  for (const part of parts) {
    if (!value || typeof value !== 'object') return undefined;
    const event = /^events\[(.+)\]$/.exec(part);
    value = event ? (value as Score['tracks'][number]).events?.find(e => e.id === event[1])
      : (value as Record<string, unknown>)[part];
  }
  return value;
}

const params: Record<string, [string,string]> = {
  lowpass_hz: ['LPF','kHz'], highpass_hz: ['HPF','Hz'], gain_db: ['GAIN','dB'],
  high_shelf_db: ['HI SHELF','dB'], low_shelf_db: ['LO SHELF','dB'], distance_m: ['DIST','m'],
  azimuth_deg: ['AZ','°'], density_hz: ['DENS','Hz'],
};
function display(value: unknown, unit: string) {
  if (value === null && unit === 'kHz') return '∞';
  if (typeof value !== 'number') return '—';
  return unit === 'kHz' ? (value / 1000).toFixed(1) : String(+value.toFixed(3));
}

function changes(edits: EditRecord[], base?: Score) {
  const values = new Map<string, unknown>();
  return edits.map(edit => {
    const ops = edit.args?.edits ?? [edit];
    return { edit, rows: ops.map((op, i) => {
      const args: Record<string, unknown> = op.args ?? {};
      const path = String(args.path ?? '');
      const key = path.split('.').pop()!;
      const [label, unit] = params[key] ?? [key, ''];
      const old = values.has(path) ? values.get(path) : readPath(base, path);
      values.set(path, args.value);
      if (typeof args.value !== 'number') {
        return <div key={i} className="change">{op.op === 'replace_asset' ? '更换声音素材' :
          key === 'motion' ? '更新空间轨迹' : label || op.op}</div>;
      }
      return <div key={i} title={path} className="change">
        <span>{label}</span><span>{display(old, unit)}</span>→<b>{display(args.value, unit)} {unit}</b>
      </div>;
    })};
  }).reverse();
}

export const EvolutionHistory = memo(function EvolutionHistory({ metadata, tags, onSeek }: Props) {
  const { score, edits, feedback } = metadata;
  const [base, setBase] = useState<Score>();
  const id = score.meta.id;
  const needBase = edits.length > 0;
  useEffect(() => {
    if (!needBase) return;
    let live = true;
    // Edit logs contain absolute targets. Replay them against v1 for real before values.
    void fetchVersionMetadata(id, 1).then(data => {
      if (live) setBase(data.score);
    }).catch(() => {});
    return () => { live = false; };
  }, [id, needBase]);
  const history = changes(edits, base?.meta.id === id ? base : undefined);
  const labels = new Map(tags.map(t => [t.id, t.label]));
  const linked = new Set(edits.map(e => e.args?.feedback_id));
  return <>
    <div className="section-title"><History size={17}/><h2>版本演化</h2><code>v{score.meta.version}</code></div>
    <ol className="history">
      {history.map(({edit, rows}, i) => {
        const fb = feedback.find(f => f.feedback_id === edit.args?.feedback_id);
        const summary = edit.args?.summary || edit.reason;
        return <li key={i}>
          <div className="version-name"><code>v{edit.to_version}</code>
            <span>{edit.actor === 'user' ? '手动调整' : '听感反馈'}</span>
            {fb && fb.t_start !== null && fb.t_end !== null &&
              <button onClick={() => onSeek(fb.t_start!)}>{formatTime(fb.t_start)}–{formatTime(fb.t_end)}</button>}
          </div>
          {fb && <p className={fb.polarity}>{fb.tags.map(t => labels.get(t) ?? t).join(' · ')}</p>}
          {rows}
          {summary && <details><summary>调整说明</summary>
            <p>{summary}</p>{edit.args?.edits?.map((op,j) =>
              <p key={j}><code>{op.target_track_id}</code> {op.rationale}</p>)}</details>}
        </li>;
      })}
      <li><div className="version-name"><code>v1</code>初始场景</div>
        {!history.length && <p>在波形上拖选一段声音，告诉我们哪里需要调整。新版本的参数变化会显示在这里。</p>}
      </li>
    </ol>
    <div className="section-title"><SlidersHorizontal size={16}/><h2>音轨增益</h2><code>dB</code></div>
    <div className="mix">
      {metadata.tracks.map(t => {
        const gain = readPath(score,t.id+'.params.gain_db');
        return <div key={t.id} style={{'--voice':'var(--track-'+t.type+')'} as React.CSSProperties}>
          <div className="mix-name"><i/>{t.label || t.id}<code>{display(gain,'dB')}</code></div>
          {typeof gain === 'number' && <div className="meter">
            <b style={{width:Math.max(0,Math.min(100,(gain+60)/72*100))+'%'}}/>
          </div>}
        </div>;
      })}
      <div className="scale"><span>−60</span><span>−36</span><span>−12</span><span>+12</span></div>
    </div>
    {feedback.some(f => !linked.has(f.feedback_id)) && <section className="anchors"><h2>听感记录</h2>
      {feedback.filter(f => !linked.has(f.feedback_id)).reverse().map(f =>
        <button key={f.feedback_id} className={f.polarity} disabled={f.t_start === null}
          onClick={() => onSeek(f.t_start!)}>
          <code>{f.t_start === null ? '全段' : formatTime(f.t_start)}</code>
          {f.tags.map(t => labels.get(t) ?? t).join(' · ') || f.comment || (f.overall_rating ? f.overall_rating + ' / 7' : '已记录')}
        </button>)}
    </section>}
  </>;
});
