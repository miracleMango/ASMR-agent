import { Check, ChevronDown, Plus } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { RunSummary } from '../api/types';
import { formatTime } from '../utils/format';

interface Props {
  runs: RunSummary[];
  active: RunSummary | null;
  select: (id: string) => void;
  create?: () => void;
  disabled: boolean;
}

export function SceneMenu({ runs, active, select, create, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const dismiss = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('pointerdown', dismiss);
    return () => document.removeEventListener('pointerdown', dismiss);
  }, [open]);

  function close() {
    setOpen(false);
    trigger.current?.focus();
  }

  return <div ref={root} className="scenes"
    onBlur={e => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}
    onKeyDown={e => {
      if (e.key === 'Escape') close();
      if (!open || !['ArrowDown','ArrowUp'].includes(e.key)) return;
      e.preventDefault();
      const items = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('.menu button'));
      const index = items.indexOf(document.activeElement as HTMLButtonElement);
      items[(index + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length]?.focus();
    }}>
    <button ref={trigger} className="menu-trigger" disabled={disabled} aria-expanded={open}
      aria-label="切换场景" onClick={() => setOpen(!open)}>
      <span>{active ? active.prompt.split(/[，。！？,！]/)[0] || active.prompt : '场景库'}</span><ChevronDown size={15}/>
    </button>
    {open && <div className="menu">
      {create && <button className="new" onClick={() => { close(); create(); }}><Plus size={16}/>新建场景</button>}
      <div className="scene-list">
        {runs.map(r => <button key={r.score_id} title={r.prompt} aria-current={r === active}
          onClick={() => { close(); select(r.score_id); }}>
          {r === active ? <Check size={15}/> : <i/>}
          <span>{r.prompt}</span><code>{formatTime(r.duration_s)}</code><code>v{r.latest_version}</code>
        </button>)}
      </div>
    </div>}
  </div>;
}
