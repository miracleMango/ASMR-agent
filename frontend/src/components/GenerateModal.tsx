import { useEffect, useId, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { fetchJob, startGenerate } from '../api/client';

interface GenerateModalProps {
  open: boolean;
  onClose: () => void;
  onGenerated: (scoreId: string, version: number) => void;
}

const PRESETS = [
  '深夜雨窗边，轻柔中文耳语伴随缓慢翻书声，左右耳轻移，助眠放松',
  '温暖壁炉旁，柔和耳语配合木质轻敲与刷子扫耳，近场环绕',
  '安静图书馆夜晚，轻声细语与细腻写字沙沙声，远距离柔和雨声底噪',
];

export function GenerateModal({ open, onClose, onGenerated }: GenerateModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [prompt, setPrompt] = useState(PRESETS[0]);
  const [durationS, setDurationS] = useState(60);
  const [busy, setBusy] = useState(false);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const handleClose = () => {
      dialog.returnValue = '';
      onClose();
    };
    dialog.addEventListener('close', handleClose);

    let cleanupFallback: (() => void) | undefined;
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const isOutside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      const onDown = (e: PointerEvent) => {
        pressedOutside = isOutside(e);
      };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && isOutside(e) && !busy) dialog.close();
      };
      dialog.addEventListener('pointerdown', onDown);
      dialog.addEventListener('pointerup', onUp);
      cleanupFallback = () => {
        dialog.removeEventListener('pointerdown', onDown);
        dialog.removeEventListener('pointerup', onUp);
      };
    }

    return () => {
      dialog.removeEventListener('close', handleClose);
      cleanupFallback?.();
    };
  }, [onClose, busy]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim() || busy) return;
    setBusy(true);
    setErrorText(null);
    setStatusText('已提交生成任务，等待规划乐谱…');
    try {
      const { job_id } = await startGenerate({ prompt: prompt.trim(), duration_s: durationS });
      for (;;) {
        await new Promise((r) => setTimeout(r, 900));
        const job = await fetchJob(job_id);
        setStatusText(job.message);
        if (job.status === 'done' && job.score_id && job.version) {
          await onGenerated(job.score_id, job.version);
          onClose();
          break;
        }
        if (job.status === 'error') {
          setErrorText(job.message);
          break;
        }
      }
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : '生成任务提交失败');
    } finally {
      setBusy(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      onCancel={event => { if (busy) event.preventDefault(); }}
      aria-labelledby={titleId}
      className="native-dialog modal-dialog"
      {...({ closedby: busy ? 'none' : 'any' } as Record<string, string>)}
    >
      <form onSubmit={handleSubmit}>
        <header><h2 id={titleId}>新建场景</h2>
          <button type="button" disabled={busy} onClick={onClose} aria-label="关闭新建弹窗" className="icon"><X size={18}/></button>
        </header>
        <fieldset disabled={busy}>
          <label>场景提示词<textarea rows={4} required value={prompt} onChange={e => setPrompt(e.target.value)}/></label>
          <div className="presets">
            {['深夜雨窗','壁炉轻敲','安静图书馆'].map((label,i) => <button key={i} type="button"
              onClick={() => setPrompt(PRESETS[i])} aria-pressed={prompt === PRESETS[i]}>{label}</button>)}
          </div>
          <label className="length">音频时长
            <input type="range" min={20} max={180} step={10} value={durationS} onChange={e => setDurationS(Number(e.target.value))}/>
            <code>{durationS}s</code>
          </label>
        </fieldset>
        <footer>
          {busy && <p role="status">{statusText}</p>}
          {errorText && <p role="alert" className="error">{errorText}</p>}
          <button className="primary" disabled={busy || !prompt.trim()}>{busy ? '正在生成…' : '生成双耳场景'}</button>
        </footer>
      </form>
    </dialog>
  );
}
