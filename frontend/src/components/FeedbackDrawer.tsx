import { useEffect, useId, useRef, useState } from 'react';
import { Minus, Plus, X } from 'lucide-react';
import type { FeedbackPolarity, TagConfig } from '../api/types';
import { clamp, formatTimePrecise } from '../utils/format';

interface FeedbackDrawerProps {
  open: boolean;
  onClose: () => void;
  tStart: number;
  tEnd: number;
  durationS: number;
  onAdjustRange: (start: number, end: number) => void;
  tags: TagConfig[];
  onTagClickTelemetry: (tagId: string, selected: boolean) => void;
  onSubmit: (data: {
    tStart: number;
    tEnd: number;
    tags: string[];
    polarity: FeedbackPolarity;
    overallRating: number | null;
    comment: string;
  }) => Promise<void>;
  submitting: boolean;
  progressText: string | null;
  errorText: string | null;
}

export function FeedbackDrawer({
  open,
  onClose,
  tStart,
  tEnd,
  durationS,
  onAdjustRange,
  tags,
  onTagClickTelemetry,
  onSubmit,
  submitting,
  progressText,
  errorText,
}: FeedbackDrawerProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [overallRating, setOverallRating] = useState<number | null>(null);
  const [comment, setComment] = useState('');

  // Sync open prop with native <dialog> showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Native close event + fallback light-dismiss for browsers without closedby="any"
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
        if (pressedOutside && isOutside(e) && !submitting) {
          dialog.close();
        }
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
  }, [onClose, submitting]);

  // Reset form when opening a fresh drawer
  useEffect(() => {
    if (open) {
      setSelectedTags([]);
      setOverallRating(null);
      setComment('');
    }
  }, [open]);

  const toggleTag = (tagId: string) => {
    const exists = selectedTags.includes(tagId);
    onTagClickTelemetry(tagId, !exists);
    setSelectedTags(exists ? selectedTags.filter(id => id !== tagId) : [...selectedTags, tagId]);
  };

  const adjustStart = (delta: number) => {
    const nextStart = Number(clamp(tStart + delta, 0, Math.max(0, tEnd - 0.5)).toFixed(2));
    onAdjustRange(nextStart, tEnd);
  };

  const adjustEnd = (delta: number) => {
    const nextEnd = Number(clamp(tEnd + delta, Math.min(durationS, tStart + 0.5), durationS).toFixed(2));
    onAdjustRange(tStart, nextEnd);
  };

  const negTags = tags.filter((t) => t.polarity === 'negative');
  const posTags = tags.filter((t) => t.polarity === 'positive');

  const computePolarity = (): FeedbackPolarity => {
    const picked = tags.filter((t) => selectedTags.includes(t.id));
    const hasNeg = picked.some((t) => t.polarity === 'negative');
    const hasPos = picked.some((t) => t.polarity === 'positive');
    if (hasNeg && !hasPos) return 'negative';
    if (hasPos && !hasNeg) return 'positive';
    if (overallRating !== null && overallRating >= 5 && !hasNeg) return 'positive';
    if (overallRating !== null && overallRating <= 4 && !hasPos) return 'negative';
    return 'mixed';
  };

  const canSubmit = !submitting && (selectedTags.length > 0 || overallRating !== null || comment.trim().length > 0);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    await onSubmit({
      tStart,
      tEnd,
      tags: selectedTags,
      polarity: computePolarity(),
      overallRating,
      comment: comment.trim(),
    });
  };

  return (
    <dialog
      ref={dialogRef}
      onCancel={event => { if (submitting) event.preventDefault(); }}
      aria-labelledby={titleId}
      className="native-dialog sheet-dialog"
      {...({ closedby: submitting ? 'none' : 'any' } as Record<string, string>)}
    >
      <form onSubmit={handleSubmit}>
        <header><h2 id={titleId}>片段听感反馈</h2>
          <button type="button" className="icon" disabled={submitting} onClick={onClose} aria-label="关闭反馈抽屉"><X size={18}/></button>
        </header>
        <fieldset disabled={submitting}>
          <div className="adjust">
            {([['起点',tStart,adjustStart], ['终点',tEnd,adjustEnd]] as const).map(([label,t,adjust]) =>
              <div key={label}>{label}微调
                <div>
                  <button type="button" onClick={() => adjust(-1)} aria-label={label+'提前 1 秒'}><Minus size={15}/></button>
                  <code>{formatTimePrecise(t)}</code>
                  <button type="button" onClick={() => adjust(1)} aria-label={label+'延后 1 秒'}><Plus size={15}/></button>
                </div>
              </div>)}
          </div>
          <div>听感标签 <small>可多选</small>
            {[negTags, posTags].map((group,i) => <div className="tag-group" key={i}>
              {group.map(tag => <button key={tag.id} className={'tag '+tag.polarity} type="button"
                aria-pressed={selectedTags.includes(tag.id)} onClick={() => toggleTag(tag.id)}>{tag.label}</button>)}
            </div>)}
          </div>
          <Rating value={overallRating} change={setOverallRating}/>
          <label>补充说明 <small>可选</small>
            <textarea rows={2} value={comment} onChange={e => setComment(e.target.value)}
              placeholder="希望翻书声再柔和一点…"/>
          </label>
        </fieldset>
        <footer>
          {errorText && <p role="alert" className="error">{errorText}</p>}
          {progressText && <p role="status">{progressText}</p>}
          <button className="primary" disabled={!canSubmit}>{submitting ? '正在提交…' : '提交听感反馈'}</button>
        </footer>
      </form>
    </dialog>
  );
}

export function Rating({ value, change }: { value: number | null; change: (v: number | null) => void }) {
  return <div>整体舒适度 <small>1 很不舒服 · 7 极度放松</small>
    <div className="rating" role="group" aria-label="整体舒适度">
      {[1,2,3,4,5,6,7].map(v => <button key={v} type="button" aria-pressed={value === v}
        onClick={() => change(v === value ? null : v)}>{v}</button>)}
    </div>
  </div>;
}
