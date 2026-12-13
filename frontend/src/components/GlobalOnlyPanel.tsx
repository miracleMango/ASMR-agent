import { useState } from 'react';
import { Rating } from './FeedbackDrawer';
import type { FeedbackPolarity } from '../api/types';

interface GlobalOnlyPanelProps {
  onSubmit: (data: {
    overallRating: number | null;
    comment: string;
    polarity: FeedbackPolarity;
  }) => Promise<void>;
  submitting: boolean;
  progressText: string | null;
  errorText: string | null;
}

export function GlobalOnlyPanel({
  onSubmit,
  submitting,
  progressText,
  errorText,
}: GlobalOnlyPanelProps) {
  const [overallRating, setOverallRating] = useState<number | null>(null);
  const [comment, setComment] = useState('');

  const canSubmit = !submitting && (overallRating !== null || comment.trim().length > 0);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    const polarity: FeedbackPolarity =
      overallRating !== null && overallRating >= 5
        ? 'positive'
        : overallRating !== null && overallRating <= 4
          ? 'negative'
          : 'mixed';
    await onSubmit({ overallRating, comment: comment.trim(), polarity });
    setOverallRating(null);
    setComment('');
  };

  return (
    <form className="global" onSubmit={handleSubmit}>
      <h2>整体听感评价</h2>
      <fieldset disabled={submitting}>
        <Rating value={overallRating} change={setOverallRating}/>
        <label>补充说明 <small>可选</small>
          <textarea rows={4} value={comment} onChange={e => setComment(e.target.value)} placeholder="描述整段音频的听感…"/>
        </label>
      </fieldset>
      {errorText && <p role="alert" className="error">{errorText}</p>}
      {progressText && <p role="status">{progressText}</p>}
      <button className="primary" disabled={!canSubmit}>{submitting ? '正在提交…' : '提交整体评价'}</button>
    </form>
  );
}
