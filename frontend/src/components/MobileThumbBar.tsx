import { Flag, Pause, Play, RotateCcw, RotateCw } from 'lucide-react';
import { VersionToggle, type VersionProps } from './VersionToggle';

interface TransportProps {
  isPlaying: boolean;
  onTogglePlay: () => void;
  onSeekRelative: (delta: number) => void;
}

export function Transport({ isPlaying, onTogglePlay, onSeekRelative }: TransportProps) {
  return <div className="transport">
    <button className="skip" aria-label="后退 5 秒" onClick={() => onSeekRelative(-5)}><RotateCcw/>5</button>
    <button className="play" aria-label={isPlaying ? '暂停播放' : '开始播放'} onClick={onTogglePlay}>
      {isPlaying ? <Pause fill="currentColor"/> : <Play fill="currentColor"/>}
    </button>
    <button className="skip" aria-label="前进 5 秒" onClick={() => onSeekRelative(5)}><RotateCw/>5</button>
  </div>;
}

export function Mark({ onMark, disabled }: { onMark: () => void; disabled: boolean }) {
  return <button className="mark" onClick={onMark} disabled={disabled}><Flag size={16}/>标记刚才 5 秒</button>;
}

export function MobileThumbBar({ version, mark, ...transport }: TransportProps & { version: VersionProps; mark?: () => void }) {
  return <div className="mobile-dock">
    {mark && <Mark onMark={mark} disabled={version.disabled}/>}
    <div className="capsule"><Transport {...transport}/><VersionToggle {...version}/></div>
  </div>;
}
