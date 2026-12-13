import { useEffect, useRef } from 'react';

export interface VersionProps {
  currentVersion: number;
  latestVersion: number;
  disabled: boolean;
  onSelectVersion: (version: number) => void;
}

export function VersionToggle({ currentVersion, latestVersion, disabled, onSelectVersion }: VersionProps) {
  const active = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const button = active.current;
    const bar = button?.parentElement;
    if (!bar || !button) return;
    const observer = new ResizeObserver(() => {
      bar.scrollLeft = button.offsetLeft - (bar.clientWidth - button.clientWidth) / 2;
    });
    observer.observe(bar);
    return () => observer.disconnect();
  }, [currentVersion, latestVersion]);
  return <div role="group" aria-label="切换版本" className="versions">
    {Array.from({ length: latestVersion }, (_, i) => i + 1).map(v =>
      <button key={v} ref={v === currentVersion ? active : null} aria-pressed={v === currentVersion}
        disabled={disabled} onClick={() => onSelectVersion(v)}>v{v}</button>)}
  </div>;
}
