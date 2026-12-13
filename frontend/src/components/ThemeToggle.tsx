import { Moon, Sun } from 'lucide-react';
import type { ThemeName } from '../api/types';

export function Brand() {
  return <div className="brand">
    <svg aria-hidden="true" viewBox="0 0 34 28" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round">
      <path d="M2 12v4m5-9v14M12 3v22m5-16v10m5-14v18m5-14v10m5-7v4"/>
    </svg>
    <span>ASMR<span>Agent</span></span>
  </div>;
}

export function ThemeToggle({ theme, onToggle }: { theme: ThemeName; onToggle: () => void }) {
  const dark = theme === 'midnight';
  const label = dark ? '切换到浅色主题' : '切换到深色主题';
  return <button className="icon theme" onClick={onToggle} title={label} aria-label={label}>
    {dark ? <Sun size={18} /> : <Moon size={18} />}
  </button>;
}
