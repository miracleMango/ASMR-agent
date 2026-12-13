import { useCallback, useEffect, useLayoutEffect, useState } from 'react';
import type { ThemeName } from '../api/types';

const STORAGE_KEY = 'asmr-agent-theme';

function readInitialTheme(): ThemeName {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'lab' || saved === 'midnight') return saved;
  } catch {
    // ignore storage access errors
  }
  return 'midnight';
}

function applyThemeToDocument(theme: ThemeName) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.removeProperty('background-color');
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (meta) {
    meta.content = theme === 'lab' ? 'light' : 'dark';
  }
}

export function useTheme() {
  const [theme, setThemeState] = useState<ThemeName>(readInitialTheme);

  useLayoutEffect(() => {
    applyThemeToDocument(theme);
  }, [theme]);

  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key === STORAGE_KEY && (event.newValue === 'midnight' || event.newValue === 'lab')) {
        setThemeState(event.newValue);
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const setTheme = useCallback((next: ThemeName) => {
    setThemeState(next);
    applyThemeToDocument(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // ignore storage errors while still applying theme
    }
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme(theme === 'midnight' ? 'lab' : 'midnight');
  }, [theme, setTheme]);

  return { theme, setTheme, toggleTheme };
}
