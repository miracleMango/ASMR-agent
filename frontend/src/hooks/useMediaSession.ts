import { useEffect } from 'react';

interface MediaSessionOptions {
  title: string;
  version: number | null;
  isPlaying: boolean;
  onPlay: () => void;
  onPause: () => void;
  onSeekRelative: (delta: number) => void;
  onSeekTo: (time: number) => void;
}

export function useMediaSession({
  title,
  version,
  isPlaying,
  onPlay,
  onPause,
  onSeekRelative,
  onSeekTo,
}: MediaSessionOptions) {
  useEffect(() => {
    if (!('mediaSession' in navigator)) return;
    try {
      navigator.mediaSession.metadata = new MediaMetadata({
        title: title || 'ASMRAgent',
        artist: version ? `ASMRAgent · v${version}` : 'ASMRAgent',
        album: 'Personalized Binaural ASMR',
      });
    } catch {
      // ignore unsupported MediaMetadata
    }
  }, [title, version]);

  useEffect(() => {
    if (!('mediaSession' in navigator)) return;
    try {
      navigator.mediaSession.playbackState = isPlaying ? 'playing' : 'paused';
    } catch {
      // ignore
    }
  }, [isPlaying]);

  useEffect(() => {
    if (!('mediaSession' in navigator)) return;
    const ms = navigator.mediaSession;
    const setHandler = (action: MediaSessionAction, handler: MediaSessionActionHandler | null) => {
      try {
        ms.setActionHandler(action, handler);
      } catch {
        // unsupported action in this browser
      }
    };
    setHandler('play', onPlay);
    setHandler('pause', onPause);
    setHandler('seekbackward', () => onSeekRelative(-5));
    setHandler('seekforward', () => onSeekRelative(5));
    setHandler('seekto', (details) => {
      if (typeof details.seekTime === 'number') onSeekTo(details.seekTime);
    });
    return () => {
      setHandler('play', null);
      setHandler('pause', null);
      setHandler('seekbackward', null);
      setHandler('seekforward', null);
      setHandler('seekto', null);
    };
  }, [onPlay, onPause, onSeekRelative, onSeekTo]);
}
