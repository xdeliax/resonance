import { useEffect, useRef, useState, type ChangeEvent } from 'react';
import { Pause, Play } from 'lucide-react';
import { type ArtworkSettings } from './artwork';
import { LocalAudioTrack, type AudioFeatures } from './audio';
import { sha256Hex, validateMatchingAnalysis, type AudioAnalysis } from './analysis';
import { analyzeAudioInBrowser } from './clientAnalysis';
import { analyzeCover, type CoverVisualProfile } from './coverProfile';
import { CoverProfilePreview } from './CoverProfilePreview';
import { FlowStudyArtwork } from './flowStudy';
import { ResonanceStudyArtwork, type ResonanceDiagnostics } from './resonanceStudy';
import { PhysicalPlateArtwork, type PhysicalPlateDiagnostics } from './physicalPlate';
import { DEFAULT_PLATE, type PlateParameters } from './physicalPlateModel';
import { LandingPage, type LibraryTrack } from './LandingPage';
import './landing.css';
import { Flow04Artwork } from './flow04Scene';
import type { Flow04Diagnostics } from './flow04Motion';
import { LoomArtwork } from './loomScene';
import { HorizonArtwork } from './horizonScene';
import { OpticsArtwork } from './opticsScene';
import { MonumentArtwork } from './monumentScene';
import {
  DEFAULT_PLATE_MOTION_TUNABLES,
  FinalArtwork,
  VOID_OUTER_HEX,
  type PlateMotionTunables,
} from './finalScene';

const TEST_PRESETS = {
  strokes: {
    title: 'The Adults Are Talking',
    artist: 'THE STROKES',
    coverUrl: '/assets/cover1.jpeg',
    coverAlt: 'The Adults Are Talking cover art',
    audioUrl: '/assets/strokes-adults-are-talking.mp3',
    filename: 'strokes-adults-are-talking.mp3',
  },
  nirvana: {
    title: 'Smells Like Teen Spirit',
    artist: 'NIRVANA',
    coverUrl: '/assets/nirvana-cover.jpg',
    coverAlt: 'Nirvana Nevermind cover art',
    audioUrl: '/assets/nirvana-teen-spirit.mp3',
    filename: 'nirvana-teen-spirit.mp3',
  },
  dtmf: {
    title: 'DtMF', artist: 'BAD BUNNY', coverUrl: '/assets/dtmf-cover.jpg',
    coverAlt: 'Debí Tirar Más Fotos album cover', audioUrl: '/assets/bad-bunny-dtmf.mp3', filename: 'bad-bunny-dtmf.mp3',
  },
  starburster: {
    title: 'Starburster', artist: 'FONTAINES D.C.', coverUrl: '/assets/starburster-cover.jpg',
    coverAlt: 'Romance album cover', audioUrl: '/assets/fontaines-starburster.mp3', filename: 'fontaines-starburster.mp3',
  },
} as const;

const initialSettings: ArtworkSettings = { movement: 1.25, speed: 1, particleSize: 2, mouseForce: 0.2, flowStrength: 0.8, persistence: 0.94, ribbonThickness: 1, audioInfluence: 1.5 };
const FLOW04_PASSAGE_LEAD_IN = 74;

function formatClock(seconds: number) {
  const whole = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(whole / 60);
  const secs = whole % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export default function App() {
  const mountRef = useRef<HTMLDivElement>(null);
  const audioElementRef = useRef<HTMLAudioElement>(null);
  const artworkRef = useRef<FlowStudyArtwork | ResonanceStudyArtwork | PhysicalPlateArtwork | Flow04Artwork | LoomArtwork | HorizonArtwork | OpticsArtwork | MonumentArtwork | FinalArtwork | null>(null);
  const audioTrackRef = useRef<LocalAudioTrack | null>(null);
  const [paused, setPaused] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [audioName, setAudioName] = useState<string | null>(null);
  const [audioArtist, setAudioArtist] = useState('THE STROKES');
  const [page, setPage] = useState<'landing' | 'artwork'>(() =>
    window.location.pathname.replace(/\/$/, '') === '/canvas' ? 'artwork' : 'landing');
  const [loadingTrack, setLoadingTrack] = useState(false);
  const [coverUrl, setCoverUrl] = useState('/assets/cover1.jpeg');
  const [coverName, setCoverName] = useState('ORIGINAL COVER');
  const [coverProfile, setCoverProfile] = useState<CoverVisualProfile | null>(null);
  const [mode, setMode] = useState<'final' | 'monument' | 'optics' | 'horizon' | 'flow04' | 'loom' | 'flow' | 'resonance' | 'physical'>('final');
  const [debugOpen, setDebugOpen] = useState(false);
  const [freezeTimeSec, setFreezeTimeSec] = useState(48);
  const [frozenAll, setFrozenAll] = useState(false);
  const resumeAudioOnUnfreezeRef = useRef(false);
  const [plateMotionTunables, setPlateMotionTunables] = useState<PlateMotionTunables>({ ...DEFAULT_PLATE_MOTION_TUNABLES });
  const [playbackClock, setPlaybackClock] = useState({ current: 0, duration: 0 });
  const titleRef = useRef<HTMLHeadingElement>(null);
  const [titleLayout, setTitleLayout] = useState<{ fontSize: number | null; wrap: boolean }>({ fontSize: null, wrap: false });
  const audioFileRef = useRef<File | null>(null);
  const presetFilesRef = useRef<Partial<Record<keyof typeof TEST_PRESETS, File>>>({});
  const autoLoadedRef = useRef(false);
  const analysisPromiseRef = useRef<Promise<boolean> | null>(null);
  const selectionIdRef = useRef(0);
  const libraryAbortRef = useRef<AbortController | null>(null);
  const [audioPlaying, setAudioPlaying] = useState(false);
  const [hasStarted, setHasStarted] = useState(false);
  const [audioFeatures, setAudioFeatures] = useState<AudioFeatures>({
    bass: 0, mid: 0, high: 0, beat: 0, beatAge: 10,
    beatPulse: 0, downbeatPulse: 0, beatPhase: 0,
    rms: 0, brightness: 0, onsetStrength: 0, playbackTime: 0, analysisMapped: false,
    spectralBands: [0, 0, 0, 0, 0, 0],
    spectralPeaks: [],
  });
  const [analysis, setAnalysis] = useState<AudioAnalysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [settings, setSettings] = useState(initialSettings);
  const [resonanceDebug, setResonanceDebug] = useState<ResonanceDiagnostics | null>(null);
  const [physicalDebug, setPhysicalDebug] = useState<PhysicalPlateDiagnostics | null>(null);
  const [flow04Debug, setFlow04Debug] = useState<Flow04Diagnostics | null>(null);
  const [plateParameters, setPlateParameters] = useState<PlateParameters>({ ...DEFAULT_PLATE });
  const coverUrlRef = useRef('/assets/cover1.jpeg');

  useEffect(() => {
    const audioElement = audioElementRef.current;
    if (!audioElement) return;
    const audioTrack = new LocalAudioTrack(audioElement, setAudioFeatures);
    audioTrackRef.current = audioTrack;
    return () => {
      audioTrack.dispose();
      audioTrackRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (page !== 'artwork' || autoLoadedRef.current || audioFileRef.current || selectionIdRef.current > 0) return;
    let cancelled = false;
    const controller = new AbortController();
    const loadDefaultStrokes = async () => {
      const spec = TEST_PRESETS.strokes;
      setAudioName(spec.title);
      setAudioArtist(spec.artist);
      setLoadingTrack(true);
      try {
        let file = presetFilesRef.current.strokes ?? null;
        if (!file) {
          const response = await fetch(spec.audioUrl, { signal: controller.signal });
          if (!response.ok) return;
          const blob = await response.blob();
          if (cancelled || audioFileRef.current || selectionIdRef.current > 0) return;
          file = new File([blob], spec.filename, { type: 'audio/mpeg' });
          presetFilesRef.current.strokes = file;
        }
        const track = audioTrackRef.current;
        if (cancelled || !track || audioFileRef.current || selectionIdRef.current > 0) return;
        autoLoadedRef.current = true;
        audioFileRef.current = file;
        track.load(file);
        setLoadingTrack(false);
        await analyzeSelectedAudio(file);
      } catch {
        // Ignore abort on StrictMode cleanup or immediate track switch.
      } finally {
        if (!cancelled) setLoadingTrack(false);
      }
    };
    void loadDefaultStrokes();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [page]);

  useEffect(() => {
    let cancelled = false;
    setCoverProfile(null);
    setError(null);
    analyzeCover(coverUrl).then((profile) => {
      if (!cancelled) {
        setError(null);
        setCoverProfile(profile);
      }
    }).catch((reason: unknown) => {
      if (!cancelled) setError(reason instanceof Error ? reason.message : 'The cover could not be analyzed.');
    });
    return () => { cancelled = true; };
  }, [coverUrl]);

  const profileForRenderer = mode !== 'flow04' && coverProfile?.source === coverUrl ? coverProfile : null;
  useEffect(() => {
    const host = mountRef.current;
    if (page !== 'artwork' || !host || (mode !== 'flow04' && !profileForRenderer)) return;
    let cancelled = false;
    let artwork: FlowStudyArtwork | ResonanceStudyArtwork | PhysicalPlateArtwork | Flow04Artwork | LoomArtwork | HorizonArtwork | OpticsArtwork | MonumentArtwork | FinalArtwork | null = null;
    try {
      const created = mode === 'final' ? new FinalArtwork(host, profileForRenderer!, settings)
        : mode === 'monument' ? new MonumentArtwork(host, profileForRenderer!, settings)
        : mode === 'optics' ? new OpticsArtwork(host, coverUrl, profileForRenderer!, settings)
        : mode === 'horizon' ? new HorizonArtwork(host, profileForRenderer!, settings)
        : mode === 'flow04' ? new Flow04Artwork(host, settings)
        : mode === 'loom' ? new LoomArtwork(host, profileForRenderer!, settings)
        : mode === 'flow' ? new FlowStudyArtwork(host, profileForRenderer!, settings)
        : mode === 'resonance' ? new ResonanceStudyArtwork(host, profileForRenderer!, settings)
        : new PhysicalPlateArtwork(host, profileForRenderer!, settings);
      artwork = created;
      artworkRef.current = created;
      created.setAudioSource(audioTrackRef.current ?? undefined);
      if (created instanceof Flow04Artwork && audioElementRef.current) created.bindPlayback(audioElementRef.current, () => setAudioPlaying(false));
      created.setAnalysis(analysis);
      if (created instanceof FinalArtwork) {
        created.setShowFps(debugOpen);
        created.setPlateMotionTunables(plateMotionTunables);
      }
      if (created instanceof PhysicalPlateArtwork) created.setPlateParameters(plateParameters);
      created.setSettings(settings);
      created.setPaused(paused);
      created.load().catch((reason: unknown) => {
        if (!cancelled) {
          setError(reason instanceof Error ? reason.message : 'The artwork could not be loaded.');
          created.dispose();
          artworkRef.current = null;
        }
      });
    } catch {
      setError('WebGL could not start in this browser. Please try a browser with hardware acceleration enabled.');
    }
    return () => {
      cancelled = true;
      artwork?.dispose();
      if (artworkRef.current === artwork) artworkRef.current = null;
    };
  }, [mode, coverUrl, profileForRenderer, page]);

  useEffect(() => { artworkRef.current?.setSettings(settings); }, [settings]);
  useEffect(() => {
    if (artworkRef.current instanceof PhysicalPlateArtwork) {
      artworkRef.current.setPlateParameters(plateParameters);
    }
  }, [plateParameters]);
  useEffect(() => { artworkRef.current?.setPaused(paused); }, [paused]);
  useEffect(() => {
    if (artworkRef.current instanceof FinalArtwork) {
      artworkRef.current.setPlateMotionTunables(plateMotionTunables);
    }
  }, [plateMotionTunables, mode, profileForRenderer, page]);
  useEffect(() => {
    if (artworkRef.current instanceof FinalArtwork) {
      artworkRef.current.setShowFps(debugOpen);
    }
  }, [debugOpen, mode, profileForRenderer, page]);
  useEffect(() => {
    if (page !== 'artwork') return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) return;
      if (event.key === 'd' || event.key === 'D') {
        setDebugOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [page]);
  useEffect(() => {
    if (page !== 'artwork' || mode !== 'final') return;
    const prevBg = document.body.style.backgroundColor;
    document.body.style.backgroundColor = VOID_OUTER_HEX;
    return () => {
      document.body.style.backgroundColor = prevBg;
    };
  }, [page, mode]);
  useEffect(() => {
    if (page !== 'artwork' || mode !== 'final') return;
    const el = titleRef.current;
    if (!el) return;
    const fitTitle = () => {
      const vw = window.innerWidth;
      const targetMax = Math.max(24, Math.min(64, vw * (64 / 2400)));
      const floorSize = Math.max(22, Math.min(28, targetMax * 0.65));
      el.style.whiteSpace = 'nowrap';
      let size = targetMax;
      el.style.fontSize = `${size}px`;
      while (el.scrollWidth > el.clientWidth + 2 && size > floorSize) {
        size -= 2;
        el.style.fontSize = `${size}px`;
      }
      const needsWrap = el.scrollWidth > el.clientWidth + 2;
      if (needsWrap) el.style.whiteSpace = 'normal';
      setTitleLayout({ fontSize: size, wrap: needsWrap });
    };
    fitTitle();
    window.addEventListener('resize', fitTitle);
    return () => window.removeEventListener('resize', fitTitle);
  }, [audioName, page, mode]);
  useEffect(() => {
    artworkRef.current?.setAnalysis(analysis);
  }, [analysis, mode, profileForRenderer, page]);
  useEffect(() => {
    if (mode !== 'flow04' || page !== 'artwork') return;
    const timer = window.setInterval(() => {
      const artwork = artworkRef.current;
      if (artwork instanceof Flow04Artwork) setFlow04Debug(artwork.getDiagnostics());
    }, 250);
    return () => window.clearInterval(timer);
  }, [mode, page]);
  useEffect(() => {
    if (mode !== 'resonance' || page !== 'artwork') return;
    const timer = window.setInterval(() => {
      const artwork = artworkRef.current;
      if (artwork instanceof ResonanceStudyArtwork) setResonanceDebug(artwork.getDiagnostics());
    }, 300);
    return () => window.clearInterval(timer);
  }, [mode, page]);
  useEffect(() => {
    if (mode !== 'physical' || page !== 'artwork') return;
    const timer = window.setInterval(() => {
      const artwork = artworkRef.current;
      if (artwork instanceof PhysicalPlateArtwork) setPhysicalDebug(artwork.getDiagnostics());
    }, 300);
    return () => window.clearInterval(timer);
  }, [mode, page]);
  useEffect(() => () => {
    if (coverUrlRef.current.startsWith('blob:')) URL.revokeObjectURL(coverUrlRef.current);
    libraryAbortRef.current?.abort();
  }, []);

  useEffect(() => {
    const onPopState = () => {
      selectionIdRef.current += 1;
      libraryAbortRef.current?.abort();
      audioTrackRef.current?.pause();
      setAudioPlaying(false);
      setLoadingTrack(false);
      if (window.location.pathname.replace(/\/$/, '') === '/canvas') {
        setPage('artwork');
      } else {
        setAudioError(null);
        setPage('landing');
        if (window.location.hash) {
          window.requestAnimationFrame(() => window.requestAnimationFrame(() =>
            document.getElementById(window.location.hash.slice(1))?.scrollIntoView({ behavior: 'auto' })));
        }
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    if (mode !== 'flow04') return;
    const pauseWhenHidden = () => { if (document.hidden) { audioTrackRef.current?.pause(); setAudioPlaying(false); } };
    document.addEventListener('visibilitychange', pauseWhenHidden);
    return () => document.removeEventListener('visibilitychange', pauseWhenHidden);
  }, [mode]);

  const togglePause = async () => {
    const next = !paused;
    setPaused(next);
    if (!next) setFrozenAll(false);
    artworkRef.current?.setPaused(next);
    if (mode === 'flow04') {
      const track = audioTrackRef.current;
      if (next) {
        track?.pause();
        setAudioPlaying(false);
      } else if (track && audioFileRef.current && hasStarted && !audioElementRef.current?.ended) {
        try {
          if (artworkRef.current instanceof Flow04Artwork) artworkRef.current.preparePlayback();
          await track.play();
          setAudioPlaying(true);
        } catch (reason) {
          setAudioError(reason instanceof Error ? reason.message : 'Audio playback could not resume.');
        }
      }
    }
  };

  const toggleFreezeAll = async () => {
    const track = audioTrackRef.current;
    if (frozenAll || paused) {
      setFrozenAll(false);
      setPaused(false);
      artworkRef.current?.setPaused(false);
      if (resumeAudioOnUnfreezeRef.current && track && audioFileRef.current && !audioElementRef.current?.ended) {
        try {
          await track.play();
          setAudioPlaying(true);
        } catch (reason) {
          setAudioError(reason instanceof Error ? reason.message : 'Audio playback could not resume.');
        }
      }
      resumeAudioOnUnfreezeRef.current = false;
      return;
    }

    resumeAudioOnUnfreezeRef.current = Boolean(track?.isPlaying);
    track?.pause();
    setAudioPlaying(false);
    setPaused(true);
    setFrozenAll(true);
    artworkRef.current?.setPaused(true);
  };

  const freezeFixedMoment = () => {
    const track = audioTrackRef.current;
    const duration = track?.duration ?? analysis?.audio.durationSeconds ?? 0;
    const targetSec = duration > 0 ? Math.min(duration, Math.max(0, freezeTimeSec)) : Math.max(0, freezeTimeSec);
    resumeAudioOnUnfreezeRef.current = false;
    if (track) {
      track.pause();
      track.seek(targetSec);
      setAudioPlaying(false);
    }
    setPlaybackClock({ current: targetSec, duration });
    setPaused(true);
    setFrozenAll(true);
    if (artworkRef.current instanceof FinalArtwork) {
      artworkRef.current.freezeAtMoment(targetSec, 1.0);
    } else {
      artworkRef.current?.setPaused(true);
    }
  };

  const updateSetting = (key: keyof ArtworkSettings, value: number) => {
    const next = { ...settings, [key]: value };
    setSettings(next);
    artworkRef.current?.setSettings(next);
  };

  const updatePlate = (key: keyof PlateParameters, value: number) => {
    setPlateParameters((current) => ({ ...current, [key]: value }));
  };

  const loadCover = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (!file) return;
    const nextUrl = URL.createObjectURL(file);
    if (coverUrlRef.current.startsWith('blob:')) URL.revokeObjectURL(coverUrlRef.current);
    coverUrlRef.current = nextUrl;
    setCoverUrl(nextUrl);
    setCoverName(file.name);
    setError(null);
  };

  const loadAudio = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (!file || !audioTrackRef.current) return;
    selectionIdRef.current += 1;
    libraryAbortRef.current?.abort();
    analysisPromiseRef.current = null;
    audioFileRef.current = file;
    audioTrackRef.current.load(file);
    setAnalysis(null);
    setAnalyzing(false);
    setHasStarted(false);
    setAudioName(file.name.replace(/\.[^.]+$/, ''));
    setAudioArtist('LOCAL AUDIO');
    setAudioError(null);
    setAudioPlaying(false);
  };

  const chooseLibraryTrack = async (item: LibraryTrack) => {
    const selectionId = ++selectionIdRef.current;
    libraryAbortRef.current?.abort();
    const controller = new AbortController();
    libraryAbortRef.current = controller;
    audioTrackRef.current?.pause();
    audioFileRef.current = null;
    analysisPromiseRef.current = null;
    setAnalysis(null);
    setAnalyzing(false);
    setAudioPlaying(false);
    setHasStarted(false);
    setAudioName(item.title);
    setAudioArtist(item.artist);
    setAudioError(null);
    setLoadingTrack(true);
    try {
      const response = await fetch(`/api/library/audio?id=${encodeURIComponent(item.id)}`, { signal: controller.signal });
      if (!response.ok) {
        const result = await response.json().catch(() => ({})) as { error?: string };
        throw new Error(result.error ?? 'Could not load this track.');
      }
      const contentType = response.headers.get('content-type') ?? '';
      let blob: Blob;
      if (contentType.includes('application/json')) {
        const { url } = await response.json() as { url?: string };
        if (!url) throw new Error('Track stream URL was unavailable.');
        const streamResponse = await fetch(url, { signal: controller.signal });
        if (!streamResponse.ok) throw new Error('Could not download this track stream.');
        blob = await streamResponse.blob();
      } else {
        blob = await response.blob();
      }
      if (selectionId !== selectionIdRef.current) return;
      const file = new File([blob], `${item.id}.mp3`, { type: 'audio/mpeg' });
      const track = audioTrackRef.current;
      if (!track) return;
      analysisPromiseRef.current = null;
      audioFileRef.current = file;
      track.load(file);
      if (item.artwork) {
        if (coverUrlRef.current.startsWith('blob:')) URL.revokeObjectURL(coverUrlRef.current);
        coverUrlRef.current = item.artwork;
        setCoverUrl(item.artwork);
        setCoverName(`${item.title} cover art`);
      }
      setLoadingTrack(false);
      if (!(await analyzeSelectedAudio(file)) || selectionId !== selectionIdRef.current) return;
      if (artworkRef.current instanceof Flow04Artwork) { artworkRef.current.preparePlayback(); setPaused(false); }
      await track.play();
      setAudioPlaying(true);
      setHasStarted(true);
    } catch (reason) {
      if (!controller.signal.aborted && selectionId === selectionIdRef.current) {
        setAudioError(reason instanceof Error ? reason.message : 'Could not load this track.');
      }
    } finally {
      if (selectionId === selectionIdRef.current) setLoadingTrack(false);
    }
  };

  const selectTestPreset = async (preset: keyof typeof TEST_PRESETS, autoPlay = true) => {
    const spec = TEST_PRESETS[preset];
    const selectionId = ++selectionIdRef.current;
    libraryAbortRef.current?.abort();
    const controller = new AbortController();
    libraryAbortRef.current = controller;
    audioTrackRef.current?.pause();
    analysisPromiseRef.current = null;
    setAnalysis(null);
    setAnalyzing(false);
    setAudioPlaying(false);
    setHasStarted(false);
    setAudioError(null);
    setAudioName(spec.title);
    setAudioArtist(spec.artist);
    if (coverUrlRef.current.startsWith('blob:')) URL.revokeObjectURL(coverUrlRef.current);
    coverUrlRef.current = spec.coverUrl;
    setCoverUrl(spec.coverUrl);
    setCoverName(spec.coverAlt);

    let file = presetFilesRef.current[preset] ?? null;
    if (!file) {
      setLoadingTrack(true);
      try {
        const response = await fetch(spec.audioUrl, { signal: controller.signal });
        if (!response.ok) throw new Error(`Could not load ${spec.title} audio.`);
        const blob = await response.blob();
        if (selectionId !== selectionIdRef.current) return;
        file = new File([blob], spec.filename, { type: 'audio/mpeg' });
        presetFilesRef.current[preset] = file;
      } catch (reason) {
        if (!controller.signal.aborted && selectionId === selectionIdRef.current) {
          setAudioError(reason instanceof Error ? reason.message : 'Could not load test track.');
        }
        return;
      } finally {
        if (selectionId === selectionIdRef.current) setLoadingTrack(false);
      }
    }

    const track = audioTrackRef.current;
    if (!track || selectionId !== selectionIdRef.current) return;
    audioFileRef.current = file;
    track.load(file);
    if (!(await analyzeSelectedAudio(file)) || selectionId !== selectionIdRef.current) return;
    if (!autoPlay) return;
    try {
      await track.play();
      if (selectionId === selectionIdRef.current) {
        setAudioPlaying(true);
        setHasStarted(true);
      }
    } catch {
      // Autoplay policy may wait for explicit PLAY click; track is analyzed and ready.
    }
  };

  const analyzeSelectedAudio = async (selectedFile?: File): Promise<boolean> => {
    if (analysisPromiseRef.current) return analysisPromiseRef.current;
    const trackFile = selectedFile ?? audioFileRef.current;
    const audioTrack = audioTrackRef.current;
    if (!trackFile || !audioTrack) {
      return false;
    }
    const work = (async () => {
      setAnalyzing(true);
      try {
        const hash = await sha256Hex(trackFile);
        let resolved: AudioAnalysis | null = null;

        // 1. Check static precomputed Beat This! analyses bundled with the app.
        try {
          const cached = await fetch(`/analysis/${hash}.json`);
          if (cached.ok && (cached.headers.get('content-type') ?? '').includes('application/json')) {
            const parsed: unknown = await cached.json();
            resolved = await validateMatchingAnalysis(parsed, trackFile, hash);
          }
        } catch {
          // Fall through to backend or client analyzer.
        }

        // 2. Try local or configured Python analysis server when available.
        const analysisApiBase = (import.meta.env.VITE_ANALYSIS_API_URL as string | undefined)?.replace(/\/$/, '') ?? '';
        if (!resolved && (import.meta.env.DEV || analysisApiBase)) {
          try {
            const response = await fetch(`${analysisApiBase}/api/analyze`, {
              method: 'POST',
              headers: {
                'Content-Type': 'application/octet-stream',
                'X-Audio-File-Name': encodeURIComponent(trackFile.name),
              },
              body: trackFile,
            });
            if (response.ok) {
              const result: unknown = await response.json();
              resolved = await validateMatchingAnalysis(result, trackFile, hash);
            }
          } catch {
            // Fall through to in-browser Web Audio analyzer.
          }
        }

        // 3. In-browser fallback analyzer for arbitrary uploads / uncached streams on Vercel.
        if (!resolved) {
          resolved = await analyzeAudioInBrowser(trackFile, hash);
        }

        if (audioFileRef.current !== trackFile) {
          throw new Error('The selected track changed during analysis. Run analysis again for the current track.');
        }
        audioTrack.setAnalysis(resolved);
        if (artworkRef.current instanceof Flow04Artwork) artworkRef.current.setAnalysis(resolved);
        setAnalysis(resolved);
        setAudioError(null);
        return true;
      } catch (reason) {
        const message = reason instanceof Error ? reason.message : 'Audio analysis failed.';
        if (audioFileRef.current === trackFile) setAudioError(message);
        return false;
      } finally {
        if (audioFileRef.current === trackFile) {
          setAnalyzing(false);
          analysisPromiseRef.current = null;
        }
      }
    })();
    analysisPromiseRef.current = work;
    return work;
  };

  const toggleAudio = async () => {
    const track = audioTrackRef.current;
    if (!track) return;
    setAudioError(null);
    if (track.isPlaying) {
      track.pause();
      setAudioPlaying(false);
      return;
    }
    try {
      if (!analysis && !(await analyzeSelectedAudio())) return;
      if (paused || frozenAll) {
        setPaused(false);
        setFrozenAll(false);
        artworkRef.current?.setPaused(false);
      }
      if (artworkRef.current instanceof Flow04Artwork) { artworkRef.current.preparePlayback(); setPaused(false); }
      await track.play();
      setAudioPlaying(true);
      setHasStarted(true);
    } catch (reason) {
      setAudioError(reason instanceof Error ? reason.message : 'Audio playback could not start.');
    }
  };

  const waveformBars = (() => {
    const count = 160;
    const feats = analysis?.features;
    if (!feats?.rms?.length) {
      return Array.from({ length: count }, (_, idx) => {
        const wave = 0.22 + 0.16 * Math.abs(Math.sin(idx * 0.27)) + 0.08 * Math.cos(idx * 0.61);
        return Math.min(1, Math.max(0.12, wave));
      });
    }
    const rms = feats.rms;
    const onset = feats.onsetStrength ?? [];
    const maxRms = Math.max(0.05, ...rms);
    return Array.from({ length: count }, (_, i) => {
      const start = Math.floor((i / count) * rms.length);
      const end = Math.max(start + 1, Math.floor(((i + 1) / count) * rms.length));
      let peak = 0;
      for (let j = start; j < end; j += 1) {
        const v = ((rms[j] ?? 0) / maxRms) * 0.78 + (onset[j] ?? 0) * 0.34;
        if (v > peak) peak = v;
      }
      return Math.min(1, Math.max(0.12, peak));
    });
  })();

  const totalSeconds =
    playbackClock.duration > 0
      ? playbackClock.duration
      : analysis?.audio.durationSeconds ?? 0;
  const elapsedSeconds =
    audioPlaying && audioFeatures.playbackTime > 0
      ? audioFeatures.playbackTime
      : playbackClock.current;
  const scrubProgress = totalSeconds > 0 ? Math.min(1, Math.max(0, elapsedSeconds / totalSeconds)) : 0;

  const seekFromPointer = (clientX: number, target: HTMLElement) => {
    const track = audioTrackRef.current;
    if (!track || totalSeconds <= 0) return;
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const nextTime = ratio * totalSeconds;
    track.seek(nextTime);
    setPlaybackClock({ current: nextTime, duration: totalSeconds });
  };

  const replayFlow04Passage = async () => {
    const artwork = artworkRef.current;
    if (!(artwork instanceof Flow04Artwork)) return;
    setAudioError(null);
    setPaused(false);
    const track = audioTrackRef.current;
    if (track && audioFileRef.current) {
      try {
        if (!analysis && !(await analyzeSelectedAudio())) return;
        artwork.replayAt(FLOW04_PASSAGE_LEAD_IN, false);
        await track.play();
        setAudioPlaying(true);
        setHasStarted(true);
      } catch (reason) {
        setAudioError(reason instanceof Error ? reason.message : 'Passage replay could not start.');
      }
    } else {
      artwork.replayAt(FLOW04_PASSAGE_LEAD_IN, true);
    }
  };

  const restartFlow04 = () => {
    const artwork = artworkRef.current;
    if (!(artwork instanceof Flow04Artwork)) return;
    setAudioError(null);
    setPaused(false);
    artwork.restart();
    setAudioPlaying(false);
  };

  const showLanding = (section: 'top' | 'collection' | 'about' = 'top') => {
    selectionIdRef.current += 1;
    libraryAbortRef.current?.abort();
    audioTrackRef.current?.pause();
    setAudioPlaying(false);
    setLoadingTrack(false);
    setAudioError(null);
    window.history.pushState({ resonancePage: 'landing' }, '', section === 'top' ? '/' : `/#${section}`);
    setPage('landing');
    window.requestAnimationFrame(() => window.requestAnimationFrame(() => {
      if (section === 'top') window.scrollTo({ top: 0, behavior: 'auto' });
      else document.getElementById(section)?.scrollIntoView({ behavior: 'auto' });
    }));
  };

  const openCanvas = () => {
    if (window.location.pathname.replace(/\/$/, '') !== '/canvas') {
      window.history.pushState({ resonancePage: 'artwork' }, '', '/canvas');
    }
    setError(null);
    setPage('artwork');
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  const enterArtwork = (track: LibraryTrack) => {
    setError(null);
    if (track.artwork) {
      if (coverUrlRef.current.startsWith('blob:')) URL.revokeObjectURL(coverUrlRef.current);
      coverUrlRef.current = track.artwork;
      setCoverUrl(track.artwork);
      setCoverName(`${track.title} cover art`);
    }
    openCanvas();
    void chooseLibraryTrack(track);
  };

  return (
    <>
    {page === 'artwork' && mode === 'final' ? (
      <main className="final-stage-shell">
        <div className="final-canvas-bg" ref={mountRef} aria-label="Full-viewport organism artwork" />
        {error && <div className="fallback" role="alert"><span className="fallback-mark">R</span><p>{error}</p></div>}

        <header className="landing-nav canvas-nav final-nav">
          <button className="landing-brand" type="button" onClick={() => showLanding('top')}>RESONANCE</button>
          <nav aria-label="Main navigation">
            <a href="/canvas" aria-current="page" onClick={(event) => event.preventDefault()}>CANVAS</a>
            <a href="/#about" onClick={(event) => { event.preventDefault(); showLanding('about'); }}>ABOUT</a>
          </nav>
        </header>

        <section className="final-bottom-hud" aria-label="Now playing controls">
          <div className="final-now-playing">
            <label className="final-cover-frame" title="Choose a cover image">
              <img src={coverUrl} alt={coverName} />
              <span>CHANGE COVER</span>
              <input type="file" accept="image/*" onChange={loadCover} aria-label="Choose a cover image" />
            </label>
            <div className="final-title-block">
              <p className="final-kicker">NOW PLAYING</p>
              <h1
                ref={titleRef}
                className={`final-title${titleLayout.wrap ? ' is-wrapped' : ''}`}
                style={titleLayout.fontSize ? { fontSize: `${titleLayout.fontSize}px` } : undefined}
              >
                {audioName ?? 'The Adults Are Talking'}
              </h1>
              <p className="final-artist">{audioArtist}</p>
            </div>
            <div className="live-audio-values final-telemetry-grid" aria-label="Live audio telemetry" aria-live="polite">
              <span><b>BEAT</b>{audioFeatures.beatPulse.toFixed(2)}</span>
              <span><b>DOWNBEAT</b>{audioFeatures.downbeatPulse.toFixed(2)}</span>
              <span><b>PHASE</b>{audioFeatures.beatPhase.toFixed(2)}</span>
              <span><b>LOUDNESS</b>{audioFeatures.rms.toFixed(2)}</span>
              <span><b>BRIGHTNESS</b>{audioFeatures.brightness.toFixed(2)}</span>
              <span><b>ONSET</b>{audioFeatures.onsetStrength.toFixed(2)}</span>
            </div>
          </div>

          <div className="final-scrubber-row">
            <button
              className="final-circle-play track-play"
              type="button"
              onClick={toggleAudio}
              disabled={loadingTrack || analyzing || !audioFileRef.current}
              aria-label={loadingTrack ? 'Loading track' : analyzing ? 'Analyzing audio' : audioPlaying ? 'Pause' : 'Play'}
            >
              {audioPlaying ? <Pause size={15} strokeWidth={2} /> : <Play size={15} strokeWidth={2} />}
            </button>

            <div
              className="final-waveform-track"
              role="slider"
              tabIndex={0}
              aria-label="Audio timeline"
              aria-valuemin={0}
              aria-valuemax={Math.round(totalSeconds)}
              aria-valuenow={Math.round(elapsedSeconds)}
              onPointerDown={(event) => seekFromPointer(event.clientX, event.currentTarget)}
              onKeyDown={(event) => {
                const track = audioTrackRef.current;
                if (!track || totalSeconds <= 0) return;
                if (event.key === 'ArrowRight') track.seek(elapsedSeconds + 5);
                if (event.key === 'ArrowLeft') track.seek(elapsedSeconds - 5);
              }}
            >
              <div className="final-waveform-bars" aria-hidden="true">
                {waveformBars.map((heightRatio, idx) => {
                  const pos = idx / waveformBars.length;
                  return (
                    <span
                      key={idx}
                      className={pos <= scrubProgress ? 'is-played' : undefined}
                      style={{ height: `${Math.round(heightRatio * 100)}%` }}
                    />
                  );
                })}
              </div>
              <div className="final-playhead" style={{ left: `${(scrubProgress * 100).toFixed(3)}%` }} aria-hidden="true" />
            </div>

            <span className="final-clock">
              {formatClock(elapsedSeconds)} / {formatClock(totalSeconds)}
            </span>
          </div>
        </section>

        {debugOpen && (
          <aside className="final-debug-drawer" aria-label="Debug controls">
            <div className="final-debug-header">
              <span>DEBUG (D)</span>
              <button type="button" onClick={togglePause}>
                {paused ? 'RESUME VISUAL' : 'PAUSE VISUAL'}
              </button>
            </div>
            <div className="final-debug-freeze">
              <button type="button" onClick={() => void toggleFreezeAll()} aria-pressed={frozenAll}>
                {frozenAll || paused ? 'UNFREEZE TIME + AUDIO' : 'FREEZE TIME + AUDIO'}
              </button>
              <div className="final-debug-fixed-row">
                <button type="button" onClick={freezeFixedMoment}>
                  FREEZE FIXED (I=1)
                </button>
                <label className="final-debug-time-input">
                  <span>@</span>
                  <input
                    type="number"
                    min={0}
                    step={1}
                    value={freezeTimeSec}
                    aria-label="Freeze timestamp in seconds"
                    onChange={(event) => setFreezeTimeSec(Math.max(0, Number(event.target.value) || 0))}
                  />
                  <span>s</span>
                </label>
              </div>
            </div>
            <div className="final-debug-tuning">
              <label>Skin flow &amp; swell <output>{settings.flowStrength.toFixed(2)}</output>
                <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
              </label>
              <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
              </label>
              <label>Squash minimum <output>{plateMotionTunables.squashMin.toFixed(2)}</output>
                <input type="range" min="0.02" max="0.25" step="0.01" value={plateMotionTunables.squashMin} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, squashMin: Number(event.target.value) }))} />
              </label>
              <label>Inflate time <output>{plateMotionTunables.inflateBeats.toFixed(1)}b</output>
                <input type="range" min="0.5" max="4.0" step="0.25" value={plateMotionTunables.inflateBeats} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, inflateBeats: Number(event.target.value) }))} />
              </label>
              <label>Deflate time <output>{plateMotionTunables.deflateBeats.toFixed(1)}b</output>
                <input type="range" min="2.0" max="12.0" step="0.5" value={plateMotionTunables.deflateBeats} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, deflateBeats: Number(event.target.value) }))} />
              </label>
              <label>Lookahead <output>{plateMotionTunables.lookaheadBeats.toFixed(1)}b</output>
                <input type="range" min="0" max="2.0" step="0.25" value={plateMotionTunables.lookaheadBeats} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, lookaheadBeats: Number(event.target.value) }))} />
              </label>
              <label>Hysteresis low <output>{plateMotionTunables.hystLow.toFixed(2)}</output>
                <input type="range" min="0.10" max="0.55" step="0.02" value={plateMotionTunables.hystLow} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, hystLow: Number(event.target.value) }))} />
              </label>
              <label>Hysteresis high <output>{plateMotionTunables.hystHigh.toFixed(2)}</output>
                <input type="range" min="0.30" max="0.85" step="0.02" value={plateMotionTunables.hystHigh} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, hystHigh: Number(event.target.value) }))} />
              </label>
              <label>Camera tilt range <output>{plateMotionTunables.cameraTiltRange.toFixed(2)}</output>
                <input type="range" min="0" max="1.5" step="0.05" value={plateMotionTunables.cameraTiltRange} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, cameraTiltRange: Number(event.target.value) }))} />
              </label>
              <label>Diagonal break (B) <output>±{plateMotionTunables.bRange.toFixed(2)}</output>
                <input type="range" min="0" max="0.45" step="0.02" value={plateMotionTunables.bRange} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, bRange: Number(event.target.value) }))} />
              </label>
              <label>Key smoothing <output>{plateMotionTunables.keySmoothingSec.toFixed(1)}s</output>
                <input type="range" min="0.4" max="4.0" step="0.1" value={plateMotionTunables.keySmoothingSec} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, keySmoothingSec: Number(event.target.value) }))} />
              </label>
              <label>Drift speed <output>{plateMotionTunables.driftSpeed.toFixed(2)}x</output>
                <input type="range" min="0" max="2.0" step="0.1" value={plateMotionTunables.driftSpeed} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, driftSpeed: Number(event.target.value) }))} />
              </label>
              <label>Downbeat kick <output>{plateMotionTunables.kickDeg.toFixed(1)}°</output>
                <input type="range" min="0" max="4.0" step="0.25" value={plateMotionTunables.kickDeg} onChange={(event) => setPlateMotionTunables((t) => ({ ...t, kickDeg: Number(event.target.value) }))} />
              </label>
            </div>
            <div className="canvas-mode-select">
              <span className="canvas-mode-label">VISUAL MODE</span>
              <div className="mode-switch" role="group" aria-label="Artwork mode">
                <button type="button" aria-pressed={true} onClick={() => { setPaused(false); setMode('final'); }}>FINAL</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('monument'); }}>MONUMENT</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('optics'); }}>OPTICS</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('horizon'); }}>HORIZON</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('loom'); }}>LOOM</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('flow04'); }}>FLOW 04</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('flow'); }}>FLOW STUDY</button>
                <button type="button" aria-pressed={false} onClick={() => { setPaused(false); setMode('physical'); }}>RESONANCE</button>
              </div>
            </div>
          </aside>
        )}
      </main>
    ) : page === 'artwork' ? <main className="page-shell">
      <header className="landing-nav canvas-nav">
        <button className="landing-brand" type="button" onClick={() => showLanding('top')}>RESONANCE</button>
        <nav aria-label="Main navigation">
          <a href="/canvas" aria-current="page" onClick={(event) => event.preventDefault()}>CANVAS</a>
          <a href="/#about" onClick={(event) => { event.preventDefault(); showLanding('about'); }}>ABOUT</a>
        </nav>
      </header>
      <section className="stage" aria-label="Track artwork">
        <div className="track-meta">
          <p className="track-kicker">NOW PLAYING</p>
          <h1>{audioName ?? 'The Adults Are Talking'}</h1>
          <p className="track-artist">{audioArtist}</p>
          <div className="track-actions">
            <label className="audio-load">
              LOAD AUDIO
              <input type="file" accept="audio/*" onChange={loadAudio} aria-label="Choose a local audio file" />
            </label>
            <span className="audio-file" title={audioName ?? undefined}>{audioName ?? 'NO TRACK SELECTED'}</span>
            <button className="pause-control track-play" onClick={toggleAudio} disabled={loadingTrack || analyzing || !audioFileRef.current} aria-label={loadingTrack ? 'Loading track' : analyzing ? 'Analyzing audio' : audioPlaying ? 'Pause' : 'Play'}>
              {audioPlaying ? <Pause size={12} strokeWidth={1.8} /> : analyzing ? null : <Play size={12} strokeWidth={1.8} />}
              <span>{loadingTrack ? 'LOADING…' : analyzing ? 'ANALYZING…' : audioPlaying ? 'PAUSE' : 'PLAY'}</span>
            </button>
            {mode === 'flow04' && <>
              <span className="painting-note">
                FLOW 04 · {flow04Debug ? `${flow04Debug.phaseName} · ${formatClock(flow04Debug.time)}` : 'PANEL 04 × RESONANCE'}
              </span>
              <div className="flow04-passage-actions">
                <button className="painting-restart" type="button" onClick={replayFlow04Passage} disabled={loadingTrack || analyzing} title="Replay 1:20–2:10 surge with 6s lead-in">
                  REPLAY 1:20–2:10
                </button>
                <button className="painting-restart" type="button" onClick={restartFlow04}>
                  RESTART
                </button>
              </div>
            </>}
          </div>
          {analysis && hasStarted && (
            <div className="live-audio-values" aria-label="Live audio analysis values" aria-live="polite">
              <span><b>BEAT</b>{audioFeatures.beatPulse.toFixed(2)}</span>
              <span><b>DOWNBEAT</b>{audioFeatures.downbeatPulse.toFixed(2)}</span>
              <span><b>PHASE</b>{audioFeatures.beatPhase.toFixed(2)}</span>
              <span><b>LOUDNESS</b>{audioFeatures.rms.toFixed(2)}</span>
              <span><b>BRIGHTNESS</b>{audioFeatures.brightness.toFixed(2)}</span>
              <span><b>ONSET</b>{audioFeatures.onsetStrength.toFixed(2)}</span>
            </div>
          )}
        </div>
        <div className="art-frame" aria-label={mode === 'final' ? 'Final fused living organism artwork' : mode === 'monument' ? 'The Living Monument sculptural cinema artwork' : mode === 'optics' ? 'Optics and Caustics refracted glass artwork' : mode === 'horizon' ? 'Time-Slice Horizon Canyon 3D artwork' : mode === 'flow04' ? 'Panel 04 Flow × Resonance artwork' : mode === 'loom' ? 'Acoustic Loom 3D thread artwork' : mode === 'flow' ? 'Flow Study artwork' : mode === 'resonance' ? 'Resonance Study artwork' : 'Resonance artwork'}>
          <div className="canvas-mount" ref={mountRef} />
          {error && <div className="fallback" role="alert"><span className="fallback-mark">R</span><p>{error}</p></div>}
          <details className="tuning">
            <summary>{mode === 'final' ? 'FINAL / TUNE' : mode === 'monument' ? 'MONUMENT / TUNE' : mode === 'optics' ? 'OPTICS / TUNE' : mode === 'horizon' ? 'HORIZON / TUNE' : mode === 'flow04' ? 'FLOW 04 / TUNE' : mode === 'loom' ? 'LOOM / TUNE' : mode === 'flow' ? 'FLOW / TUNE' : mode === 'resonance' ? 'RESONANCE STUDY / TUNE' : 'RESONANCE / TUNE'}</summary>
            <div className="tuning-controls">
              {mode === 'final' ? (
                <>
                  <label>Skin flow &amp; swell <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'monument' ? (
                <>
                  <label>Sculptural fold <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Mineral grain <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Touch pull <output>{settings.mouseForce.toFixed(2)}</output>
                    <input type="range" min="0" max="0.55" step="0.01" value={settings.mouseForce} onChange={(event) => updateSetting('mouseForce', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'optics' ? (
                <>
                  <label>Glass refraction <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Caustic shimmer <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Ripple force <output>{settings.mouseForce.toFixed(2)}</output>
                    <input type="range" min="0" max="0.55" step="0.01" value={settings.mouseForce} onChange={(event) => updateSetting('mouseForce', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'horizon' ? (
                <>
                  <label>Ridge height <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Contour thickness <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Cursor carve <output>{settings.mouseForce.toFixed(2)}</output>
                    <input type="range" min="0" max="0.55" step="0.01" value={settings.mouseForce} onChange={(event) => updateSetting('mouseForce', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'loom' ? (
                <>
                  <label>Flight &amp; drift <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Thread thickness <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Plectrum force <output>{settings.mouseForce.toFixed(2)}</output>
                    <input type="range" min="0" max="0.55" step="0.01" value={settings.mouseForce} onChange={(event) => updateSetting('mouseForce', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'flow04' ? (
                <>
                  <label>Flow strength <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Persistence <output>{settings.persistence.toFixed(3)}</output>
                    <input type="range" min="0.78" max="0.985" step="0.005" value={settings.persistence} onChange={(event) => updateSetting('persistence', Number(event.target.value))} />
                  </label>
                  <label>Ribbon thickness <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Grain scale <output>{settings.particleSize.toFixed(2)}</output>
                    <input type="range" min="0.8" max="3.2" step="0.1" value={settings.particleSize} onChange={(event) => updateSetting('particleSize', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {flow04Debug && <div className="resonance-debug" aria-label="Flow 04 diagnostics">
                    <p>SCORE · {flow04Debug.phaseName} ({formatClock(flow04Debug.time)})</p>
                    <p>WAVE PEAK · {flow04Debug.peakWave.toFixed(3)} · PLATE · {flow04Debug.plateDrive.toFixed(2)}</p>
                    <p>BEATS · {flow04Debug.beatCount} · ATTACKS · {flow04Debug.attackCount}</p>
                    <p>ENERGY {flow04Debug.energy.toFixed(2)} · DETAIL {flow04Debug.detail.toFixed(2)} · FWD {flow04Debug.forward.toFixed(2)}</p>
                    <div className="resonance-roles">
                      <span><i style={{ backgroundColor: '#08687a' }} />TEAL #08687a</span>
                      <span><i style={{ backgroundColor: '#169ab0' }} />CERULEAN #169ab0</span>
                      <span><i style={{ backgroundColor: '#e5a310' }} />OCHRE #e5a310</span>
                      <span><i style={{ backgroundColor: '#f4be2c' }} />GOLD #f4be2c</span>
                      <span><i style={{ backgroundColor: '#f2eadc' }} />CREAM #f2eadc</span>
                      <span><i style={{ backgroundColor: '#111315' }} />INK #111315</span>
                      <span><i style={{ backgroundColor: '#d9381e' }} />VERMILION #d9381e</span>
                    </div>
                  </div>}
                </>
              ) : mode === 'flow' ? (
                <>
                  <label>Flow strength <output>{settings.flowStrength.toFixed(2)}</output>
                    <input type="range" min="0.2" max="1.5" step="0.05" value={settings.flowStrength} onChange={(event) => updateSetting('flowStrength', Number(event.target.value))} />
                  </label>
                  <label>Persistence <output>{settings.persistence.toFixed(3)}</output>
                    <input type="range" min="0.78" max="0.985" step="0.005" value={settings.persistence} onChange={(event) => updateSetting('persistence', Number(event.target.value))} />
                  </label>
                  <label>Ribbon thickness <output>{settings.ribbonThickness.toFixed(2)}</output>
                    <input type="range" min="0.45" max="2.5" step="0.05" value={settings.ribbonThickness} onChange={(event) => updateSetting('ribbonThickness', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                </>
              ) : mode === 'physical' ? (
                <>
                  <label>Plate size <output>{(plateParameters.sideMeters * 100).toFixed(0)} cm</output>
                    <input type="range" min="0.2" max="0.45" step="0.01" value={plateParameters.sideMeters} onChange={(event) => updatePlate('sideMeters', Number(event.target.value))} />
                  </label>
                  <label>Thickness <output>{(plateParameters.thicknessMeters * 1000).toFixed(1)} mm</output>
                    <input type="range" min="0.0006" max="0.0025" step="0.0001" value={plateParameters.thicknessMeters} onChange={(event) => updatePlate('thicknessMeters', Number(event.target.value))} />
                  </label>
                  <label>Damping <output>{plateParameters.dampingRatio.toFixed(3)}</output>
                    <input type="range" min="0.012" max="0.1" step="0.002" value={plateParameters.dampingRatio} onChange={(event) => updatePlate('dampingRatio', Number(event.target.value))} />
                  </label>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {physicalDebug && <div className="resonance-debug" aria-label="Physical Plate diagnostics">
                    <p>SOURCE · {physicalDebug.source.toUpperCase()}{physicalDebug.source === 'preview' ? ' / 108 HZ DEMO TONE' : ''}</p>
                    <p>ACRYLIC · 4 SUPPORTED EDGES · FUNDAMENTAL {physicalDebug.fundamentalHz.toFixed(1)} HZ</p>
                    <p>PEAKS · {physicalDebug.peaks.map((peak) => `${peak.hz.toFixed(0)} Hz`).join(' · ') || 'WAITING FOR AUDIO'}</p>
                    <p>MODES · {physicalDebug.modes.map((item) => `${item.id} ${item.hz.toFixed(0)} Hz / ${item.strength.toFixed(2)}`).join(' · ')}</p>
                    <div className="resonance-roles">{(['ground', 'primary', 'secondary', 'accent', 'light', 'shadow'] as const).map((role) =>
                      <span key={role}><i style={{ backgroundColor: physicalDebug.palette[role] }} />{role.toUpperCase()} {physicalDebug.palette[role]}</span>)}</div>
                  </div>}
                </>
              ) : (
                <>
                  <label>Audio influence <output>{settings.audioInfluence.toFixed(2)}</output>
                    <input type="range" min="0" max="1.5" step="0.05" value={settings.audioInfluence} onChange={(event) => updateSetting('audioInfluence', Number(event.target.value))} />
                  </label>
                  {profileForRenderer && <CoverProfilePreview profile={profileForRenderer} />}
                  {resonanceDebug && <div className="resonance-debug" aria-label="Resonance Study diagnostics">
                    <p>SPECTRAL SOURCE · {resonanceDebug.source.toUpperCase()}</p>
                    <p>PEAKS · {resonanceDebug.peaks.length ? resonanceDebug.peaks.map((peak) => `${peak.hz.toFixed(0)} Hz / ${peak.energy.toFixed(2)}`).join(' · ') : 'WAITING FOR AUDIO'}</p>
                    <p>MODES · {resonanceDebug.modes.map((item) => `${item.id} ${item.frequency.toFixed(0)} Hz / ${item.amplitude.toFixed(2)}`).join(' · ')}</p>
                    <p>RHYTHM · {resonanceDebug.rhythmicDensity.toFixed(2)} HITS / SECOND</p>
                    <div className="resonance-roles">{(['ground', 'primary', 'secondary', 'accent', 'light', 'shadow'] as const).map((role) =>
                      <span key={role}><i style={{ backgroundColor: resonanceDebug.palette[role] }} />{role.toUpperCase()} {resonanceDebug.palette[role]}</span>)}</div>
                  </div>}
                </>
              )}
            </div>
          </details>
        </div>
        <div className="cover-side">
          <label className="cover-thumb" title="Choose a cover image">
            <img src={coverUrl} alt={coverName} />
            <span>CHANGE COVER</span>
            <input type="file" accept="image/*" onChange={loadCover} aria-label="Choose a cover image" />
          </label>
          <div className="canvas-mode-select">
            <span className="canvas-mode-label">VISUAL MODE</span>
            <div className="mode-switch" role="group" aria-label="Artwork mode">
              <button type="button" aria-pressed={mode === 'final'} onClick={() => { setPaused(false); setMode('final'); }}>FINAL</button>
              <button type="button" aria-pressed={mode === 'monument'} onClick={() => { setPaused(false); setMode('monument'); }}>MONUMENT</button>
              <button type="button" aria-pressed={mode === 'optics'} onClick={() => { setPaused(false); setMode('optics'); }}>OPTICS</button>
              <button type="button" aria-pressed={mode === 'horizon'} onClick={() => { setPaused(false); setMode('horizon'); }}>HORIZON</button>
              <button type="button" aria-pressed={mode === 'loom'} onClick={() => { setPaused(false); setMode('loom'); }}>LOOM</button>
              <button type="button" aria-pressed={mode === 'flow04'} onClick={() => { setPaused(false); setMode('flow04'); }}>FLOW 04</button>
              <button type="button" aria-pressed={mode === 'flow'} onClick={() => { setPaused(false); setMode('flow'); }}>FLOW STUDY</button>
              <button type="button" aria-pressed={mode === 'physical'} onClick={() => { setPaused(false); setMode('physical'); }}>RESONANCE</button>
            </div>
          </div>
        </div>
      </section>
      <footer className="bottomline">
        <div className="playback-controls">
          <button className="pause-control visual-pause" onClick={togglePause} aria-label={paused ? 'Resume animation' : 'Pause animation'}>
            {paused ? <Play size={12} strokeWidth={1.8} /> : <Pause size={12} strokeWidth={1.8} />}
            <span>{paused ? 'RESUME VISUAL' : 'PAUSE VISUAL'}</span>
          </button>
        </div>
      </footer>
    </main> : <LandingPage onEnter={enterArtwork} onOpenArtwork={openCanvas} onSelectPick={(pick) => { void selectTestPreset(pick); openCanvas(); }} />}
      <audio
        ref={audioElementRef}
        onLoadedMetadata={(event) => {
          const el = event.currentTarget;
          setPlaybackClock({
            current: el.currentTime || 0,
            duration: Number.isFinite(el.duration) ? el.duration : 0,
          });
        }}
        onTimeUpdate={(event) => {
          const el = event.currentTarget;
          setPlaybackClock({
            current: el.currentTime || 0,
            duration: Number.isFinite(el.duration) ? el.duration : 0,
          });
        }}
        onEnded={() => setAudioPlaying(false)}
      />
      {audioError && <p className="audio-error" role="status">{audioError}</p>}
    </>
  );
}
