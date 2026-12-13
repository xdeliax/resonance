export const AUDIUS_API = 'https://api.audius.co/v1';
export const AUDIUS_APP = 'ResonanceVisualStudy';
export const TRACK_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

export const FEATURED_TRACK_IDS = [
  'y232E',   // That's House Music — Arnold & Lane
  'JajjkjY', // ROVA - Body Rock — Coop Records
  'bKVP9Wy', // Jazz Funk In Da House — Ljazz
  '91av0',   // Neon Jungle — CloZee
  'DvpNO',   // YOU GON LEARN SOME JAZZ TODAY — Masego
  'NYNXp',   // MF DOOM - GREAT DAY_KB EDIT — kennybeats
  'mWB22',   // Ambient Snow — Blop
  '35MjE',   // beach house. — Ryan Little
  'q4Wobxb', // Breaking Jazz — Ljazz
  'WNw26Qo', // Dancin Around — Domino
  'BJ1poQ9', // Ninja Tune, Jayda G - Both Of Us — Coop Records
  'w6ylbAk', // Sully- No Signal — Domino
  '92jww',   // Clair de Lune — RAC
  'PV4v5',   // Open Arms ft Jamie A — MJ Cole
  'wGmQzX2', // Fred again.. - Kammy — camoufly
  'PQaPJ4J', // Thinkin Bout U — JAMIE BROWN
  'WkJQKbk', // RADIO HEAD — Nocturnal
  'Pj8kpop', // Harrison First - Warm Embrace — Coop Records
  'No6dRq0', // LISTEN, JULIA — ego n friends
  'NPVP75w', // stoop noise - turnstyle — stoop noise
  'zVkjP',   // Guilty — Kasra
  'nl8QO',   // March 10th (a khruangbin flip.) — AbJo
  'w2RvANW', // Tame Impala - Obsolete — Sasha Rome
  'oaxpd',   // Lay it all on the Line — MJ Cole
  'ENj5R',   // Fred Again.. ft. The Blessed Madonna — Jazcardan
  'L5W36',   // Nolite + Enlia - Quicksand — Enlia
  'bdONW',   // bonobo - migration — hawk.
  'NQvGN',   // FORGET — Shantell Martin
  'wQQ5bjK', // KAYTRANADA - LITE SPOTS — camoufly
  'YR0Zv',   // How Did I Get Here — ODESZA
  'GVGyl',   // Sad Enough — Blake Tree
  'E2klM',   // Monsterea — Sleep Powder
];

export const FEATURED_DISPLAY = {
  bKVP9Wy: ['Jazz Funk In Da House', 'Ljazz'],
  y232E: ["That's House Music", 'Arnold & Lane'],
  '91av0': ['Neon Jungle', 'CloZee'],
};

export const COLLECTION_SIZE = 32;
const FEATURED_CACHE_MS = 15 * 60 * 1000;

export const ARTWORK_MIRROR_HOSTS = [
  'https://audius-content-4.figment.io',
  'https://validator.stuffisup.com',
  'https://val012.open-audio-validator.com',
];
const MAX_ARTWORK_BYTES = 4 * 1024 * 1024;

let featuredCache = null;

export function sendJson(res, status, data, cacheControl = 'no-store') {
  const payload = JSON.stringify(data);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', cacheControl);
  res.end(payload);
}

export async function audiusJson(path, params = [], timeoutMs = 8000) {
  const url = new URL(`${AUDIUS_API}${path}`);
  for (const [k, v] of params) url.searchParams.append(k, v);
  url.searchParams.set('app_name', AUDIUS_APP);
  const response = await fetch(url, {
    headers: {
      'User-Agent': 'Resonance/0.1 (+web deployment)',
      Accept: 'application/json, */*',
    },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) {
    const err = new Error(`Audius HTTP ${response.status}`);
    err.status = response.status;
    throw err;
  }
  return response.json();
}

export function trackSummary(track, { requireArtwork = false } = {}) {
  const trackId = String(track?.id ?? '');
  if (!TRACK_ID_RE.test(trackId)) return null;
  const streamable = track?.access?.stream ?? track?.is_streamable ?? false;
  if (!streamable) return null;
  const artworkObj = track?.artwork || {};
  const artwork = artworkObj['480x480'];
  const hasArtwork = typeof artwork === 'string' && artwork.startsWith('https://');
  if (requireArtwork && !hasArtwork) return null;
  let proxiedArtwork = null;
  if (hasArtwork) {
    const mirrors = Array.isArray(artworkObj.mirrors) ? artworkObj.mirrors : [];
    const mirror = typeof mirrors[0] === 'string' && mirrors[0].startsWith('https://') ? mirrors[0] : '';
    const qs = new URLSearchParams({ src: artwork });
    if (mirror) qs.set('mirror', mirror);
    proxiedArtwork = `/api/library/artwork?${qs.toString()}`;
  }
  return {
    id: trackId,
    title: track?.title || 'Untitled',
    artist: track?.user?.name || 'Unknown artist',
    artwork: proxiedArtwork,
    duration: Number(track?.duration ?? 0),
  };
}

export async function getFeaturedTracks() {
  if (featuredCache) {
    const ttl = featuredCache.tracks.length >= 24 ? FEATURED_CACHE_MS : 15_000;
    if (Date.now() - featuredCache.at < ttl) return featuredCache.tracks;
  }

  const found = new Map();
  try {
    const payload = await audiusJson(
      '/tracks',
      FEATURED_TRACK_IDS.map((id) => ['id', id]),
      9000,
    );
    for (const track of payload?.data ?? []) {
      const summary = trackSummary(track, { requireArtwork: true });
      if (summary) {
        const display = FEATURED_DISPLAY[summary.id];
        if (display) [summary.title, summary.artist] = display;
        found.set(summary.id, summary);
      }
    }
  } catch (err) {
    console.error('[resonance] batch featured fetch error:', err);
  }

  const missing = FEATURED_TRACK_IDS.filter((id) => !found.has(id));
  if (missing.length > 0 && missing.length <= 8) {
    await Promise.allSettled(
      missing.map(async (id) => {
        const payload = await audiusJson(`/tracks/${id}`, [], 6000);
        const summary = trackSummary(payload?.data, { requireArtwork: true });
        if (summary) {
          const display = FEATURED_DISPLAY[id];
          if (display) [summary.title, summary.artist] = display;
          found.set(id, summary);
        }
      }),
    );
  }

  const ordered = FEATURED_TRACK_IDS.map((id) => found.get(id)).filter(Boolean);
  if (ordered.length < 24) {
    try {
      const payload = await audiusJson('/tracks/trending', [['limit', '60']], 8000);
      for (const track of payload?.data ?? []) {
        if (ordered.length >= COLLECTION_SIZE) break;
        const summary = trackSummary(track, { requireArtwork: true });
        if (summary && !found.has(summary.id)) {
          ordered.push(summary);
          found.set(summary.id, summary);
        }
      }
    } catch (err) {
      console.error('[resonance] trending fallback error:', err);
    }
  }

  if (ordered.length > 0) {
    featuredCache = { at: Date.now(), tracks: ordered };
  }
  return ordered;
}

function isSafeHttpsUrl(raw) {
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'https:') return false;
    const host = parsed.hostname.toLowerCase();
    if (host === 'localhost' || host === '127.0.0.1' || host === '::1' || host.endsWith('.local')) return false;
    return true;
  } catch {
    return false;
  }
}

export async function fetchArtworkBytes(src, mirror = '') {
  if (!isSafeHttpsUrl(src)) return null;
  const parsed = new URL(src);
  const candidates = [src];
  if (parsed.pathname.startsWith('/content/')) {
    if (mirror && isSafeHttpsUrl(mirror)) {
      candidates.push(`${mirror.replace(/\/$/, '')}${parsed.pathname}`);
    }
    for (const host of ARTWORK_MIRROR_HOSTS) {
      candidates.push(`${host}${parsed.pathname}`);
    }
    if (parsed.pathname.endsWith('/480x480.jpg')) {
      const altPath = `${parsed.pathname.slice(0, -12)}/150x150.jpg`;
      candidates.push(`${parsed.origin}${altPath}`);
      if (mirror && isSafeHttpsUrl(mirror)) {
        candidates.push(`${mirror.replace(/\/$/, '')}${altPath}`);
      }
    }
  }

  const seen = new Set();
  for (const candidate of candidates) {
    if (seen.has(candidate)) continue;
    seen.add(candidate);
    try {
      const response = await fetch(candidate, {
        headers: {
          'User-Agent': 'Resonance/0.1 (+web deployment)',
          Accept: 'image/*,*/*;q=0.8',
        },
        signal: AbortSignal.timeout(4500),
      });
      if (!response.ok) continue;
      const contentType = (response.headers.get('content-type') || 'image/jpeg').split(';')[0].trim();
      if (!contentType.startsWith('image/')) continue;
      const buf = Buffer.from(await response.arrayBuffer());
      if (buf.length === 0 || buf.length > MAX_ARTWORK_BYTES) continue;
      return { contentType, data: buf };
    } catch {
      continue;
    }
  }
  return null;
}
