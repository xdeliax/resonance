import { audiusJson, sendJson, trackSummary } from '../_lib/audius.mjs';

export default async function handler(req, res) {
  try {
    const url = new URL(req.url || '/', 'http://localhost');
    const query = (url.searchParams.get('q') || '').trim().slice(0, 100);
    if (query.length < 2) {
      sendJson(res, 200, { tracks: [] });
      return;
    }
    const payload = await audiusJson('/tracks/search', [['query', query], ['limit', '14']], 8000);
    const tracks = (payload?.data ?? []).map((t) => trackSummary(t)).filter(Boolean);
    sendJson(res, 200, { tracks }, 'public, s-maxage=300, stale-while-revalidate=600');
  } catch (err) {
    sendJson(res, 502, { error: `Audius is unavailable for this request: ${err?.message || err}` });
  }
}
