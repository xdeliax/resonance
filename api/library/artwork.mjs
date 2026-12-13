import { fetchArtworkBytes, sendJson } from '../_lib/audius.mjs';

export default async function handler(req, res) {
  const url = new URL(req.url || '/', 'http://localhost');
  const src = url.searchParams.get('src') || '';
  const mirror = url.searchParams.get('mirror') || '';
  if (!src.startsWith('https://')) {
    sendJson(res, 400, { error: 'Invalid artwork URL.' });
    return;
  }
  const fetched = await fetchArtworkBytes(src, mirror);
  if (!fetched) {
    sendJson(res, 502, { error: 'Track artwork is unavailable.' });
    return;
  }
  res.statusCode = 200;
  res.setHeader('Content-Type', fetched.contentType);
  res.setHeader('Content-Length', String(fetched.data.length));
  res.setHeader('Cache-Control', 'public, max-age=86400, s-maxage=86400');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.end(fetched.data);
}
