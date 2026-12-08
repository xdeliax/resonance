#!/usr/bin/env python3
"""Loopback-only API used by the local Resonance Vite development app."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
ANALYZER = ROOT / "analyze_audio.py"
ALLOWED_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173"}
MAX_AUDIO_BYTES = 250 * 1024 * 1024
MAX_LIBRARY_AUDIO_BYTES = 40 * 1024 * 1024
AUDIUS_API = "https://api.audius.co/v1"
AUDIUS_APP = "ResonanceVisualStudy"
TRACK_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Featured tracks span contrasting genres for visual and audio comparison.
# Metadata is refreshed from Audius; stream availability can change separately.
FEATURED_TRACK_IDS = (
    "y232E",    # That's House Music — Arnold & Lane
    "JajjkjY",  # ROVA - Body Rock — Coop Records (yellow car)
    "bKVP9Wy",  # Jazz Funk In Da House — Ljazz
    "91av0",    # Neon Jungle — CloZee
    "DvpNO",    # YOU GON LEARN SOME JAZZ TODAY — Masego
    "NYNXp",    # MF DOOM - GREAT DAY_KB EDIT — kennybeats
    "mWB22",    # Ambient Snow — Blop
    "35MjE",    # beach house. — Ryan Little
    "q4Wobxb",  # Breaking Jazz — Ljazz
    "WNw26Qo",  # Dancin Around — Domino
    "BJ1poQ9",  # Ninja Tune, Jayda G - Both Of Us — Coop Records
    "w6ylbAk",  # Sully- No Signal — Domino
    "92jww",    # Clair de Lune — RAC
    "PV4v5",    # Open Arms ft Jamie A — MJ Cole
    "wGmQzX2",  # Fred again.. - Kammy — camoufly
    "PQaPJ4J",  # Thinkin Bout U — JAMIE BROWN
    "WkJQKbk",  # RADIO HEAD — Nocturnal
    "Pj8kpop",  # Harrison First - Warm Embrace — Coop Records
    "No6dRq0",  # LISTEN, JULIA — ego n friends
    "NPVP75w",  # stoop noise - turnstyle — stoop noise
    "zVkjP",    # Guilty — Kasra
    "nl8QO",    # March 10th (a khruangbin flip.) — AbJo
    "w2RvANW",  # Tame Impala - Obsolete — Sasha Rome
    "oaxpd",    # Lay it all on the Line — MJ Cole
    "ENj5R",    # Fred Again.. ft. The Blessed Madonna — Jazcardan
    "L5W36",    # Nolite + Enlia - Quicksand — Enlia
    "bdONW",    # bonobo - migration — hawk.
    "NQvGN",    # FORGET — Shantell Martin
    "wQQ5bjK",  # KAYTRANADA - LITE SPOTS — camoufly
    "YR0Zv",    # How Did I Get Here — ODESZA
    "GVGyl",    # Sad Enough — Blake Tree
    "E2klM",    # Monsterea — Sleep Powder
)
FEATURED_DISPLAY = {
    "bKVP9Wy": ("Jazz Funk In Da House", "Ljazz"),
    "y232E": ("That's House Music", "Arnold & Lane"),
    "91av0": ("Neon Jungle", "CloZee"),
}
COLLECTION_SIZE = 32
FEATURED_CACHE_SECONDS = 15 * 60
ARTWORK_MIRROR_HOSTS = (
    "https://audius-content-4.figment.io",
    "https://validator.stuffisup.com",
    "https://val012.open-audio-validator.com",
)
MAX_ARTWORK_BYTES = 5 * 1024 * 1024
_featured_cache: tuple[float, list[dict]] | None = None
_featured_lock = Lock()
_artwork_cache: dict[str, tuple[str, bytes]] = {}
_artwork_inflight: dict[str, Event] = {}
_artwork_lock = Lock()


def audius_request(path: str, params: dict[str, str] | Sequence[tuple[str, str]] | None = None):
    pairs = list(params.items()) if isinstance(params, dict) else list(params or ())
    pairs.append(("app_name", AUDIUS_APP))
    query = urlencode(pairs)
    return urlopen(Request(f"{AUDIUS_API}{path}?{query}", headers={
        "User-Agent": "Resonance/0.1 (+local visual study)",
        "Accept": "application/json, audio/mpeg, */*",
    }), timeout=25)


def audius_track(track_id: str) -> dict:
    with audius_request(f"/tracks/{track_id}") as response:
        return json.load(response)["data"]


def audius_tracks_batch(track_ids: Sequence[str]) -> list[dict]:
    with audius_request("/tracks", [("id", tid) for tid in track_ids]) as response:
        return json.load(response).get("data", [])


def track_summary(track: dict, *, require_artwork: bool = False) -> dict | None:
    track_id = str(track.get("id", ""))
    if not TRACK_ID.fullmatch(track_id):
        return None
    if not (track.get("access") or {}).get("stream", track.get("is_streamable", False)):
        return None
    artwork_obj = track.get("artwork") or {}
    artwork = artwork_obj.get("480x480")
    if require_artwork and (not isinstance(artwork, str) or not artwork.startswith("https://")):
        return None
    proxied_artwork = None
    if isinstance(artwork, str) and artwork.startswith("https://"):
        mirrors = artwork_obj.get("mirrors")
        mirror = mirrors[0] if isinstance(mirrors, list) and mirrors and isinstance(mirrors[0], str) else ""
        params = {"src": artwork}
        if mirror.startswith("https://"):
            params["mirror"] = mirror
        proxied_artwork = f"/api/library/artwork?{urlencode(params)}"
    return {
        "id": track_id,
        "title": track.get("title") or "Untitled",
        "artist": (track.get("user") or {}).get("name") or "Unknown artist",
        "artwork": proxied_artwork,
        "duration": track.get("duration", 0),
    }


def fetch_artwork_bytes(src: str, mirror: str = "") -> tuple[str, bytes] | None:
    while True:
        with _artwork_lock:
            cached = _artwork_cache.get(src)
            if cached:
                return cached
            pending = _artwork_inflight.get(src)
            if pending is None:
                event = Event()
                _artwork_inflight[src] = event
                break
        pending.wait(timeout=15)

    try:
        candidates: list[str] = [src]
        parsed = urlsplit(src)
        if parsed.path.startswith("/content/"):
            if mirror.startswith("https://"):
                candidates.append(f"{mirror.rstrip('/')}{parsed.path}")
            for host in ARTWORK_MIRROR_HOSTS:
                candidates.append(f"{host}{parsed.path}")
            if parsed.path.endswith("/480x480.jpg"):
                alt_path = parsed.path[:-12] + "/150x150.jpg"
                candidates.append(f"{parsed.scheme}://{parsed.netloc}{alt_path}")
                if mirror.startswith("https://"):
                    candidates.append(f"{mirror.rstrip('/')}{alt_path}")

        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            try:
                req = Request(candidate, headers={
                    "User-Agent": "Resonance/0.1 (+local visual study)",
                    "Accept": "image/*,*/*;q=0.8",
                })
                with urlopen(req, timeout=5) as response:
                    content_type = response.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
                    if not content_type.startswith("image/"):
                        continue
                    data = response.read(MAX_ARTWORK_BYTES + 1)
                    if not data or len(data) > MAX_ARTWORK_BYTES:
                        continue
                    entry = (content_type, data)
                    with _artwork_lock:
                        if len(_artwork_cache) > 120:
                            _artwork_cache.clear()
                        _artwork_cache[src] = entry
                    return entry
            except (HTTPError, URLError, TimeoutError, OSError, ValueError):
                continue
        return None
    finally:
        with _artwork_lock:
            done = _artwork_inflight.pop(src, None)
            if done:
                done.set()


def sample_library_tracks() -> list[dict]:
    with audius_request("/tracks/trending", {"limit": "60"}) as response:
        tracks = json.load(response).get("data", [])
    return [summary for track in tracks if (summary := track_summary(track, require_artwork=True))]


def featured_tracks() -> list[dict]:
    global _featured_cache
    with _featured_lock:
        if _featured_cache:
            cached_at, cached_tracks = _featured_cache
            ttl = FEATURED_CACHE_SECONDS if len(cached_tracks) >= 24 else 15
            if time.monotonic() - cached_at < ttl:
                return cached_tracks
        found: dict[str, dict] = {}
        try:
            for track in audius_tracks_batch(FEATURED_TRACK_IDS):
                summary = track_summary(track, require_artwork=True)
                if summary:
                    if summary["id"] in FEATURED_DISPLAY:
                        summary["title"], summary["artist"] = FEATURED_DISPLAY[summary["id"]]
                    found[summary["id"]] = summary
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            print(f"[resonance-local] batch featured fetch unavailable: {error}")

        missing = [tid for tid in FEATURED_TRACK_IDS if tid not in found]
        if missing:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {pool.submit(audius_track, track_id): track_id for track_id in missing}
                for future in as_completed(futures):
                    track_id = futures[future]
                    try:
                        summary = track_summary(future.result(), require_artwork=True)
                        if summary:
                            if track_id in FEATURED_DISPLAY:
                                summary["title"], summary["artist"] = FEATURED_DISPLAY[track_id]
                            found[track_id] = summary
                    except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
                        print(f"[resonance-local] featured track {track_id} unavailable: {error}")

        ordered = [found[track_id] for track_id in FEATURED_TRACK_IDS if track_id in found]
        if len(ordered) < 24:
            try:
                for track in sample_library_tracks():
                    if len(ordered) >= COLLECTION_SIZE:
                        break
                    if track["id"] not in found:
                        ordered.append(track)
                        found[track["id"]] = track
            except (HTTPError, URLError, TimeoutError, ValueError) as error:
                print(f"[resonance-local] collection sample unavailable: {error}")
        if ordered:
            _featured_cache = (time.monotonic(), ordered)
        return ordered


class Handler(BaseHTTPRequestHandler):
    server_version = "ResonanceLocal/1"

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/api/health":
            self._json(200, {"ok": True, "service": "local-audio-analysis"})
            return
        params = parse_qs(url.query)
        try:
            if url.path == "/api/library/featured":
                tracks = featured_tracks()
                if not tracks:
                    self._json(502, {"error": "The featured Audius tracks are unavailable right now."})
                    return
                self._json(200, {"tracks": tracks})
                return
            if url.path == "/api/library/search":
                query = params.get("q", [""])[0].strip()[:100]
                if len(query) < 2:
                    self._json(200, {"tracks": []})
                    return
                with audius_request("/tracks/search", {"query": query, "limit": "14"}) as response:
                    tracks = json.load(response).get("data", [])
                self._json(200, {"tracks": [summary for track in tracks if (summary := track_summary(track))]})
                return
            if url.path == "/api/library/artwork":
                src = params.get("src", [""])[0]
                mirror = params.get("mirror", [""])[0]
                if not src.startswith("https://"):
                    self._json(400, {"error": "Invalid artwork URL."})
                    return
                fetched = fetch_artwork_bytes(src, mirror)
                if not fetched:
                    self._json(502, {"error": "Track artwork is unavailable."})
                    return
                content_type, data = fetched
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
            if url.path == "/api/library/audio":
                track_id = params.get("id", [""])[0]
                if not TRACK_ID.fullmatch(track_id):
                    self._json(400, {"error": "Invalid track ID."})
                    return
                track = audius_track(track_id)
                if not (track.get("access") or {}).get("stream", track.get("is_streamable", False)):
                    self._json(403, {"error": "This track is not available for streaming."})
                    return
                try:
                    with audius_request(f"/tracks/{track_id}/stream") as response:
                        data = response.read(MAX_LIBRARY_AUDIO_BYTES + 1)
                except HTTPError as error:
                    if error.code == 404:
                        self._json(424, {"error": "This upload's audio stream is unavailable. You can load a local audio file for this cover."})
                        return
                    raise
                if len(data) > MAX_LIBRARY_AUDIO_BYTES:
                    self._json(413, {"error": "This track is too large for local analysis (40 MB limit)."})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(data)
                return
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            self._json(502, {"error": f"Audius is unavailable for this request: {error}"})
            return
        self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            self._json(404, {"error": "Not found."})
            return
        if self.headers.get("Origin") not in ALLOWED_ORIGINS:
            self._json(403, {"error": "Requests must come from the local Resonance development site."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "Invalid audio upload size."})
            return
        if length <= 0 or length > MAX_AUDIO_BYTES:
            self._json(413, {"error": "Choose an audio file smaller than 250 MB."})
            return
        name = unquote(self.headers.get("X-Audio-File-Name", "track.wav")).replace("/", "_").replace("\\", "_")
        suffix = Path(name).suffix[:12] or ".audio"
        data = self.rfile.read(length)
        if len(data) != length:
            self._json(400, {"error": "The audio upload was incomplete."})
            return

        temp_path: Path | None = None
        output_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(prefix="resonance-", suffix=suffix, dir=ROOT / "cache", delete=False) as temp:
                temp.write(data)
                temp_path = Path(temp.name)
            output_path = temp_path.with_suffix(".analysis.json")
            completed = subprocess.run(
                [sys.executable, str(ANALYZER), str(temp_path), "-o", str(output_path)],
                cwd=ROOT.parent,
                capture_output=True,
                text=True,
                timeout=60 * 60,
                check=False,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip().splitlines()
                message = detail[-1] if detail else "Local audio analysis failed."
                self._json(422, {"error": message})
                return
            result = json.loads(output_path.read_text(encoding="utf-8"))
            result["audio"]["fileName"] = name
            self._json(200, result)
        except subprocess.TimeoutExpired:
            self._json(504, {"error": "Audio analysis took too long and was stopped."})
        except Exception as error:
            self._json(500, {"error": f"Local analysis service error: {error}"})
        finally:
            for path in (temp_path, output_path):
                if path:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass

    def _json(self, status: int, data: dict) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:
        print(f"[resonance-local] {format % args}")


def main() -> None:
    (ROOT / "cache").mkdir(exist_ok=True)
    host = "127.0.0.1"
    port = int(os.environ.get("RESONANCE_ANALYSIS_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Resonance local analysis listening at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
