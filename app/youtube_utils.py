import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
 
import yt_dlp
 
logger = logging.getLogger("nepali-vrs")
 
# Optional cookies file shipped next to this module (prefer the secret below)
COOKIES_FILE = Path(__file__).parent / "cookies.txt"
 
_JS_RUNTIME_NAMES = ("deno", "node")
_NODE_SEARCH_PATHS = [
    "/usr/bin/node",
    "/usr/local/bin/node",
    "/opt/homebrew/bin/node",
    r"C:\Program Files\nodejs\node.exe",
    r"C:\Program Files (x86)\nodejs\node.exe",
]
 
_BOT_MARKERS = ("not a bot", "sign in to confirm", "confirm you’re not a bot", "login_required")
 
 
class YouTubeBlockedError(RuntimeError):
    """YouTube refused the request (bot check / datacenter IP)."""
 
 
# ── Environment helpers ──────────────────────────────────────────────────────
 
def _find_js_runtime() -> tuple[str, str] | None:
    """Return (name, path) of a JS runtime yt-dlp can use, or None."""
    for name in _JS_RUNTIME_NAMES:
        found = shutil.which(name)
        if found:
            return name, found
    for p in _NODE_SEARCH_PATHS:
        if Path(p).exists():
            return "node", p
    return None
 
 
def _prepare_cookie_file() -> Path | None:
    """
    Build a writable cookies file for yt-dlp (it rewrites the file while running,
    and the Space's repo folder may be read-only, so we always use a temp copy).
 
    Priority: YOUTUBE_COOKIES secret > cookies.txt next to this file.
    """
    secret = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if secret:
        text = secret if secret.startswith("#") else "# Netscape HTTP Cookie File\n" + secret
        dest = Path(tempfile.gettempdir()) / "yt_cookies.txt"
        dest.write_text(text + "\n", encoding="utf-8")
        return dest
 
    if COOKIES_FILE.exists() and COOKIES_FILE.stat().st_size > 100:
        dest = Path(tempfile.gettempdir()) / "yt_cookies.txt"
        shutil.copyfile(COOKIES_FILE, dest)
        return dest
 
    return None
 
 
def _is_bot_error(message: str) -> bool:
    low = message.lower()
    return any(marker in low for marker in _BOT_MARKERS)
 
 
# ── yt-dlp configuration ─────────────────────────────────────────────────────
 
def _get_ydl_opts(output_dir: Path, cookie_file: Path | None, player_clients: list[str]) -> dict:
    opts: dict = {
        # We only need frames for embeddings, so a small file is plenty (and downloads faster)
        "format": "b[height<=480][ext=mp4]/bv*[height<=480]+ba/b[height<=480]/b",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "merge_output_format": "mp4",
        "retries": 2,
        "fragment_retries": 2,
        "socket_timeout": 30,
        "noplaylist": True,
        "extractor_args": {"youtube": {"player_client": player_clients}},
    }
 
    # JS runtime: this is a top-level yt-dlp option (not an extractor arg).
    runtime = _find_js_runtime()
    if runtime:
        name, path = runtime
        opts["js_runtimes"] = {name: {"path": path}}
        logger.info(f"JS runtime: {name} at {path}")
    else:
        logger.warning("No JS runtime (deno/node) found - some YouTube formats will be unavailable")
 
    proxy = os.environ.get("YTDLP_PROXY", "").strip()
    if proxy:
        opts["proxy"] = proxy
        logger.info("Using proxy from YTDLP_PROXY")
 
    if cookie_file:
        opts["cookiefile"] = str(cookie_file)
 
    return opts
 
 
def download_youtube_video(url: str, output_dir: Path) -> Path:
    """
    Download a YouTube video into output_dir and return the file path.
 
    Tries several player clients. Clients that cannot use cookies (android/ios)
    are only tried when no cookies are configured.
 
    Raises:
        YouTubeBlockedError: YouTube demanded a sign-in / bot check on every attempt.
        RuntimeError: any other failure.
    """
    output_dir.mkdir(exist_ok=True, parents=True)
    cookie_file = _prepare_cookie_file()
    logger.info(f"Cookies configured: {bool(cookie_file)} | Proxy configured: {bool(os.environ.get('YTDLP_PROXY'))}")
 
    if cookie_file:
        attempts = [["tv", "web_safari"], ["mweb"], ["web"]]
    else:
        attempts = [["android_vr"], ["tv"], ["web_safari"], ["mweb"]]
 
    last_error = "Unknown error"
    bot_blocked = 0
 
    for n, clients in enumerate(attempts, 1):
        logger.info(f"Download attempt {n}/{len(attempts)} | clients={clients}")
        try:
            opts = _get_ydl_opts(output_dir, cookie_file, clients)
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    raise RuntimeError("Could not extract video info - the video may be private or unavailable")
                video_id = info.get("id", "")
                duration = info.get("duration") or 0
                if duration > 3600:
                    logger.warning(f"Video is very long ({duration}s)")
 
            video_path = _find_downloaded_file(output_dir, video_id)
            if video_path is None:
                raise RuntimeError("File not found after download")
            if video_path.stat().st_size < 1024:
                raise RuntimeError("Downloaded file is too small")
 
            logger.info(f"Download OK: {video_path.name} ({video_path.stat().st_size / 1024 / 1024:.1f} MB)")
            return video_path
 
        except yt_dlp.utils.DownloadError as e:
            last_error = str(e)
            logger.warning(f"  Attempt {n} failed: {last_error[:200]}")
            if _is_bot_error(last_error):
                bot_blocked += 1
                continue  # a different client may pass; no need to wait
            if n < len(attempts):
                time.sleep(2)
        except Exception as e:
            last_error = str(e)
            logger.error(f"  Unexpected error: {last_error}", exc_info=True)
            if n < len(attempts):
                time.sleep(2)
 
    if bot_blocked == len(attempts):
        raise YouTubeBlockedError(
            "YouTube blocked this server (bot check on every attempt). "
            "Upload the video file instead, or ask the Space owner to add a "
            "YOUTUBE_COOKIES or YTDLP_PROXY secret."
        )
    raise RuntimeError(f"YouTube download failed after {len(attempts)} attempts. Last error: {last_error}")
 
 
def copy_uploaded_video(src_path: str | Path, output_dir: Path) -> Path:
    """Copy a user-uploaded video into output_dir so it can go through split_video()."""
    src = Path(src_path)
    if not src.exists() or src.stat().st_size < 1024:
        raise RuntimeError("The uploaded video is missing or empty")
    output_dir.mkdir(exist_ok=True, parents=True)
    dest = output_dir / f"upload{src.suffix.lower() or '.mp4'}"
    shutil.copyfile(src, dest)
    return dest
 
 
def _find_downloaded_file(output_dir: Path, video_id: str) -> Path | None:
    """Find the downloaded video: exact {video_id}.ext first, else the largest video file."""
    video_extensions = {".mp4", ".webm", ".mkv", ".avi", ".mov", ".m4v"}
 
    if video_id:
        for ext in video_extensions:
            candidate = output_dir / f"{video_id}{ext}"
            if candidate.exists() and candidate.stat().st_size > 1024:
                return candidate
 
    candidates = [
        f for f in output_dir.iterdir()
        if f.suffix.lower() in video_extensions
        and f.stat().st_size > 1024
        and not f.name.startswith(".")
    ]
    return max(candidates, key=lambda f: f.stat().st_size) if candidates else None
 
 
# ── ffprobe / ffmpeg ─────────────────────────────────────────────────────────
 
def get_video_duration(video_path: Path) -> float:
    """Return the video duration in seconds using ffprobe."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video_path)],
            capture_output=True, text=True, timeout=20,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe error: {result.stderr.strip()}")
        return float(json.loads(result.stdout)["format"]["duration"])
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffprobe timed out - video may be corrupted")
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise RuntimeError(f"Could not parse ffprobe output: {e}")
 
 
def split_video(video_path: Path, output_dir: Path, chunk_duration: int = 10) -> list:
    """Split a video into fixed-length chunks. Returns a sorted list of chunk paths."""
    output_dir.mkdir(exist_ok=True, parents=True)
    chunk_paths = []
 
    duration = get_video_duration(video_path)
    num_chunks = int(duration // chunk_duration) + (1 if duration % chunk_duration > 0 else 0)
    logger.info(f"Duration {duration:.1f}s -> {num_chunks} chunks of {chunk_duration}s")
 
    for start_time in range(0, int(duration), chunk_duration):
        end_time = min(start_time + chunk_duration, int(duration))
        chunk_path = output_dir / f"{video_path.stem}_chunk_{start_time:05d}_{end_time:05d}.mp4"
 
        if chunk_path.exists() and chunk_path.stat().st_size > 1024:
            chunk_paths.append(chunk_path)
            continue
 
        ok = _run_ffmpeg_split(video_path, chunk_path, start_time, chunk_duration, reencode=False)
        if not ok:
            ok = _run_ffmpeg_split(video_path, chunk_path, start_time, chunk_duration, reencode=True)
 
        if ok and chunk_path.exists() and chunk_path.stat().st_size > 1024:
            chunk_paths.append(chunk_path)
        else:
            logger.warning(f"Skipping chunk {start_time}s - could not create")
 
    if not chunk_paths:
        raise RuntimeError("No video chunks could be created from the video")
 
    logger.info(f"Created {len(chunk_paths)} chunks")
    return sorted(chunk_paths)
 
 
def _run_ffmpeg_split(video_path: Path, chunk_path: Path, start_time: int, duration: int, reencode: bool) -> bool:
    """Extract one chunk with ffmpeg. Returns True on success."""
    if reencode:
        cmd = [
            "ffmpeg", "-y", "-ss", str(start_time), "-i", str(video_path), "-t", str(duration),
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-c:a", "aac", "-b:a", "64k", "-loglevel", "error", str(chunk_path),
        ]
        timeout = 120
    else:
        cmd = [
            "ffmpeg", "-y", "-ss", str(start_time), "-i", str(video_path), "-t", str(duration),
            "-c", "copy", "-avoid_negative_ts", "make_zero", "-loglevel", "error", str(chunk_path),
        ]
        timeout = 60
 
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        logger.warning(f"ffmpeg timed out for chunk at {start_time}s")
        return False
    except Exception as e:
        logger.warning(f"ffmpeg exception for chunk at {start_time}s: {e}")
        return False
 
 
def cleanup_chunks(directory: Path) -> None:
    """Remove a directory and everything in it."""
    try:
        if directory.exists() and directory.is_dir():
            shutil.rmtree(directory)
            logger.info(f"Cleaned up: {directory}")
    except Exception as e:
        logger.warning(f"Failed to clean up {directory}: {e}")
 
 
def validate_ffmpeg_installed() -> bool:
    """Check that ffmpeg and ffprobe are available (adds common install folders to PATH)."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return True
 
    for bin_dir in [str(Path(__file__).parent / "ffmpeg"), "/usr/bin", "/usr/local/bin",
                    r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"]:
        p = Path(bin_dir)
        ff = p / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        fp = p / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if ff.exists() and fp.exists():
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            return True
 
    logger.error("ffmpeg/ffprobe not found. Add `ffmpeg` to packages.txt on Hugging Face Spaces.")
    return False