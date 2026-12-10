"""Download a single URL as a WAV file for local conversion."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit


def download(url, target):
    parsed = urlsplit(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("http または https で始まるURLを指定してください")
    target = Path(target).expanduser().resolve()
    if target.suffix.lower() != ".wav":
        raise ValueError("保存先は .wav ファイルを指定してください")
    if target.exists():
        raise FileExistsError(f"保存先にファイルが存在します: {target}")
    executable = shutil.which("yt-dlp")
    if not executable:
        raise RuntimeError("yt-dlp が見つかりません。brew install yt-dlp を実行してください")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg が見つかりません。brew install ffmpeg を実行してください")
    with tempfile.TemporaryDirectory(prefix=".zunda-download-", dir=target.parent) as temp:
        template = str(Path(temp) / "audio.%(ext)s")
        command = [executable, "--ignore-config", "--no-playlist", "--no-progress", "--no-overwrites",
                   "-f", "bestaudio/best", "-x", "--audio-format", "wav", "-o", template, "--", url.strip()]
        subprocess.run(command, check=True)
        result = Path(temp) / "audio.wav"
        if not result.is_file() or result.stat().st_size == 0:
            raise RuntimeError("yt-dlp が音声ファイルを生成しませんでした")
        os.link(result, target)
    return target
