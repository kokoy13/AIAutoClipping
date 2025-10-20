# downloader.py
import yt_dlp
import os

def download_video(url, outdir="downloads"):
    os.makedirs(outdir, exist_ok=True)
    ydl_opts = {
        'outtmpl': f'{outdir}/%(id)s.%(ext)s',
        'format': 'mp4/bestvideo+bestaudio',
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return os.path.join(outdir, f"{info['id']}.mp4")
