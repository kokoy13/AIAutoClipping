import argparse
import os
import cv2
import ffmpeg
from datetime import datetime
from downloader import download_video
from scene_detect import detect_scenes
from clip_scorer import CLIPScorer


def reencode_video(input_path):
    """
    Re-encode video agar stabil untuk pemrosesan (sinkron audio/video, frame normal).
    """
    os.makedirs("downloads", exist_ok=True)
    output_path = os.path.join("downloads", "fixed_input.mp4")

    print("[*] Re-encoding video to fully synced H.264/AAC format...")
    (
        ffmpeg
        .input(input_path, fflags='+genpts', err_detect='ignore_err', threads=4)
        .output(
            output_path,
            vcodec='libx264',
            preset='medium',
            crf=22,
            acodec='aac',
            audio_bitrate='192k',
            ar='44100',
            movflags='+faststart',
            vsync='cfr',              # gunakan constant frame rate
            loglevel='quiet'
        )
        .overwrite_output()
        .run()
    )
    print(f"[*] Re-encoded video saved as: {output_path}")
    return output_path


def cut_video(input_file, start, end, output_file):
    """
    Potong video berdasarkan waktu (detik) dengan sinkronisasi ulang timestamp.
    """
    duration = end - start
    (
        ffmpeg
        .input(input_file, ss=start, t=duration, hwaccel='auto')
        .output(
            output_file,
            vcodec='libx264',
            crf=23,
            preset='fast',
            acodec='aac',
            movflags='+faststart',
            vsync='cfr',
            loglevel='quiet'
        )
        .overwrite_output()
        .run()
    )

    print(f"[*] Clip saved as: {output_file} ({duration:.1f}s)")


def main(url, prompt):
    print("[1] Downloading video...")
    video_path = download_video(url)

    print("[2] Re-encoding for stable decoding...")
    fixed_video = reencode_video(video_path)

    print("[3] Detecting scenes...")
    scenes = detect_scenes(fixed_video)

    print("[4] Scoring scenes with CLIP...")
    scorer = CLIPScorer()
    cap = cv2.VideoCapture(fixed_video)
    scores = []

    for (start, end) in scenes:
        duration = end - start
        if duration < 30 or duration > 60:
            continue  # hanya ambil scene berdurasi 30–60 detik

        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        success, frame = cap.read()
        if success:
            score = scorer.score(frame, prompt)
            scores.append((score, start, end))

    cap.release()

    if not scores:
        print("[!] Tidak ada scene berdurasi 30–60 detik ditemukan.")
        return

    scores.sort(reverse=True)
    top_scene = scores[0]
    print(f"[5] Best scene: {top_scene[1]:.2f}–{top_scene[2]:.2f} (score {top_scene[0]:.2f})")

    # buat folder output jika belum ada
    os.makedirs("output", exist_ok=True)
    
    # buat prefix waktu
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_file = os.path.join("output", f"{timestamp}_video.mp4")

    cut_video(fixed_video, top_scene[1], top_scene[2], output_file)

    print(f"[6] ✅ Final clip generated: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    main(args.url, args.prompt)
