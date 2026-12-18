"""Record the camera stream to recordings/ in 1-minute .mp4 segments.

Recording only (no face analysis) so no frames are dropped; analyse afterwards with
    python app.py --source recordings/<file>.mp4 --every-frame --no-display

Usage:
    python recorder.py --source cctv --minutes 10
"""
import argparse
import time

from video_source import VideoSource


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cctv")
    ap.add_argument("--minutes", type=float, default=10)
    args = ap.parse_args()

    video = VideoSource(args.source, record=True)
    print(f"Recording for {args.minutes} min... (Ctrl+C to stop)")
    end = time.time() + args.minutes * 60
    try:
        while time.time() < end:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        video.release()
        print(f"Frames received {video.frames_read}, reconnects {video.reconnects}")
        for f in video.recorder.files:
            print("  ", f)


if __name__ == "__main__":
    main()
