import argparse
import os
import time

import cv2


def parse_args():
    ap = argparse.ArgumentParser(description="Display LIBERO HUD frames from a shared directory")
    ap.add_argument("--state_dir", required=True)
    ap.add_argument("--window_name", default="OpenVLA HUD")
    ap.add_argument("--poll_ms", type=int, default=50)
    return ap.parse_args()


def main():
    args = parse_args()
    frame_path = os.path.join(args.state_dir, "hud_latest.png")
    stop_path = os.path.join(args.state_dir, "STOP")

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    last_mtime = None
    last_image = None

    try:
        while True:
            if os.path.exists(stop_path):
                break

            if os.path.exists(frame_path):
                mtime = os.path.getmtime(frame_path)
                if last_mtime is None or mtime != last_mtime:
                    image = cv2.imread(frame_path)
                    if image is not None:
                        last_image = image
                        last_mtime = mtime

            if last_image is not None:
                cv2.imshow(args.window_name, last_image)

            key = cv2.waitKey(args.poll_ms) & 0xFF
            if key in (27, ord("q")):
                break

            time.sleep(args.poll_ms / 1000.0)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
