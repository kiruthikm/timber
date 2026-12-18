"""Mark the truck-bay zone on one frame from your fixed camera and print the config lines.

    python scripts/set_roi.py --source data/raw/20261212_131916.mp4 --at 50
    python scripts/set_roi.py --source rtsp://camera.local/stream1
    python scripts/set_roi.py --source frame.jpg --profile my_bay

The zone is where the grapple (with the logs it holds) is over the truck. A load is counted
when the grapple leaves it, so cover the truck bed and the space above it, and leave out the
log piles the grapple picks from.

Click          add a corner (three or more)
Backspace      remove the last corner
Enter          finish and print the config lines
Esc            quit without printing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def grab_frame(source: str, at_sec: float = 0.0) -> np.ndarray:
    """One BGR frame from an image file, a video file (at ``at_sec``) or a camera URL."""
    path = Path(source)
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        frame = cv2.imread(str(path))
        if frame is None:
            raise SystemExit(f"Could not read the picture: {source}")
        return frame

    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise SystemExit(f"Could not open: {source}")
        is_file = path.is_file()
        if is_file and at_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise SystemExit(f"Could not read a frame from: {source}")
        return frame
    finally:
        cap.release()


def normalize_points(points: list[tuple[float, float]], width: int, height: int) -> list[list[float]]:
    """Pixel corners to 0-1 coordinates, clamped to the frame and rounded for the config."""
    return [
        [round(min(max(x / width, 0.0), 1.0), 3), round(min(max(y / height, 0.0), 1.0), 3)]
        for x, y in points
    ]


def format_config(polygon: list[list[float]], profile: str | None = None) -> str:
    """YAML lines to paste into ``config/settings.yaml``."""
    indent = "      " if profile else "    "
    rows = "\n".join(f"{indent}- [{x}, {y}]" for x, y in polygon)
    if profile:
        return f"video:\n  roi_profiles:\n    {profile}:\n{rows}\n"
    return f"video:\n  roi_polygon_norm:\n{rows}\n"


def pick_polygon(frame: np.ndarray) -> list[tuple[float, float]] | None:
    """Show ``frame`` and let the user click corners. Returns pixel corners or None."""
    import tkinter as tk

    from PIL import Image, ImageTk

    height, width = frame.shape[:2]
    root = tk.Tk()
    root.title("Mark the truck-bay zone")
    max_w, max_h = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 160
    scale = min(max_w / width, max_h / height, 1.0)
    size = (round(width * scale), round(height * scale))
    photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(size))
    canvas = tk.Canvas(root, width=size[0], height=size[1], highlightthickness=0, bg="black")
    canvas.pack()
    status = tk.Label(root, anchor="w", font=("Segoe UI", 11))
    status.pack(fill="x")

    corners: list[tuple[float, float]] = []
    result: dict[str, list[tuple[float, float]] | None] = {"polygon": None}

    def draw() -> None:
        canvas.delete("all")
        canvas.create_image(0, 0, image=photo, anchor="nw")
        flat = [v * scale for point in corners for v in point]
        if len(corners) >= 3:
            canvas.create_polygon(flat, outline="#00e5ff", fill="", width=3)
        elif len(corners) == 2:
            canvas.create_line(flat, fill="#00e5ff", width=3)
        for x, y in zip(flat[::2], flat[1::2]):
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="white")
        status.config(
            text=f"{len(corners)} corners. Click to add, Backspace to undo, Enter to finish (3 or more)."
        )

    def click(event: "tk.Event") -> None:
        corners.append((event.x / scale, event.y / scale))
        draw()

    def undo(_event: "tk.Event | None" = None) -> None:
        if corners:
            corners.pop()
            draw()

    def finish(_event: "tk.Event | None" = None) -> None:
        if len(corners) >= 3:
            result["polygon"] = list(corners)
            root.destroy()

    canvas.bind("<Button-1>", click)
    root.bind("<BackSpace>", undo)
    root.bind("<Return>", finish)
    root.bind("<Escape>", lambda _e: root.destroy())
    draw()
    root.mainloop()
    return result["polygon"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--source", required=True, help="Picture, video file, or rtsp:// / http:// camera URL.")
    parser.add_argument("--at", type=float, default=0.0, help="Seconds into a video file to take the frame from.")
    parser.add_argument(
        "--profile",
        default=None,
        help="Print the zone as a named profile under video.roi_profiles instead of video.roi_polygon_norm.",
    )
    args = parser.parse_args(argv)

    frame = grab_frame(args.source, args.at)
    polygon = pick_polygon(frame)
    if polygon is None:
        print("No zone chosen.", file=sys.stderr)
        return 1

    height, width = frame.shape[:2]
    snippet = format_config(normalize_points(polygon, width, height), args.profile)
    print("\nPaste this into config/settings.yaml (replace the matching section):\n")
    print(snippet)
    if args.profile:
        print(f"Then pick '{args.profile}' as the camera angle, or set video.active_roi_profile: {args.profile}.")
    else:
        print("Videos and live streams use this zone when the camera angle is 'Configured zone'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
