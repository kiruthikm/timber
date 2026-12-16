"""Check and correct YOLO-seg labels, one picture at a time.

    python scripts/review_labels.py data/video_dataset

Left / Right   previous / next picture (changes are saved)
Click          select an outline
Delete         remove the selected outline
1 or 2         start a new outline of that class (1 = first name in data.yaml)
Click, click   add corners to the new outline
Enter          finish the new outline
Backspace      remove the last corner
Esc            cancel the new outline
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path

import yaml
from PIL import Image, ImageTk

COLOURS = ("#00ff66", "#ff33cc", "#ffcc00", "#33ccff")


class LabelReview:
    def __init__(self, root: tk.Tk, dataset: Path, start: int = 1) -> None:
        names = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))["names"]
        self.names = [names[i] for i in range(len(names))]
        self.images = sorted((dataset / "images").glob("*/*.jpg"))
        if not self.images:
            raise SystemExit(f"No pictures found in {dataset / 'images'}")
        self.dataset = dataset
        self.root = root
        self.index = min(max(start, 1), len(self.images)) - 1
        self.canvas = tk.Canvas(root, highlightthickness=0, bg="black")
        self.canvas.pack()
        self.status = tk.Label(root, anchor="w", font=("Segoe UI", 11))
        self.status.pack(fill="x")

        self.canvas.bind("<Button-1>", lambda e: self.click(e.x, e.y))
        root.bind("<Left>", lambda e: self.go(-1))
        root.bind("<Right>", lambda e: self.go(1))
        root.bind("<Delete>", lambda e: self.delete())
        root.bind("<Return>", lambda e: self.finish())
        root.bind("<BackSpace>", lambda e: self.undo())
        root.bind("<Escape>", lambda e: self.cancel())
        for cls in range(min(len(self.names), 9)):
            root.bind(str(cls + 1), lambda e, c=cls: self.start_outline(c))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load()

    def label_path(self) -> Path:
        image = self.images[self.index]
        return self.dataset / "labels" / image.parent.name / f"{image.stem}.txt"

    def load(self) -> None:
        image = Image.open(self.images[self.index]).convert("RGB")
        # Fit the screen, leaving room for the title bar, status line and taskbar.
        max_w = self.root.winfo_screenwidth() - 40
        max_h = self.root.winfo_screenheight() - 160
        scale = min(max_w / image.width, max_h / image.height, 1.5)
        self.size = (round(image.width * scale), round(image.height * scale))
        self.photo = ImageTk.PhotoImage(image.resize(self.size))
        self.canvas.config(width=self.size[0], height=self.size[1])

        self.shapes: list[tuple[int, list[float]]] = []
        path = self.label_path()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 7:
                    self.shapes.append((int(parts[0]), [float(v) for v in parts[1:]]))
        self.selected: int | None = None
        self.new_class: int | None = None
        self.new_points: list[float] = []
        self.changed = False
        self.draw()

    def save(self) -> None:
        if not self.changed:
            return
        lines = [f"{cls} " + " ".join(f"{v:.6f}" for v in points) for cls, points in self.shapes]
        self.label_path().write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        self.changed = False

    def screen_points(self, points: list[float]) -> list[float]:
        return [v * self.size[i % 2] for i, v in enumerate(points)]

    def draw(self) -> None:
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for i, (cls, points) in enumerate(self.shapes):
            xy = self.screen_points(points)
            colour = COLOURS[cls % len(COLOURS)]
            self.canvas.create_polygon(
                xy, outline="white" if i == self.selected else colour, fill="",
                width=5 if i == self.selected else 2,
            )
            self.canvas.create_text(
                xy[0], xy[1], text=self.names[cls], fill=colour, anchor="sw",
                font=("Segoe UI", 12, "bold"),
            )
        if self.new_class is not None:
            xy = self.screen_points(self.new_points)
            if len(xy) >= 4:
                self.canvas.create_line(xy, fill="white", width=2)
            for x, y in zip(xy[::2], xy[1::2]):
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="white")

        image = self.images[self.index]
        if self.new_class is None:
            hint = "Left/Right: move   click: select   Delete: remove   " + "   ".join(
                f"{i + 1}: add {name}" for i, name in enumerate(self.names)
            )
        else:
            hint = f"New {self.names[self.new_class]}: click corners, Enter to finish, Esc to cancel"
        self.root.title(f"{self.index + 1}/{len(self.images)}  {image.parent.name}/{image.name}")
        self.status.config(text=hint)

    def click(self, x: int, y: int) -> None:
        nx = min(max(x / self.size[0], 0.0), 1.0)
        ny = min(max(y / self.size[1], 0.0), 1.0)
        if self.new_class is not None:
            self.new_points += [nx, ny]
        else:
            hits = [i for i, (_, p) in enumerate(self.shapes) if _inside(nx, ny, p)]
            # Where outlines overlap, clicking again moves on to the next one.
            if not hits:
                self.selected = None
            elif self.selected in hits:
                self.selected = hits[(hits.index(self.selected) + 1) % len(hits)]
            else:
                self.selected = hits[-1]
        self.draw()

    def start_outline(self, cls: int) -> None:
        self.new_class, self.new_points, self.selected = cls, [], None
        self.draw()

    def finish(self) -> None:
        if self.new_class is None or len(self.new_points) < 6:
            return
        self.shapes.append((self.new_class, self.new_points))
        self.new_class, self.new_points, self.changed = None, [], True
        self.draw()

    def undo(self) -> None:
        if self.new_class is not None:
            del self.new_points[-2:]
            self.draw()

    def cancel(self) -> None:
        self.new_class, self.new_points = None, []
        self.draw()

    def delete(self) -> None:
        if self.selected is None:
            return
        del self.shapes[self.selected]
        self.selected, self.changed = None, True
        self.draw()

    def go(self, step: int) -> None:
        self.save()
        self.index = (self.index + step) % len(self.images)
        self.load()

    def close(self) -> None:
        self.save()
        self.root.destroy()


def _inside(x: float, y: float, points: list[float]) -> bool:
    """Even-odd test: is (x, y) inside the polygon given as [x1, y1, x2, y2, ...]?"""
    corners = list(zip(points[::2], points[1::2]))
    inside = False
    for (x1, y1), (x2, y2) in zip(corners, corners[1:] + corners[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("dataset", nargs="?", default="data/video_dataset", type=Path)
    parser.add_argument("--start", type=int, default=1, help="Picture number to open first.")
    args = parser.parse_args()
    root = tk.Tk()
    LabelReview(root, args.dataset, args.start)
    root.mainloop()


if __name__ == "__main__":
    main()
