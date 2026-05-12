"""
utils/visualizer.py
───────────────────
Draws bounding boxes and age labels on images or webcam frames.
Returns annotated copies (never mutates the original).

Display uses Matplotlib instead of cv2.imshow() to avoid the
"function is not implemented" error on Windows / headless builds of
opencv-python that were compiled without GTK / Qt / Cocoa support.
"""

from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from core.predictor import AgeResult

# ── Style constants (BGR — used by cv2 drawing functions) ──────────────────
BOX_COLOR: Tuple[int, int, int]     = (0, 230, 118)   # green
TEXT_COLOR: Tuple[int, int, int]    = (255, 255, 255)  # white
TEXT_BG_COLOR: Tuple[int, int, int] = (0, 180, 90)
BOX_THICKNESS: int  = 2
FONT                = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float   = 0.75
FONT_THICKNESS: int = 2


# ── Drawing ────────────────────────────────────────────────────────────────

def annotate_image(
    bgr_image: np.ndarray,
    results: List[AgeResult],
) -> np.ndarray:
    """
    Draw bounding boxes and predicted ages on a copy of *bgr_image*.

    Args:
        bgr_image: Original OpenCV BGR image.
        results:   List of AgeResult from AgePredictor.

    Returns:
        Annotated BGR copy of the image.
    """
    annotated = bgr_image.copy()

    for r in results:
        # Bounding box
        cv2.rectangle(
            annotated,
            (r.x, r.y),
            (r.x + r.w, r.y + r.h),
            BOX_COLOR,
            BOX_THICKNESS,
        )

        label = f"Age: ~{r.age_rounded}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, FONT, FONT_SCALE, FONT_THICKNESS
        )

        # Label background (above the box)
        bg_y1 = max(0, r.y - text_h - baseline - 6)
        cv2.rectangle(
            annotated,
            (r.x, bg_y1),
            (r.x + text_w + 4, r.y),
            TEXT_BG_COLOR,
            cv2.FILLED,
        )

        # Label text
        cv2.putText(
            annotated,
            label,
            (r.x + 2, r.y - baseline - 2),
            FONT,
            FONT_SCALE,
            TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return annotated


# ── Display (Matplotlib — works on every platform) ─────────────────────────

def _bgr_to_rgb(bgr_image: np.ndarray) -> np.ndarray:
    """Convert OpenCV BGR to RGB for Matplotlib rendering."""
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def show_image(title: str, bgr_image: np.ndarray, wait: bool = True) -> None:
    """
    Display *bgr_image* in a Matplotlib window.

    Uses Matplotlib instead of cv2.imshow() so it works on any platform,
    including Windows builds of opencv-python without GUI support.

    Args:
        title:     Figure title.
        bgr_image: OpenCV BGR image to display.
        wait:      If True, block until the window is closed.
    """
    rgb = _bgr_to_rgb(bgr_image)
    h, w = rgb.shape[:2]

    dpi = 100
    fig_w = max(6, w / dpi)
    fig_h = max(4, h / dpi)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.imshow(rgb)
    ax.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()

    if wait:
        plt.show()        # blocks until user closes the window
    else:
        plt.pause(0.001)  # non-blocking refresh (used in webcam loop)


# ── Webcam live-view helper ────────────────────────────────────────────────

class LiveView:
    """
    Reusable Matplotlib figure for the webcam loop.

    Keeps a single figure open and updates it in-place each frame,
    which is much faster than creating a new figure per frame.

    Usage:
        view = LiveView(title="Webcam")
        while capturing:
            view.update(annotated_bgr_frame)
            if view.closed:
                break
        view.close()
    """

    def __init__(self, title: str = "Age Detection") -> None:
        plt.ion()  # interactive (non-blocking) mode
        self._fig, self._ax = plt.subplots(figsize=(9, 6))
        self._fig.suptitle(f"{title}  —  close this window to stop", fontsize=10)
        self._ax.axis("off")
        self._im_handle = None
        self._snapshot_count = 0

    @property
    def closed(self) -> bool:
        """True once the user closes the Matplotlib window."""
        return not plt.fignum_exists(self._fig.number)

    def update(self, bgr_frame: np.ndarray) -> None:
        """Render a new BGR frame into the live window."""
        rgb = _bgr_to_rgb(bgr_frame)
        if self._im_handle is None:
            self._im_handle = self._ax.imshow(rgb)
        else:
            self._im_handle.set_data(rgb)
        self._fig.canvas.flush_events()
        plt.pause(0.001)

    def save_snapshot(self, bgr_frame: np.ndarray) -> str:
        """Save the current frame to disk and return the filename."""
        self._snapshot_count += 1
        fname = f"snapshot_{self._snapshot_count:03d}.jpg"
        save_image(fname, bgr_frame)
        return fname

    def close(self) -> None:
        plt.ioff()
        plt.close(self._fig)


# ── File I/O ───────────────────────────────────────────────────────────────

def save_image(path: str, bgr_image: np.ndarray) -> None:
    """Save annotated BGR image to disk."""
    cv2.imwrite(path, bgr_image)
    print(f"[Visualizer] Saved -> '{path}'")