"""
main.py — Age Detection Entry Point
════════════════════════════════════
Three run modes (choose with --mode):

  image   -> predict age(s) in a single image file
  webcam  -> live webcam feed with real-time annotation (Matplotlib window)
  folder  -> process every image inside a folder

Examples
--------
  python main.py --mode image  --input photo.jpg --output out.jpg
  python main.py --mode webcam
  python main.py --mode folder --input ./photos --output ./results
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2

# ── Project imports ────────────────────────────────────────────────────────
from utils.logger import setup_logging

setup_logging()  # must be called before other project imports that use logging

from config import PREVIEW_SIZE, WEBCAM_INDEX
from core.model_loader import load_model
from core.predictor import AgePredictor
from utils.visualizer import LiveView, annotate_image, save_image, show_image

logger = logging.getLogger(__name__)

# Supported image extensions for folder mode
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ── Mode handlers ──────────────────────────────────────────────────────────

def run_image_mode(predictor: AgePredictor, input_path: str, output_path: str | None) -> None:
    """Detect and annotate ages in a single image."""
    img = cv2.imread(input_path)
    if img is None:
        logger.error("Cannot open image: '%s'", input_path)
        sys.exit(1)

    logger.info("Processing image: '%s'", input_path)
    results = predictor.predict_image(img)

    if not results:
        print("No faces detected.")
    else:
        for r in results:
            print(r)

    annotated = annotate_image(img, results)

    if output_path:
        save_image(output_path, annotated)
    else:
        # Matplotlib-based display — works on all platforms including Windows
        # headless opencv-python builds that lack GTK/Qt/Cocoa support.
        show_image("Age Detection — close window to exit", annotated, wait=True)


def run_webcam_mode(predictor: AgePredictor) -> None:
    """
    Real-time age detection from webcam feed.

    Uses Matplotlib LiveView so the window works even when opencv-python
    was built without GUI support (no cv2.imshow required).
    Close the Matplotlib window to stop.
    """
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        logger.error("Cannot open webcam (index %d).", WEBCAM_INDEX)
        sys.exit(1)

    logger.info("Webcam started. Close the preview window to stop.")

    view = LiveView(title="Age Detection — Live")

    try:
        while not view.closed:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Empty frame received — skipping.")
                continue

            results = predictor.predict_image(frame)
            annotated = annotate_image(frame, results)

            if PREVIEW_SIZE:
                annotated = cv2.resize(annotated, PREVIEW_SIZE)

            view.update(annotated)

    finally:
        cap.release()
        view.close()
        logger.info("Webcam session ended.")


def run_folder_mode(
    predictor: AgePredictor, input_folder: str, output_folder: str | None
) -> None:
    """Process all images in a folder."""
    in_path = Path(input_folder)
    if not in_path.is_dir():
        logger.error("'%s' is not a directory.", input_folder)
        sys.exit(1)

    image_files = [
        p for p in in_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not image_files:
        logger.warning("No images found in '%s'.", input_folder)
        return

    out_path = Path(output_folder) if output_folder else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    logger.info("Found %d image(s) in '%s'.", len(image_files), input_folder)

    for img_file in sorted(image_files):
        img = cv2.imread(str(img_file))
        if img is None:
            logger.warning("Skipping unreadable file: '%s'", img_file.name)
            continue

        results = predictor.predict_image(img)
        annotated = annotate_image(img, results)

        if out_path:
            dest = out_path / img_file.name
            save_image(str(dest), annotated)
        else:
            for r in results:
                print(f"[{img_file.name}]  {r}")


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Age Detection — powered by MobileNetV2 from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["image", "webcam", "folder"],
        default="image",
        help="Run mode (default: image)",
    )
    parser.add_argument(
        "--input", "-i",
        help="Path to input image (image mode) or folder (folder mode).",
    )
    parser.add_argument(
        "--output", "-o",
        help="Path to save annotated output. Omit to display in a window.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download of the model from HuggingFace.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.debug:
        setup_logging(logging.DEBUG)

    logger.info("Initialising age detection system ...")
    model = load_model(force_download=args.force_download)
    predictor = AgePredictor(model)

    if args.mode == "image":
        if not args.input:
            parser.error("--input is required for image mode.")
        run_image_mode(predictor, args.input, args.output)

    elif args.mode == "webcam":
        run_webcam_mode(predictor)

    elif args.mode == "folder":
        if not args.input:
            parser.error("--input is required for folder mode.")
        run_folder_mode(predictor, args.input, args.output)


if __name__ == "__main__":
    main()