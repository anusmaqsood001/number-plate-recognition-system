# =============================================================================
# main.py — CLI Entry Point for ANPR System
# Run this directly to process a video from the command line.
#
# Usage:
#   python main.py --video path/to/your/video.mp4
# =============================================================================

import argparse
import importlib
import sys

import numpy as np


def _check_numpy_compatibility() -> None:
    """Fail fast if the current NumPy version is incompatible with the installed models."""
    version = tuple(int(part) for part in np.__version__.split(".")[:2])
    if version >= (2, 0):
        raise RuntimeError(
            "Detected NumPy 2.x. This ANPR system requires NumPy 1.x for compatible compiled modules. "
            "Please install a supported version such as 'numpy<2' and recreate the environment."
        )


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ANPR — Automatic Number Plate Recognition from Video",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to the input video file (e.g., traffic.mp4)",
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point for CLI execution."""
    args = parse_arguments()

    try:
        _check_numpy_compatibility()

        # Import heavy model modules only after verifying NumPy compatibility.
        core_processor = importlib.import_module("core.processor")
        ANPRProcessor = getattr(core_processor, "ANPRProcessor")

        processor = ANPRProcessor()
        result = processor.process_video(args.video)

        # Print top unique plates detected
        if result.detections:
            unique_plates = list({d.plate_text for d in result.detections})
            print(f"\n[SUMMARY] Unique plates detected ({len(unique_plates)}):")
            for plate in sorted(unique_plates):
                print(f"   • {plate}")
        else:
            print("\n[SUMMARY] No license plates were detected in this video.")

    except FileNotFoundError as exc:
        print(f"\n[ERROR] File not found: {exc}")
        sys.exit(1)

    except RuntimeError as exc:
        print(f"\n[ERROR] Processing failed: {exc}")
        sys.exit(1)

    except KeyboardInterrupt:
        print("\n[INFO] Processing interrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
