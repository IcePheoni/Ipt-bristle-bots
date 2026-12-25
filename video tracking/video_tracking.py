import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# ================= SETTINGS =================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"           # Tracked CSVs:      data/<video_name>_tracking.csv
ANNOTATED_DIR = BASE_DIR / "annotated" # Annotated videos:  annotated/<video_name>_annotated.mp4

VIDEO_PATH = None                # Or set a default path like BASE_DIR / "videos" / "run.mp4"
OUTPUT_CSV = None                # Auto-named to data/<video_name>_tracking.csv when None
ARUCO_DICT = cv2.aruco.DICT_4X4_50
ALLOWED_IDS = None               # e.g. [0, 1, 6] to ignore false positives, or None for all
SAVE_VIDEO = True                # Auto-saves to annotated/<video_name>_annotated.mp4
ALIGN_MOTION = True              # Shift each bot's tag angle by its constant offset to match travel direction
SHOW_PREVIEW = True              # Set False to process faster without a window
# ============================================


def build_detector(dict_id: int) -> cv2.aruco.ArucoDetector:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    parameters = cv2.aruco.DetectorParameters()
    return cv2.aruco.ArucoDetector(aruco_dict, parameters)


def compute_pose_2d(pts: np.ndarray) -> tuple[float, float, float, float]:
    """Return (cx, cy, theta_rad, theta_deg) from a marker's 4 corners.

    Corner order from OpenCV ArUco is: top-left (0), top-right (1),
    bottom-right (2), bottom-left (3). Orientation points from
    bottom-left (3) to top-left (0) in image coordinates (+x right, +y down).
    """
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    dx = float(pts[0][0] - pts[3][0])
    dy = float(pts[0][1] - pts[3][1])
    theta_rad = float(np.arctan2(dy, dx))
    theta_deg = float(np.degrees(theta_rad))
    return cx, cy, theta_rad, theta_deg


def draw_overlay(frame: np.ndarray, corners, ids, poses: list[tuple[int, float, float, float, float]]) -> None:
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    for marker_id, cx, cy, theta_rad, theta_deg in poses:
        center = (int(round(cx)), int(round(cy)))
        arrow_len = 25
        tip = (
            int(round(cx + arrow_len * np.cos(theta_rad))),
            int(round(cy + arrow_len * np.sin(theta_rad))),
        )
        cv2.circle(frame, center, 4, (0, 0, 255), -1)
        cv2.arrowedLine(frame, center, tip, (255, 0, 0), 2, tipLength=0.3)
        label = f"ID {marker_id}: ({cx:.0f}, {cy:.0f}) {theta_deg:.1f} deg"
        cv2.putText(
            frame,
            label,
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


def wrap_rad(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def estimate_motion_offsets(
    detections_by_frame: list[list[tuple[int, float, float, float, float, np.ndarray]]],
    step: int = 5,
    min_dist_px: float = 5.0,
) -> dict[int, float]:
    """Estimate constant per-ID angle offset (rad) aligning tag angle with motion direction."""
    per_id: dict[int, list[tuple[int, float, float, float]]] = {}
    for frame_idx, dets in enumerate(detections_by_frame):
        for marker_id, cx, cy, theta_rad, _, _ in dets:
            per_id.setdefault(marker_id, []).append((frame_idx, cx, cy, theta_rad))

    offsets: dict[int, float] = {}
    for marker_id, entries in sorted(per_id.items()):
        arr = np.asarray(entries, dtype=np.float64)
        if len(arr) <= step:
            offsets[marker_id] = 0.0
            continue
        dx = arr[step:, 1] - arr[:-step, 1]
        dy = arr[step:, 2] - arr[:-step, 2]
        dist = np.hypot(dx, dy)
        mask = (arr[step:, 0] - arr[:-step, 0] == step) & (dist > min_dist_px)
        if mask.sum() == 0:
            offsets[marker_id] = 0.0
            print(f"ID {marker_id}: no moving samples found; keeping raw angle.")
            continue
        vel_ang = np.arctan2(dy[mask], dx[mask])
        diff = vel_ang - arr[:-step, 3][mask]
        c = float(np.mean(np.cos(diff)))
        s = float(np.mean(np.sin(diff)))
        offset = float(np.arctan2(s, c))
        offsets[marker_id] = offset
        print(
            f"ID {marker_id}: motion offset = {np.degrees(offset):+.1f} deg "
            f"(R={np.hypot(c, s):.3f}, n={int(mask.sum())} moving samples)"
        )
    return offsets


def track_video(
    video_path: Path,
    output_csv: Path,
    show_preview: bool = True,
    allowed_ids: set[int] | None = None,
    save_video: Path | None = None,
    align_motion: bool = False,
) -> None:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    detector = build_detector(ARUCO_DICT)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    frame_idx = 0

    if align_motion:
        # Pass 1: detect all markers so we can estimate per-ID mounting offsets
        detections_by_frame: list[list[tuple[int, float, float, float, float, np.ndarray]]] = []
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                corners, ids, _ = detector.detectMarkers(frame)
                frame_dets = []
                if ids is not None:
                    for i, marker_id in enumerate(ids.flatten()):
                        marker_id = int(marker_id)
                        if allowed_ids is not None and marker_id not in allowed_ids:
                            continue
                        cx, cy, theta_rad, theta_deg = compute_pose_2d(corners[i][0])
                        frame_dets.append((marker_id, cx, cy, theta_rad, theta_deg, corners[i]))
                detections_by_frame.append(frame_dets)
                frame_idx += 1
        finally:
            cap.release()

        offsets = estimate_motion_offsets(detections_by_frame)

        # Apply offsets and write CSV
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "time_s", "id", "x", "y", "theta_rad", "theta_deg"])
            for f_idx, frame_dets in enumerate(detections_by_frame):
                time_s = f_idx / fps if fps > 0 else 0.0
                for j, (marker_id, cx, cy, theta_rad, _, corner) in enumerate(frame_dets):
                    adj_rad = wrap_rad(theta_rad + offsets.get(marker_id, 0.0))
                    adj_deg = float(np.degrees(adj_rad))
                    frame_dets[j] = (marker_id, cx, cy, adj_rad, adj_deg, corner)
                    writer.writerow([
                        f_idx,
                        f"{time_s:.6f}",
                        marker_id,
                        f"{cx:.3f}",
                        f"{cy:.3f}",
                        f"{adj_rad:.6f}",
                        f"{adj_deg:.3f}",
                    ])
                    rows_written += 1

        # Pass 2: render aligned overlays if preview or saving video
        if show_preview or save_video is not None:
            cap = cv2.VideoCapture(str(video_path))
            video_writer = None
            if save_video is not None:
                save_video.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = fps if fps > 0 else 30.0
                video_writer = cv2.VideoWriter(str(save_video), fourcc, out_fps, (width, height))
                if not video_writer.isOpened():
                    cap.release()
                    raise RuntimeError(f"Could not open output video writer: {save_video}")
            try:
                for frame_dets in detections_by_frame:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_dets:
                        poses = [(m, cx, cy, tr, td) for m, cx, cy, tr, td, _ in frame_dets]
                        kept_corners = [c for _, _, _, _, _, c in frame_dets]
                        kept_ids = np.array([[m] for m, _, _, _, _, _ in frame_dets], dtype=np.int32)
                        draw_overlay(frame, kept_corners, kept_ids, poses)
                    if video_writer is not None:
                        video_writer.write(frame)
                    if show_preview:
                        cv2.imshow("Bristle Bot Tracking", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            print("Stopped early by user.")
                            break
            finally:
                cap.release()
                if video_writer is not None:
                    video_writer.release()
                if show_preview:
                    cv2.destroyAllWindows()

        summary = (
            f"Processed {frame_idx}/{total_frames} frames "
            f"({rows_written} motion-aligned detections saved to {output_csv}"
        )
        if save_video is not None:
            summary += f", annotated video saved to {save_video}"
        print(summary + ").")
        return

    video_writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_fps = fps if fps > 0 else 30.0
        video_writer = cv2.VideoWriter(str(save_video), fourcc, out_fps, (width, height))
        if not video_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open output video writer: {save_video}")

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "time_s", "id", "x", "y", "theta_rad", "theta_deg"])

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                time_s = frame_idx / fps if fps > 0 else 0.0
                corners, ids, _ = detector.detectMarkers(frame)
                poses = []
                kept_corners = []
                kept_ids = []

                if ids is not None:
                    for i, marker_id in enumerate(ids.flatten()):
                        marker_id = int(marker_id)
                        if allowed_ids is not None and marker_id not in allowed_ids:
                            continue
                        cx, cy, theta_rad, theta_deg = compute_pose_2d(corners[i][0])
                        writer.writerow([
                            frame_idx,
                            f"{time_s:.6f}",
                            marker_id,
                            f"{cx:.3f}",
                            f"{cy:.3f}",
                            f"{theta_rad:.6f}",
                            f"{theta_deg:.3f}",
                        ])
                        rows_written += 1
                        poses.append((marker_id, cx, cy, theta_rad, theta_deg))
                        kept_corners.append(corners[i])
                        kept_ids.append([marker_id])

                if (show_preview or video_writer is not None) and poses:
                    draw_overlay(
                        frame,
                        kept_corners,
                        np.array(kept_ids, dtype=np.int32),
                        poses,
                    )

                if video_writer is not None:
                    video_writer.write(frame)

                if show_preview:
                    cv2.imshow("Bristle Bot Tracking", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Stopped early by user.")
                        break

                frame_idx += 1
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if show_preview:
            cv2.destroyAllWindows()

    summary = (
        f"Processed {frame_idx}/{total_frames} frames "
        f"({rows_written} detections saved to {output_csv}"
    )
    if save_video is not None:
        summary += f", annotated video saved to {save_video}"
    print(summary + ").")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track ArUco marker (x, y) coordinates and orientation in a video."
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=str(VIDEO_PATH) if VIDEO_PATH is not None else None,
        help="Path to the input video file (e.g. 'video tracking/videos/my-run.mp4').",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(OUTPUT_CSV) if OUTPUT_CSV is not None else None,
        help="Optional output CSV path (default: data/<video_name>_tracking.csv).",
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        default=ALLOWED_IDS,
        help="Optional allowlist of marker IDs to keep (e.g. --ids 0 1 6).",
    )
    parser.add_argument(
        "--save-video",
        default=None,
        help="Optional path for the annotated video (default: annotated/<video_name>_annotated.mp4).",
    )
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="Skip saving the annotated output video.",
    )
    parser.add_argument(
        "--align-motion",
        action="store_true",
        default=ALIGN_MOTION,
        help="Shift each bot's tag angle by its constant offset so arrows point along travel direction (default: enabled).",
    )
    parser.add_argument(
        "--no-align-motion",
        action="store_true",
        help="Keep raw ArUco tag angles without motion alignment.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable the live OpenCV preview window.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.video is None:
        raise SystemExit("Error: please provide a video path (or set VIDEO_PATH at the top of video_tracking.py).")

    video_path = Path(args.video)
    stem = video_path.stem

    output_csv = Path(args.output) if args.output is not None else DATA_DIR / f"{stem}_tracking.csv"

    if args.no_save_video or (not SAVE_VIDEO and args.save_video is None):
        save_video_path = None
    elif args.save_video is not None:
        save_video_path = Path(args.save_video)
    else:
        save_video_path = ANNOTATED_DIR / f"{stem}_annotated.mp4"

    allowed = set(args.ids) if args.ids is not None else None
    track_video(
        video_path=video_path,
        output_csv=output_csv,
        show_preview=SHOW_PREVIEW and not args.no_preview,
        allowed_ids=allowed,
        save_video=save_video_path,
        align_motion=args.align_motion and not args.no_align_motion,
    )
