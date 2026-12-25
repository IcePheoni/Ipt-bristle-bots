import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Distinct BGR colors for up to several bots
COLORS_BGR = [
    (214, 119, 31),   # blue-ish
    (14, 127, 255),   # orange
    (44, 160, 44),    # green
    (40, 39, 214),    # red
    (189, 103, 148),  # purple
    (75, 86, 140),    # brown
    (194, 119, 227),  # pink
    (127, 127, 127),  # gray
]


def wrap_rad(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def estimate_motion_offset(track: dict[str, np.ndarray], step: int = 5, min_dist_px: float = 5.0) -> tuple[float, float, int]:
    """Return (offset_rad, consistency_R, num_samples) to align tag angle with motion direction."""
    x = track["x"]
    y = track["y"]
    theta = track["theta_rad"]
    if len(x) <= step:
        return 0.0, 0.0, 0

    dx = x[step:] - x[:-step]
    dy = y[step:] - y[:-step]
    dist = np.hypot(dx, dy)
    mask = dist > min_dist_px
    if mask.sum() == 0:
        return 0.0, 0.0, 0

    vel_ang = np.arctan2(dy[mask], dx[mask])
    diff = vel_ang - theta[:-step][mask]
    c = float(np.mean(np.cos(diff)))
    s = float(np.mean(np.sin(diff)))
    return float(np.arctan2(s, c)), float(np.hypot(c, s)), int(mask.sum())


def align_tracks_to_motion(tracks: dict[int, dict[str, np.ndarray]]) -> None:
    for marker_id, t in tracks.items():
        offset_rad, r_val, n_samples = estimate_motion_offset(t)
        t["theta_rad"] = wrap_rad(t["theta_rad"] + offset_rad)
        t["theta_deg"] = np.degrees(t["theta_rad"])
        print(
            f"ID {marker_id}: aligned by {np.degrees(offset_rad):+.1f} deg "
            f"(R={r_val:.3f}, n={n_samples} moving samples)"
        )


def load_tracks(csv_path: Path, allowed_ids: set[int] | None = None) -> dict[int, dict[str, np.ndarray]]:
    raw = defaultdict(lambda: {"time_s": [], "x": [], "y": [], "theta_rad": [], "theta_deg": []})
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            marker_id = int(row["id"])
            if allowed_ids is not None and marker_id not in allowed_ids:
                continue
            raw[marker_id]["time_s"].append(float(row["time_s"]))
            raw[marker_id]["x"].append(float(row["x"]))
            raw[marker_id]["y"].append(float(row["y"]))
            raw[marker_id]["theta_rad"].append(float(row["theta_rad"]))
            raw[marker_id]["theta_deg"].append(float(row["theta_deg"]))

    tracks = {}
    for marker_id in sorted(raw.keys()):
        d = raw[marker_id]
        order = np.argsort(d["time_s"])
        tracks[marker_id] = {k: np.asarray(v, dtype=np.float64)[order] for k, v in d.items()}
    return tracks


def render_plot(
    tracks: dict[int, dict[str, np.ndarray]],
    output_path: Path,
    title: str,
    color_map: dict[int, tuple[int, int, int]] | None = None,
    xy_bounds: tuple[float, float, float, float] | None = None,
    t_bounds: tuple[float, float] | None = None,
) -> None:
    if not tracks:
        raise ValueError("No tracking data found to plot.")

    if color_map is None:
        color_map = {mid: COLORS_BGR[i % len(COLORS_BGR)] for i, mid in enumerate(tracks)}

    W, H = 1800, 900
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    # Title
    cv2.putText(canvas, title, (50, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2, cv2.LINE_AA)

    # Legend at top right
    lx = W - 60 - len(tracks) * 140
    for idx, marker_id in enumerate(tracks):
        color = color_map[marker_id]
        px = lx + idx * 140
        cv2.line(canvas, (px, 38), (px + 28, 38), color, 3, cv2.LINE_AA)
        cv2.putText(canvas, f"ID {marker_id}", (px + 36, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)

    # -------- Left Panel: 2D Trajectory + Orientation Arrows --------
    p1_x0, p1_y0, p1_x1, p1_y1 = 90, 100, 860, 810
    if xy_bounds is None:
        all_x = np.concatenate([t["x"] for t in tracks.values()])
        all_y = np.concatenate([t["y"] for t in tracks.values()])
        xmin, xmax = float(all_x.min()), float(all_x.max())
        ymin, ymax = float(all_y.min()), float(all_y.max())
    else:
        xmin, xmax, ymin, ymax = xy_bounds

    # Equal aspect ratio with padding
    span = max(xmax - xmin, ymax - ymin, 1.0) * 1.12
    xmid = 0.5 * (xmin + xmax)
    ymid = 0.5 * (ymin + ymax)
    vmin_x, vmax_x = xmid - 0.5 * span, xmid + 0.5 * span
    vmin_y, vmax_y = ymid - 0.5 * span, ymid + 0.5 * span

    def map_traj(x, y):
        u = int(round(p1_x0 + (x - vmin_x) / (vmax_x - vmin_x) * (p1_x1 - p1_x0)))
        v = int(round(p1_y0 + (y - vmin_y) / (vmax_y - vmin_y) * (p1_y1 - p1_y0)))  # image y down
        return u, v

    cv2.putText(canvas, "2D Trajectories & Sampled Orientations (px)", (p1_x0, p1_y0 - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)

    # Grid and ticks
    for frac in np.linspace(0.0, 1.0, 6):
        gx = int(round(p1_x0 + frac * (p1_x1 - p1_x0)))
        gy = int(round(p1_y0 + frac * (p1_y1 - p1_y0)))
        cv2.line(canvas, (gx, p1_y0), (gx, p1_y1), (235, 235, 235), 1)
        cv2.line(canvas, (p1_x0, gy), (p1_x1, gy), (235, 235, 235), 1)
        tx = vmin_x + frac * (vmax_x - vmin_x)
        ty = vmin_y + frac * (vmax_y - vmin_y)
        cv2.putText(canvas, f"{tx:.0f}", (gx - 18, p1_y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{ty:.0f}", (p1_x0 - 52, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (p1_x0, p1_y0), (p1_x1, p1_y1), (120, 120, 120), 1)
    cv2.putText(canvas, "x (px)", ((p1_x0 + p1_x1) // 2 - 22, p1_y1 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "y (px, down)", (p1_x0 - 70, p1_y1 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1, cv2.LINE_AA)

    # Plot each trajectory + sampled orientation arrows
    for marker_id, t in tracks.items():
        color = color_map[marker_id]
        pts = np.array([map_traj(x, y) for x, y in zip(t["x"], t["y"])], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

        # Sample ~22 orientation arrows along each trajectory
        step = max(1, len(t["x"]) // 22)
        arrow_px = 20
        for k in range(0, len(t["x"]), step):
            u, v = pts[k]
            ang = t["theta_rad"][k]
            tip = (int(round(u + arrow_px * np.cos(ang))), int(round(v + arrow_px * np.sin(ang))))
            cv2.arrowedLine(canvas, (u, v), tip, color, 1, cv2.LINE_AA, tipLength=0.35)

        # Start marker (filled circle) and end marker (hollow square)
        cv2.circle(canvas, tuple(pts[0]), 7, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pts[0]), 7, (255, 255, 255), 1, cv2.LINE_AA)
        ex, ey = pts[-1]
        cv2.rectangle(canvas, (ex - 6, ey - 6), (ex + 6, ey + 6), (0, 0, 0), 2)

    cv2.putText(canvas, "Circle = start   Square = end", (p1_x0, p1_y1 + 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1, cv2.LINE_AA)

    # -------- Right Panel: Orientation vs Time --------
    p2_x0, p2_y0, p2_x1, p2_y1 = 960, 100, 1740, 810
    if t_bounds is None:
        all_t = np.concatenate([t["time_s"] for t in tracks.values()])
        tmin, tmax = float(all_t.min()), float(all_t.max())
    else:
        tmin, tmax = t_bounds
    if tmax <= tmin:
        tmax = tmin + 1.0

    def map_ang(ts, deg):
        u = int(round(p2_x0 + (ts - tmin) / (tmax - tmin) * (p2_x1 - p2_x0)))
        v = int(round(p2_y1 - (deg - (-180.0)) / 360.0 * (p2_y1 - p2_y0)))
        return u, v

    cv2.putText(canvas, "Orientation vs Time (deg, wrapped -180 to 180)", (p2_x0, p2_y0 - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)

    for deg in (-180, -120, -60, 0, 60, 120, 180):
        _, gy = map_ang(tmin, deg)
        cv2.line(canvas, (p2_x0, gy), (p2_x1, gy), (235, 235, 235) if deg != 0 else (200, 200, 200), 1)
        cv2.putText(canvas, f"{deg}", (p2_x0 - 48, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

    for frac in np.linspace(0.0, 1.0, 7):
        ts = tmin + frac * (tmax - tmin)
        gx, _ = map_ang(ts, 0)
        cv2.line(canvas, (gx, p2_y0), (gx, p2_y1), (235, 235, 235), 1)
        cv2.putText(canvas, f"{ts:.0f}", (gx - 12, p2_y1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (p2_x0, p2_y0), (p2_x1, p2_y1), (120, 120, 120), 1)
    cv2.putText(canvas, "time (s)", ((p2_x0 + p2_x1) // 2 - 28, p2_y1 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)

    # Draw orientation points (using small segments that break on wrap jumps > 180 deg)
    for marker_id, t in tracks.items():
        color = color_map[marker_id]
        ts_arr = t["time_s"]
        deg_arr = t["theta_deg"]
        seg = [map_ang(ts_arr[0], deg_arr[0])]
        for k in range(1, len(ts_arr)):
            if abs(deg_arr[k] - deg_arr[k - 1]) > 180.0:
                if len(seg) >= 2:
                    cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
                seg = []
            seg.append(map_ang(ts_arr[k], deg_arr[k]))
        if len(seg) >= 2:
            cv2.polylines(canvas, [np.array(seg, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    print(f"Saved plot: {output_path}")


PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot 2D trajectories and orientations from tracking CSV.")
    parser.add_argument("csv", help="Path to the tracking CSV file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Optional output folder (default: plots/<video_name>/).",
    )
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="Optional ID allowlist.")
    parser.add_argument(
        "--align-motion",
        action="store_true",
        help="Shift each bot's tag angle by its constant mounting offset to match its travel direction.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_path = Path(args.csv)
    run_name = csv_path.stem.removesuffix("_tracking")
    out_dir = Path(args.output_dir) if args.output_dir else PLOTS_DIR / run_name
    allowed = set(args.ids) if args.ids is not None else None
    tracks = load_tracks(csv_path, allowed_ids=allowed)
    if not tracks:
        raise SystemExit("Error: no tracking data found to plot.")

    suffix = ""
    if args.align_motion:
        align_tracks_to_motion(tracks)
        suffix = " (motion-aligned)"

    # Shared colors and axis bounds so individual plots match the combined plot
    color_map = {mid: COLORS_BGR[i % len(COLORS_BGR)] for i, mid in enumerate(tracks)}
    all_x = np.concatenate([t["x"] for t in tracks.values()])
    all_y = np.concatenate([t["y"] for t in tracks.values()])
    all_t = np.concatenate([t["time_s"] for t in tracks.values()])
    xy_bounds = (float(all_x.min()), float(all_x.max()), float(all_y.min()), float(all_y.max()))
    t_bounds = (float(all_t.min()), float(all_t.max()))

    # 1. Combined plot with all bots together
    render_plot(
        tracks,
        out_dir / f"{run_name}_all_bots.png",
        title=f"{run_name} - All Bots{suffix}",
        color_map=color_map,
        xy_bounds=xy_bounds,
        t_bounds=t_bounds,
    )

    # 2. Separate plot for each bot individually
    for marker_id, track in tracks.items():
        render_plot(
            {marker_id: track},
            out_dir / f"{run_name}_bot_{marker_id}.png",
            title=f"{run_name} - Bot ID {marker_id}{suffix}",
            color_map=color_map,
            xy_bounds=xy_bounds,
            t_bounds=t_bounds,
        )
