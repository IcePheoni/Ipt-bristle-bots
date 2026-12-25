import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Distinct BGR colors matching plot_trajectories.py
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

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def load_tracks_with_metrics(
    csv_path: Path,
    allowed_ids: set[int] | None = None,
    smooth_win: int = 9,
) -> dict[int, dict[str, np.ndarray | float]]:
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

    tracks: dict[int, dict[str, np.ndarray | float]] = {}
    kernel = np.ones(smooth_win, dtype=np.float64) / smooth_win

    for marker_id in sorted(raw.keys()):
        d = raw[marker_id]
        order = np.argsort(d["time_s"])
        t = np.asarray(d["time_s"], dtype=np.float64)[order]
        x = np.asarray(d["x"], dtype=np.float64)[order]
        y = np.asarray(d["y"], dtype=np.float64)[order]
        theta_rad = np.asarray(d["theta_rad"], dtype=np.float64)[order]
        theta_deg = np.asarray(d["theta_deg"], dtype=np.float64)[order]

        if len(t) >= 2:
            dt = np.diff(t)
            dt_safe = np.where(dt > 1e-6, dt, np.nan)
            step_dist = np.hypot(np.diff(x), np.diff(y))
            inst_speed = np.nan_to_num(step_dist / dt_safe, nan=0.0, posinf=0.0, neginf=0.0)
            speed = np.concatenate(([inst_speed[0]], inst_speed))

            theta_unwrapped = np.unwrap(theta_rad)
            inst_omega = np.nan_to_num(np.degrees(np.diff(theta_unwrapped) / dt_safe), nan=0.0, posinf=0.0, neginf=0.0)
            omega_deg_s = np.concatenate(([inst_omega[0]], inst_omega))

            cum_dist = np.concatenate(([0.0], np.cumsum(step_dist)))
        else:
            speed = np.zeros_like(t)
            omega_deg_s = np.zeros_like(t)
            cum_dist = np.zeros_like(t)

        # Light boxcar smoothing for clean live readouts
        if len(t) >= smooth_win:
            speed_s = np.convolve(speed, kernel, mode="same")
            omega_s = np.convolve(omega_deg_s, kernel, mode="same")
        else:
            speed_s = speed
            omega_s = omega_deg_s

        tracks[marker_id] = {
            "time_s": t,
            "x": x,
            "y": y,
            "theta_rad": theta_rad,
            "theta_deg": theta_deg,
            "speed_px_s": speed_s,
            "omega_deg_s": omega_s,
            "cum_dist_px": cum_dist,
            "mean_speed": float(np.mean(speed)),
            "mean_omega": float(np.mean(omega_deg_s)),
            "std_omega": float(np.std(omega_s)),
            "total_dist": float(cum_dist[-1]),
        }
    return tracks


def render_animation(
    tracks: dict[int, dict[str, np.ndarray | float]],
    output_path: Path,
    title: str,
    color_map: dict[int, tuple[int, int, int]],
    xy_bounds: tuple[float, float, float, float],
    t_bounds: tuple[float, float],
    speedup: float = 6.0,
    out_fps: float = 30.0,
) -> None:
    if not tracks:
        return

    n_bots = len(tracks)
    W = 1600
    H = 790 + max(3, n_bots) * 28 + 22
    base = np.full((H, W, 3), 255, dtype=np.uint8)

    # Header
    cv2.putText(base, title, (44, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(
        base,
        f"{speedup:g}x speed",
        (44, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (110, 110, 110),
        1,
        cv2.LINE_AA,
    )

    # Legend top-right
    lx = W - 50 - len(tracks) * 130
    for idx, marker_id in enumerate(tracks):
        color = color_map[marker_id]
        px = lx + idx * 130
        cv2.line(base, (px, 36), (px + 24, 36), color, 3, cv2.LINE_AA)
        cv2.putText(base, f"ID {marker_id}", (px + 32, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)

    # Panel bounds
    p1_x0, p1_y0, p1_x1, p1_y1 = 80, 110, 740, 740
    p2_x0, p2_y0, p2_x1, p2_y1 = 835, 110, 1555, 740

    xmin, xmax, ymin, ymax = xy_bounds
    span = max(xmax - xmin, ymax - ymin, 1.0) * 1.12
    xmid = 0.5 * (xmin + xmax)
    ymid = 0.5 * (ymin + ymax)
    vmin_x, vmax_x = xmid - 0.5 * span, xmid + 0.5 * span
    vmin_y, vmax_y = ymid - 0.5 * span, ymid + 0.5 * span

    def map_traj(x: float, y: float) -> tuple[int, int]:
        u = int(round(p1_x0 + (x - vmin_x) / (vmax_x - vmin_x) * (p1_x1 - p1_x0)))
        v = int(round(p1_y0 + (y - vmin_y) / (vmax_y - vmin_y) * (p1_y1 - p1_y0)))
        return u, v

    tmin, tmax = t_bounds
    if tmax <= tmin:
        tmax = tmin + 1.0

    def map_ang(ts: float, deg: float) -> tuple[int, int]:
        u = int(round(p2_x0 + (ts - tmin) / (tmax - tmin) * (p2_x1 - p2_x0)))
        v = int(round(p2_y1 - (deg - (-180.0)) / 360.0 * (p2_y1 - p2_y0)))
        return u, v

    # Static panel titles, grids, ticks
    cv2.putText(base, "2D Trajectory & Live Heading (px)", (p1_x0, p1_y0 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
    for frac in np.linspace(0.0, 1.0, 6):
        gx = int(round(p1_x0 + frac * (p1_x1 - p1_x0)))
        gy = int(round(p1_y0 + frac * (p1_y1 - p1_y0)))
        cv2.line(base, (gx, p1_y0), (gx, p1_y1), (236, 236, 236), 1)
        cv2.line(base, (p1_x0, gy), (p1_x1, gy), (236, 236, 236), 1)
        tx = vmin_x + frac * (vmax_x - vmin_x)
        ty = vmin_y + frac * (vmax_y - vmin_y)
        cv2.putText(base, f"{tx:.0f}", (gx - 16, p1_y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.putText(base, f"{ty:.0f}", (p1_x0 - 44, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.rectangle(base, (p1_x0, p1_y0), (p1_x1, p1_y1), (120, 120, 120), 1)

    cv2.putText(base, "Orientation vs Time (deg, wrapped -180 to 180)", (p2_x0, p2_y0 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
    for deg in (-180, -120, -60, 0, 60, 120, 180):
        _, gy = map_ang(tmin, deg)
        cv2.line(base, (p2_x0, gy), (p2_x1, gy), (236, 236, 236) if deg != 0 else (200, 200, 200), 1)
        cv2.putText(base, f"{deg}", (p2_x0 - 42, gy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1, cv2.LINE_AA)
    for frac in np.linspace(0.0, 1.0, 7):
        ts = tmin + frac * (tmax - tmin)
        gx, _ = map_ang(ts, 0)
        cv2.line(base, (gx, p2_y0), (gx, p2_y1), (236, 236, 236), 1)
        cv2.putText(base, f"{ts:.0f}s", (gx - 12, p2_y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.rectangle(base, (p2_x0, p2_y0), (p2_x1, p2_y1), (120, 120, 120), 1)

    # Bottom metrics strip header
    cv2.line(base, (44, 776), (W - 44, 776), (220, 220, 220), 1)

    # Precompute pixel coords for fast rendering
    precomp = {}
    for marker_id, tr in tracks.items():
        t_arr = tr["time_s"]
        x_arr = tr["x"]
        y_arr = tr["y"]
        th_rad = tr["theta_rad"]
        th_deg = tr["theta_deg"]
        traj_pts = np.array([map_traj(x, y) for x, y in zip(x_arr, y_arr)], dtype=np.int32)
        ang_pts = np.array([map_ang(ts, dg) for ts, dg in zip(t_arr, th_deg)], dtype=np.int32)
        precomp[marker_id] = (t_arr, traj_pts, ang_pts, th_rad, th_deg)

    # Timeline for animation
    duration_real = tmax - tmin
    duration_vid = max(duration_real / speedup, 1.0)
    n_vid_frames = int(round(duration_vid * out_fps)) + 1
    sim_times = np.linspace(tmin, tmax, n_vid_frames)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (W, H),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {output_path}")

    try:
        for sim_t in sim_times:
            frame = base.copy()

            # Elapsed time indicator top-right under legend
            cv2.putText(
                frame,
                f"t = {sim_t:5.1f} s / {tmax:.1f} s",
                (W - 235, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (60, 60, 60),
                1,
                cv2.LINE_AA,
            )

            # Vertical time cursor on right plot
            cx_time, _ = map_ang(sim_t, 0.0)
            cv2.line(frame, (cx_time, p2_y0), (cx_time, p2_y1), (210, 210, 210), 1)

            row_y = 804
            for idx, marker_id in enumerate(tracks):
                color = color_map[marker_id]
                tr = tracks[marker_id]
                t_arr, traj_pts, ang_pts, th_rad, th_deg = precomp[marker_id]

                k = int(np.searchsorted(t_arr, sim_t, side="right")) - 1
                if k < 0:
                    continue

                # 1. Trajectory trail up to k
                if k >= 1:
                    cv2.polylines(frame, [traj_pts[: k + 1]], False, color, 2, cv2.LINE_AA)

                # Start dot
                cv2.circle(frame, tuple(traj_pts[0]), 5, color, -1, cv2.LINE_AA)

                # Current bot position + heading arrow
                cur_u, cur_v = int(traj_pts[k][0]), int(traj_pts[k][1])
                ang = float(th_rad[k])
                arrow_len = 28
                tip = (int(round(cur_u + arrow_len * np.cos(ang))), int(round(cur_v + arrow_len * np.sin(ang))))
                cv2.circle(frame, (cur_u, cur_v), 9, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (cur_u, cur_v), 9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.arrowedLine(frame, (cur_u, cur_v), tip, (20, 20, 20), 2, cv2.LINE_AA, tipLength=0.35)

                # 2. Orientation vs Time curve up to k (break across wraps > 180 deg)
                if k >= 1:
                    seg = [tuple(ang_pts[0])]
                    for m in range(1, k + 1):
                        if abs(float(th_deg[m]) - float(th_deg[m - 1])) > 180.0:
                            if len(seg) >= 2:
                                cv2.polylines(frame, [np.array(seg, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
                            seg = []
                        seg.append(tuple(ang_pts[m]))
                    if len(seg) >= 2:
                        cv2.polylines(frame, [np.array(seg, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

                au, av = int(ang_pts[k][0]), int(ang_pts[k][1])
                cv2.circle(frame, (au, av), 6, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (au, av), 6, (255, 255, 255), 1, cv2.LINE_AA)

                # 3. Live + summary physics readout row
                v_live = float(tr["speed_px_s"][k])
                w_live = float(tr["omega_deg_s"][k])
                d_live = float(tr["cum_dist_px"][k])
                v_avg = float(tr["mean_speed"])
                w_avg = float(tr["mean_omega"])
                w_std = float(tr["std_omega"])

                y_line = row_y + idx * 28
                cv2.circle(frame, (54, y_line - 5), 6, color, -1, cv2.LINE_AA)
                metrics_txt = (
                    f"ID {marker_id}  |  "
                    f"speed: {v_live:5.1f} px/s (avg {v_avg:4.1f})  |  "
                    f"turn rate: {w_live:+6.1f} deg/s (avg {w_avg:+5.1f}, std {w_std:4.1f})  |  "
                    f"dist: {d_live:6.0f} px"
                )
                cv2.putText(
                    frame,
                    metrics_txt,
                    (70, y_line),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (35, 35, 35),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(frame)
    finally:
        writer.release()

    print(f"Saved animated plot: {output_path} ({n_vid_frames} frames, {duration_vid:.1f}s @ {out_fps:.0f} fps)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render sped-up animated trajectory & physics-metric videos from a tracking CSV."
    )
    parser.add_argument("csv", help="Path to the tracking CSV file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Optional output folder (default: plots/<video_name>/).")
    parser.add_argument("--speed", type=float, default=6.0, help="Playback speedup factor (default: 6.0x).")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS (default: 30).")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="Optional ID allowlist.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_path = Path(args.csv)
    run_name = csv_path.stem.removesuffix("_tracking")
    out_dir = Path(args.output_dir) if args.output_dir else PLOTS_DIR / run_name
    allowed = set(args.ids) if args.ids is not None else None

    tracks = load_tracks_with_metrics(csv_path, allowed_ids=allowed)
    if not tracks:
        raise SystemExit("Error: no tracking data found to animate.")

    color_map = {mid: COLORS_BGR[i % len(COLORS_BGR)] for i, mid in enumerate(tracks)}
    all_x = np.concatenate([t["x"] for t in tracks.values()])
    all_y = np.concatenate([t["y"] for t in tracks.values()])
    all_t = np.concatenate([t["time_s"] for t in tracks.values()])
    xy_bounds = (float(all_x.min()), float(all_x.max()), float(all_y.min()), float(all_y.max()))
    t_bounds = (float(all_t.min()), float(all_t.max()))

    # 1. Combined animation with all bots together
    render_animation(
        tracks,
        out_dir / f"{run_name}_all_bots_anim.mp4",
        title=f"{run_name} - All Bots",
        color_map=color_map,
        xy_bounds=xy_bounds,
        t_bounds=t_bounds,
        speedup=args.speed,
        out_fps=args.fps,
    )

    # 2. Separate animation per bot
    for marker_id, track in tracks.items():
        render_animation(
            {marker_id: track},
            out_dir / f"{run_name}_bot_{marker_id}_anim.mp4",
            title=f"{run_name} - Bot ID {marker_id}",
            color_map=color_map,
            xy_bounds=xy_bounds,
            t_bounds=t_bounds,
            speedup=args.speed,
            out_fps=args.fps,
        )
