#!/usr/bin/env python3
"""
F1TENTH Centerline Trajectory Generator
========================================
Takes centerline.csv, downsamples to remove pixel noise, fits cubic splines
for smooth geometry, then computes heading, curvature, velocity, acceleration.

The path stays on the centerline — only the curvature estimation is improved.

Output format matches traj_race_cl.csv:
    s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2

Usage:
    python3 main_centerline.py
"""

import numpy as np
from scipy.interpolate import CubicSpline
import os

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  PATHS                                                                    ║
# ╚════════════════════════════════════════════════════════════════════════════╝

CENTERLINE_PATH = "outputs/icra/centerline.csv"
OUTPUT_PATH     = "outputs/traj_cent.csv"

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  VEHICLE PARAMETERS (F1TENTH)                                             ║
# ╚════════════════════════════════════════════════════════════════════════════╝

MU            = 0.8      # tire-road friction coefficient
G             = 9.81     # gravity (m/s^2)
V_MAX         = 8.5      # top speed (m/s)
V_MIN         = 1.0      # minimum speed (m/s)
SAFETY_FACTOR = 0.9      # use 90% of theoretical cornering limit

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║  SPLINE SETTINGS                                                          ║
# ╚════════════════════════════════════════════════════════════════════════════╝

DOWNSAMPLE_DIST = 1.0    # keep one point per ~1.0 m before spline fitting
STEPSIZE        = 0.2    # output interpolation step size in meters


# ══════════════════════════════════════════════════════════════════════════════

def downsample_by_distance(x, y, min_dist):
    """
    Keep points that are at least min_dist apart along the path.
    This removes pixel-level noise while preserving the track shape.
    """
    keep = [0]
    cumulative = 0.0
    for i in range(1, len(x)):
        d = np.sqrt((x[i] - x[keep[-1]])**2 + (y[i] - y[keep[-1]])**2)
        cumulative += np.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)
        if d >= min_dist:
            keep.append(i)
            cumulative = 0.0
    return np.array(keep)


def main():
    module = os.path.dirname(os.path.abspath(__file__))
    infile  = os.path.join(module, CENTERLINE_PATH)
    outfile = os.path.join(module, OUTPUT_PATH)

    # ── Load centerline ──────────────────────────────────────────────────
    raw = np.genfromtxt(infile, delimiter=',', skip_header=1)
    x_raw = raw[:, 0]
    y_raw = raw[:, 1]
    n_raw = len(x_raw)
    print(f"[+] Loaded {n_raw} raw centerline points")

    # ── Downsample to remove noise ───────────────────────────────────────
    keep_idx = downsample_by_distance(x_raw, y_raw, DOWNSAMPLE_DIST)
    x_ds = x_raw[keep_idx]
    y_ds = y_raw[keep_idx]
    print(f"[+] Downsampled: {n_raw} → {len(x_ds)} points (≈{DOWNSAMPLE_DIST}m spacing)")

    # ── Close the loop ───────────────────────────────────────────────────
    x_cl = np.append(x_ds, x_ds[0])
    y_cl = np.append(y_ds, y_ds[0])

    # ── Arc length along downsampled points ──────────────────────────────
    dl_cl = np.sqrt(np.diff(x_cl)**2 + np.diff(y_cl)**2)
    s_cl  = np.concatenate([[0.0], np.cumsum(dl_cl)])
    total_len = s_cl[-1]
    print(f"[+] Track length: {total_len:.1f} m")

    # ── Fit periodic cubic splines ───────────────────────────────────────
    print("[+] Fitting cubic splines...")
    cs_x = CubicSpline(s_cl, x_cl, bc_type='periodic')
    cs_y = CubicSpline(s_cl, y_cl, bc_type='periodic')

    # ── Evaluate at uniform step size ────────────────────────────────────
    num_pts = int(np.floor(total_len / STEPSIZE))
    s = np.linspace(0, total_len, num_pts, endpoint=False)

    x  = cs_x(s)
    y  = cs_y(s)
    dx = cs_x(s, 1)      # first derivative
    dy = cs_y(s, 1)
    ddx = cs_x(s, 2)     # second derivative
    ddy = cs_y(s, 2)

    n = len(s)
    print(f"[+] Interpolated to {n} output points (step = {STEPSIZE} m)")

    # ── Heading ──────────────────────────────────────────────────────────
    psi = np.arctan2(dy, dx)

    # ── Curvature (analytical) ───────────────────────────────────────────
    denom = (dx**2 + dy**2)**1.5
    denom[denom < 1e-10] = 1e-10
    kappa = (dx * ddy - dy * ddx) / denom

    print(f"[+] Max |κ| = {np.max(np.abs(kappa)):.4f} 1/m")

    # ── Segment lengths ──────────────────────────────────────────────────
    dl = np.sqrt(np.diff(np.append(x, x[0]))**2 +
                 np.diff(np.append(y, y[0]))**2)

    # ── Velocity profile ─────────────────────────────────────────────────
    ak = np.abs(kappa).copy()
    ak[ak < 1e-6] = 1e-6
    v = np.clip(np.sqrt(SAFETY_FACTOR * MU * G / ak), V_MIN, V_MAX)

    a_lim = MU * G
    # Forward pass (acceleration limited) — twice for wraparound
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            v_next = np.sqrt(max(v[i]**2 + 2 * a_lim * dl[i], V_MIN**2))
            if v_next < v[j]:
                v[j] = v_next

    # Backward pass (braking limited) — twice for wraparound
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            j = (i - 1) % n
            v_prev = np.sqrt(max(v[i]**2 + 2 * a_lim * dl[j], V_MIN**2))
            if v_prev < v[j]:
                v[j] = v_prev

    # ── Acceleration ─────────────────────────────────────────────────────
    ax = np.zeros(n)
    for i in range(n):
        if dl[i] > 1e-6:
            ax[i] = (v[(i+1) % n]**2 - v[i]**2) / (2 * dl[i])

    # ── Lap time ─────────────────────────────────────────────────────────
    lap = sum(dl[i] / max(0.5*(v[i]+v[(i+1)%n]), 0.01) for i in range(n))

    # ── Close trajectory ─────────────────────────────────────────────────
    traj = np.column_stack((s, x, y, psi, kappa, v, ax))
    traj_cl = np.vstack((traj, traj[0]))
    traj_cl[-1, 0] = total_len

    # ── Stats ────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  Track Length : {total_len:.1f} m")
    print(f"  Points       : {len(traj_cl)}")
    print(f"  Speed        : {v.min():.2f} – {v.max():.2f} m/s  (avg {v.mean():.2f})")
    print(f"  Max |κ|      : {np.max(np.abs(kappa)):.4f} 1/m")
    print(f"  Max |ax|     : {np.max(np.abs(ax)):.2f} m/s²")
    print(f"  Lap Time     : {lap:.2f} s")
    print(f"{'='*55}")

    # ── Save ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    with open(outfile, 'w') as f:
        f.write("# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2\n")
        np.savetxt(f, traj_cl, fmt='%.7f', delimiter=';')

    print(f"\n[+] Saved to {outfile}")


if __name__ == '__main__':
    main()
