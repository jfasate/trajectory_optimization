#!/usr/bin/env python3
"""
F1TENTH Raceline Visualization Dashboard
=========================================
Change the paths below, then run:
    python3 visualization_tool.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch


CENTERLINE_PATH = "outputs/icra/centerline.csv"
RACELINE_PATH   = "outputs/traj_cent.csv"       # Set to None if no raceline yet
SAVE_PATH       = None                           # Set to "dashboard.png" to save instead of showing

# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_centerline(filepath):
    """Load centerline CSV: #x_m, y_m, w_tr_right_m, w_tr_left_m"""
    data = np.genfromtxt(filepath, delimiter=',', skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    print(f"[+] Centerline loaded: {data.shape[0]} points from {filepath}")
    return {
        'x': data[:, 0],
        'y': data[:, 1],
        'w_right': data[:, 2] if data.shape[1] > 2 else np.zeros(len(data)),
        'w_left': data[:, 3] if data.shape[1] > 3 else np.zeros(len(data)),
    }


def load_raceline(filepath):
    """Load raceline CSV (semicolon-delimited): s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2"""
    data = np.genfromtxt(filepath, delimiter=';', comments='#')
    if data.ndim == 1:
        data = data.reshape(1, -1)
    print(f"[+] Raceline loaded: {data.shape[0]} points from {filepath}")
    return {
        's': data[:, 0],
        'x': data[:, 1],
        'y': data[:, 2],
        'psi': data[:, 3],
        'kappa': data[:, 4],
        'vx': data[:, 5],
        'ax': data[:, 6],
    }


# ──────────────────────────────────────────────────────────────────────────────
# GEOMETRY
# ──────────────────────────────────────────────────────────────────────────────

def compute_track_boundaries(centerline):
    """Compute left and right track boundaries from centerline + widths."""
    x, y = centerline['x'], centerline['y']
    w_right, w_left = centerline['w_right'], centerline['w_left']
    n = len(x)

    dx = np.zeros(n)
    dy = np.zeros(n)
    for i in range(n):
        dx[i] = x[(i + 1) % n] - x[(i - 1) % n]
        dy[i] = y[(i + 1) % n] - y[(i - 1) % n]

    mag = np.sqrt(dx**2 + dy**2)
    mag[mag < 1e-10] = 1e-10
    dx /= mag
    dy /= mag

    nx, ny = -dy, dx

    return (
        (x + nx * w_left, y + ny * w_left),
        (x - nx * w_right, y - ny * w_right),
    )


def print_stats(raceline):
    """Print raceline statistics."""
    if raceline is None:
        return
    vx = raceline['vx']
    s = raceline['s']
    kappa = raceline['kappa']
    track_len = s[-1]
    avg_speed = np.mean(vx)
    est_lap = track_len / avg_speed if avg_speed > 0 else 0

    print("\n" + "=" * 55)
    print("  F1TENTH RACELINE STATS")
    print("=" * 55)
    print(f"  Track Length   : {track_len:.1f} m")
    print(f"  Max Speed      : {np.max(vx):.2f} m/s")
    print(f"  Min Speed      : {np.min(vx):.2f} m/s")
    print(f"  Avg Speed      : {avg_speed:.2f} m/s")
    print(f"  Max |κ|        : {np.max(np.abs(kappa)):.4f} 1/m")
    print(f"  Est. Lap Time  : {est_lap:.2f} s")
    print(f"  Data Points    : {len(vx)}")
    print("=" * 55 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# THEME
# ──────────────────────────────────────────────────────────────────────────────

BG        = '#0a0e17'
PANEL     = '#0f1420'
GRID      = '#1a2035'
TEXT      = '#c0c8d8'
TEXT_DIM  = '#556677'
RED       = '#ff3366'
GREEN     = '#22c55e'
YELLOW    = '#f59e0b'
PURPLE    = '#a78bfa'
BLUE      = '#3b6fc0'
BOUND     = '#4a5680'
FILL      = '#141e30'
CARD_BG   = '#111827'
CARD_EDGE = '#1e293b'


# ──────────────────────────────────────────────────────────────────────────────
# STAT CARDS (drawn on figure, not on axes)
# ──────────────────────────────────────────────────────────────────────────────

def draw_stat_cards(fig, raceline):
    """Draw stat cards in the empty top-left area of the figure."""
    if raceline is None:
        return

    vx = raceline['vx']
    s = raceline['s']
    kappa = raceline['kappa']
    track_len = s[-1]
    avg_speed = np.mean(vx)
    est_lap = track_len / avg_speed if avg_speed > 0 else 0

    cards = [
        ("TRACK LENGTH",  f"{track_len:.1f}",            "m",   TEXT),
        ("MAX SPEED",     f"{np.max(vx):.2f}",           "m/s", GREEN),
        ("MIN SPEED",     f"{np.min(vx):.2f}",           "m/s", YELLOW),
        ("AVG SPEED",     f"{avg_speed:.2f}",             "m/s", TEXT),
        ("MAX |κ|",       f"{np.max(np.abs(kappa)):.4f}", "1/m", PURPLE),
        ("EST. LAP",      f"{est_lap:.2f}",               "s",   RED),
    ]

    # ── Card layout in figure coordinates ────────────────────────────────
    # The empty space is roughly: x from 0.06 to 0.42, y from 0.55 to 0.92
    # (below the title, left of where the track starts)
    x_start = 0.065
    y_start = 0.90
    card_w  = 0.115
    card_h  = 0.065
    gap_x   = 0.008
    gap_y   = 0.012
    cols    = 3

    for idx, (label, value, unit, color) in enumerate(cards):
        col = idx % cols
        row = idx // cols

        # Bottom-left corner of this card in figure coords
        cx = x_start + col * (card_w + gap_x)
        cy = y_start - row * (card_h + gap_y) - card_h

        # Create a tiny invisible axes for each card
        card_ax = fig.add_axes([cx, cy, card_w, card_h])
        card_ax.set_xlim(0, 1)
        card_ax.set_ylim(0, 1)
        card_ax.set_facecolor(CARD_BG)
        for spine in card_ax.spines.values():
            spine.set_color(CARD_EDGE)
            spine.set_linewidth(0.8)
        card_ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        # Rounded background
        bg = FancyBboxPatch((0.02, 0.05), 0.96, 0.90,
                            boxstyle="round,pad=0.03",
                            facecolor=CARD_BG, edgecolor=CARD_EDGE,
                            linewidth=0.8, transform=card_ax.transAxes, zorder=0)
        card_ax.add_patch(bg)

        # Label text (top)
        card_ax.text(0.08, 0.82, label, transform=card_ax.transAxes,
                     fontsize=6, fontweight='bold', color=TEXT_DIM,
                     fontfamily='monospace', va='top')

        # Value text (large, bottom)
        card_ax.text(0.08, 0.18, value, transform=card_ax.transAxes,
                     fontsize=16, fontweight='bold', color=color,
                     fontfamily='monospace', va='bottom')

        # Unit text (next to value)
        val_approx_width = len(value) * 0.085
        card_ax.text(0.08 + val_approx_width + 0.02, 0.22, unit,
                     transform=card_ax.transAxes,
                     fontsize=7, color=TEXT_DIM,
                     fontfamily='monospace', va='bottom')


# ──────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ──────────────────────────────────────────────────────────────────────────────

def plot_dashboard(centerline, raceline=None, save_path=None):
    has_raceline = raceline is not None

    # ── Figure layout ────────────────────────────────────────────────────
    if has_raceline:
        fig = plt.figure(figsize=(16, 12), facecolor=BG)
        gs = gridspec.GridSpec(3, 2, height_ratios=[3, 1.2, 1.2],
                               hspace=0.3, wspace=0.25,
                               left=0.06, right=0.96, top=0.93, bottom=0.05)
        ax_track = fig.add_subplot(gs[0, :])
        ax_speed = fig.add_subplot(gs[1, :])
        ax_kappa = fig.add_subplot(gs[2, 0])
        ax_accel = fig.add_subplot(gs[2, 1])
        all_axes = [ax_track, ax_speed, ax_kappa, ax_accel]
    else:
        fig = plt.figure(figsize=(14, 9), facecolor=BG)
        ax_track = fig.add_subplot(111)
        all_axes = [ax_track]

    for ax in all_axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(GRID)

    # ── Title ────────────────────────────────────────────────────────────
    fig.text(0.06, 0.97, 'F1', fontsize=20, fontweight='bold',
             color=RED, fontfamily='monospace', va='top')
    fig.text(0.09, 0.97, 'TENTH', fontsize=20, fontweight='bold',
             color=TEXT, fontfamily='monospace', va='top')
    fig.text(0.185, 0.97, 'Raceline Dashboard', fontsize=14,
             color=TEXT_DIM, fontfamily='monospace', va='top')

    # ── Track boundaries ─────────────────────────────────────────────────
    (lx, ly), (rx, ry) = compute_track_boundaries(centerline)

    poly_x = np.concatenate([lx, rx[::-1], [lx[0]]])
    poly_y = np.concatenate([ly, ry[::-1], [ly[0]]])
    ax_track.fill(poly_x, poly_y, color=FILL, alpha=0.7, zorder=1)

    ax_track.plot(np.append(lx, lx[0]), np.append(ly, ly[0]),
                  color=BOUND, linewidth=1.2, alpha=0.7, zorder=2)
    ax_track.plot(np.append(rx, rx[0]), np.append(ry, ry[0]),
                  color=BOUND, linewidth=1.2, alpha=0.7, zorder=2)

    cx, cy = centerline['x'], centerline['y']
    ax_track.plot(np.append(cx, cx[0]), np.append(cy, cy[0]),
                  color=BLUE, linewidth=1, linestyle='--', alpha=0.5, zorder=3)

    # ── Raceline ─────────────────────────────────────────────────────────
    if has_raceline:
        rx_r, ry_r = raceline['x'], raceline['y']
        vx = raceline['vx']
        s, kappa, ax_data = raceline['s'], raceline['kappa'], raceline['ax']

        points = np.array([rx_r, ry_r]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = plt.Normalize(vmin=vx.min(), vmax=vx.max())

        # Glow
        lc_glow = LineCollection(segments, cmap='plasma', norm=norm,
                                 linewidth=6, alpha=0.15, zorder=4)
        lc_glow.set_array(vx[:-1])
        ax_track.add_collection(lc_glow)

        # Main raceline
        lc = LineCollection(segments, cmap='plasma', norm=norm,
                            linewidth=2.5, zorder=5)
        lc.set_array(vx[:-1])
        ax_track.add_collection(lc)

        # Colorbar
        cbar = plt.colorbar(lc, ax=ax_track, fraction=0.02, pad=0.01, aspect=30)
        cbar.set_label('Speed (m/s)', color=TEXT, fontsize=10, fontfamily='monospace')
        cbar.ax.tick_params(colors=TEXT, labelsize=8)
        cbar.outline.set_edgecolor(GRID)

        # Start marker
        ax_track.plot(rx_r[0], ry_r[0], 'o', color=GREEN, markersize=10,
                      markeredgecolor='white', markeredgewidth=1.5, zorder=10)
        ax_track.annotate('START', (rx_r[0], ry_r[0]), textcoords='offset points',
                          xytext=(12, 8), color=GREEN, fontsize=10,
                          fontweight='bold', fontfamily='monospace', zorder=10)

        # ── Stat cards in the empty top-left of figure ───────────────────
        draw_stat_cards(fig, raceline)

        # ── Speed profile ────────────────────────────────────────────────
        sp = np.array([s, vx]).T.reshape(-1, 1, 2)
        sp_seg = np.concatenate([sp[:-1], sp[1:]], axis=1)
        sp_lc = LineCollection(sp_seg, cmap='plasma', norm=norm, linewidth=2, zorder=3)
        sp_lc.set_array(vx[:-1])
        ax_speed.add_collection(sp_lc)
        ax_speed.fill_between(s, vx, alpha=0.08, color=RED)
        ax_speed.set_xlim(s.min(), s.max())
        ax_speed.set_ylim(vx.min() * 0.9, vx.max() * 1.05)
        ax_speed.set_xlabel('Distance (m)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_speed.set_ylabel('Speed (m/s)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_speed.set_title('Speed Profile', color=TEXT, fontsize=11,
                           fontfamily='monospace', fontweight='bold', loc='left')
        ax_speed.grid(True, alpha=0.1, color='#ffffff')

        # ── Curvature ────────────────────────────────────────────────────
        abs_k = np.abs(kappa) * 1000
        ax_kappa.fill_between(s, abs_k, alpha=0.15, color=PURPLE)
        ax_kappa.plot(s, abs_k, color=PURPLE, linewidth=1.5, zorder=3)
        ax_kappa.set_xlim(s.min(), s.max())
        ax_kappa.set_xlabel('Distance (m)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_kappa.set_ylabel('|κ| (×10⁻³ 1/m)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_kappa.set_title('Curvature', color=TEXT, fontsize=11,
                           fontfamily='monospace', fontweight='bold', loc='left')
        ax_kappa.grid(True, alpha=0.1, color='#ffffff')

        # ── Acceleration ─────────────────────────────────────────────────
        ax_accel.fill_between(s, ax_data, where=ax_data >= 0, alpha=0.15, color=GREEN)
        ax_accel.fill_between(s, ax_data, where=ax_data < 0, alpha=0.15, color=RED)
        ax_accel.plot(s, ax_data, color=GREEN, linewidth=1.5, zorder=3)
        ax_accel.axhline(0, color='#ffffff', linewidth=0.5, alpha=0.2)
        ax_accel.set_xlim(s.min(), s.max())
        ax_accel.set_xlabel('Distance (m)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_accel.set_ylabel('Accel (m/s²)', color=TEXT, fontsize=9, fontfamily='monospace')
        ax_accel.set_title('Longitudinal Acceleration', color=TEXT, fontsize=11,
                           fontfamily='monospace', fontweight='bold', loc='left')
        ax_accel.grid(True, alpha=0.1, color='#ffffff')

    # ── Track formatting ─────────────────────────────────────────────────
    ax_track.set_aspect('equal')
    ax_track.set_xlabel('X (m)', color=TEXT, fontsize=9, fontfamily='monospace')
    ax_track.set_ylabel('Y (m)', color=TEXT, fontsize=9, fontfamily='monospace')
    ax_track.grid(True, alpha=0.05, color='#ffffff')

    handles = [
        mpatches.Patch(color=BOUND, label='Track Boundaries'),
        mpatches.Patch(color=BLUE, label='Centerline'),
    ]
    if has_raceline:
        handles.append(mpatches.Patch(color=RED, label='Raceline (speed)'))
    ax_track.legend(handles=handles, loc='upper right', fontsize=8,
                    facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)

    # ── Output ───────────────────────────────────────────────────────────
    if save_path:
        fig.savefig(save_path, dpi=200, facecolor=BG, bbox_inches='tight')
        print(f"[+] Saved to {save_path}")
    else:
        plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# RUN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    centerline = load_centerline(CENTERLINE_PATH)

    raceline = None
    if RACELINE_PATH:
        raceline = load_raceline(RACELINE_PATH)

    print_stats(raceline)
    plot_dashboard(centerline, raceline, save_path=SAVE_PATH)
