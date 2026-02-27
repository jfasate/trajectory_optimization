#!/usr/bin/env python3
"""
Raceline Visualization Tool

This script visualizes the track centerline and optimized raceline generated
by your lane_generator and main_globaltraj scripts.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
import matplotlib.patches as mpatches

class RacelineVisualizer:
    def __init__(self, centerline_file, raceline_file=None):
        """
        Initialize the visualizer with track and raceline data.
        
        Args:
            centerline_file (str): Path to the centerline CSV file
            raceline_file (str): Path to the raceline CSV file (optional)
        """
        self.centerline_file = centerline_file
        self.raceline_file = raceline_file
        self.centerline_data = None
        self.raceline_data = None
        self.track_boundaries = None
        
    def load_centerline(self):
        """Load centerline data from CSV file."""
        try:
            self.centerline_data = pd.read_csv(self.centerline_file)
            print(f"Loaded centerline data: {len(self.centerline_data)} points")
            print(f"Centerline columns: {list(self.centerline_data.columns)}")
        except Exception as e:
            print(f"Error loading centerline data: {e}")
            return False
        return True
    
    def load_raceline(self):
        """Load raceline data from CSV file."""
        if not self.raceline_file or not os.path.exists(self.raceline_file):
            print("No raceline file provided or file doesn't exist")
            return False
            
        try:
            # Read the raceline file with semicolon delimiter and skip comment lines
            self.raceline_data = pd.read_csv(self.raceline_file, 
                                            delimiter=';', 
                                            comment='#', 
                                            skipinitialspace=True,
                                            header=None,
                                            names=['s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm', 'vx_mps', 'ax_mps2'])
            print(f"Loaded raceline data: {len(self.raceline_data)} points")
            print(f"Raceline columns: {list(self.raceline_data.columns)}")
        except Exception as e:
            print(f"Error loading raceline data: {e}")
            return False
        return True
    
    def extract_coordinates(self, data, x_col_names=['x', 'X', 'x_m', '0'], y_col_names=['y', 'Y', 'y_m', '1']):
        """
        Extract x, y coordinates from data, trying common column names.
        
        Args:
            data (pd.DataFrame): The data to extract coordinates from
            x_col_names (list): Possible names for x coordinate column
            y_col_names (list): Possible names for y coordinate column
            
        Returns:
            tuple: (x_coords, y_coords) or (None, None) if not found
        """
        x_col = None
        y_col = None
        
        # Find x coordinate column
        for col in x_col_names:
            if col in data.columns:
                x_col = col
                break
        
        # Find y coordinate column
        for col in y_col_names:
            if col in data.columns:
                y_col = col
                break
        
        # If no named columns found, try numeric indices (for raceline files)
        if x_col is None and 1 in data.columns:
            x_col = 1  # x_m is the second column (0-indexed) in raceline files
        if y_col is None and 2 in data.columns:
            y_col = 2  # y_m is the third column (0-indexed) in raceline files
        
        if x_col is None or y_col is None:
            print(f"Could not find coordinate columns. Available columns: {list(data.columns)}")
            return None, None
            
        return data[x_col].values, data[y_col].values
    
    def calculate_track_boundaries(self, centerline_x, centerline_y, track_width=10.0):
        """
        Calculate track boundaries based on centerline and track width.
        
        Args:
            centerline_x (array): X coordinates of centerline
            centerline_y (array): Y coordinates of centerline
            track_width (float): Total track width (meters)
        """
        # Calculate track direction vectors
        dx = np.gradient(centerline_x)
        dy = np.gradient(centerline_y)
        
        # Normalize direction vectors
        magnitude = np.sqrt(dx**2 + dy**2)
        dx_norm = dx / magnitude
        dy_norm = dy / magnitude
        
        # Calculate perpendicular vectors (normal to track)
        normal_x = -dy_norm
        normal_y = dx_norm
        
        # Calculate boundaries
        half_width = track_width / 2.0
        
        left_bound_x = centerline_x + normal_x * half_width
        left_bound_y = centerline_y + normal_y * half_width
        
        right_bound_x = centerline_x - normal_x * half_width
        right_bound_y = centerline_y - normal_y * half_width
        
        return (left_bound_x, left_bound_y), (right_bound_x, right_bound_y)
    
    def plot_track_with_raceline(self, figsize=(12, 8), track_width=10.0, show_speed=False):
        """
        Plot the track with centerline and raceline.
        
        Args:
            figsize (tuple): Figure size (width, height)
            track_width (float): Track width for boundary calculation
            show_speed (bool): Whether to color-code raceline by speed
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Extract centerline coordinates
        center_x, center_y = self.extract_coordinates(self.centerline_data)
        if center_x is None:
            print("Failed to extract centerline coordinates")
            return
        
        # Calculate track boundaries
        (left_x, left_y), (right_x, right_y) = self.calculate_track_boundaries(
            center_x, center_y, track_width
        )
        
        # Plot track boundaries
        ax.fill_between(left_x, left_y, right_x, right_y, 
                       alpha=0.3, color='gray', label='Track Surface')
        ax.plot(left_x, left_y, 'k--', linewidth=1, alpha=0.7, label='Track Boundaries')
        ax.plot(right_x, right_y, 'k--', linewidth=1, alpha=0.7)
        
        # Plot centerline
        ax.plot(center_x, center_y, 'b-', linewidth=2, alpha=0.8, label='Centerline')
        
        # Plot raceline if available
        if self.raceline_data is not None:
            race_x, race_y = self.extract_coordinates(self.raceline_data)
            if race_x is not None:
                if show_speed and 'vx_mps' in self.raceline_data.columns:
                    # Color-coded by speed
                    speeds = self.raceline_data['vx_mps'].values
                    points = np.array([race_x, race_y]).T.reshape(-1, 1, 2)
                    segments = np.concatenate([points[:-1], points[1:]], axis=1)
                    
                    lc = LineCollection(segments, cmap='plasma', linewidth=3)
                    lc.set_array(speeds[:-1])
                    line = ax.add_collection(lc)
                    cbar = plt.colorbar(line, ax=ax, label='Speed (m/s)')
                    ax.plot([], [], color='red', linewidth=3, label='Raceline (Speed Colored)')
                else:
                    ax.plot(race_x, race_y, 'r-', linewidth=3, alpha=0.9, label='Raceline')
        
        # Formatting
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_title('Track Layout with Raceline')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # Add some statistics if raceline is available
        if self.raceline_data is not None:
            stats_text = self.get_raceline_stats()
            if stats_text:
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        return fig, ax
    
    def get_raceline_stats(self):
        """Generate statistics text for the raceline."""
        if self.raceline_data is None:
            return ""
        
        stats = []
        race_x, race_y = self.extract_coordinates(self.raceline_data)
        
        if race_x is not None:
            # Calculate track length
            distances = np.sqrt(np.diff(race_x)**2 + np.diff(race_y)**2)
            total_length = np.sum(distances)
            stats.append(f"Track Length: {total_length:.1f} m")
        
        # Speed statistics if available
        if 'vx_mps' in self.raceline_data.columns:
            speeds = self.raceline_data['vx_mps'].values
            stats.append(f"Max Speed: {np.max(speeds):.1f} m/s")
            stats.append(f"Min Speed: {np.min(speeds):.1f} m/s")
            stats.append(f"Avg Speed: {np.mean(speeds):.1f} m/s")
        
        # Curvature statistics if available
        if 'kappa_radpm' in self.raceline_data.columns:
            curvature = self.raceline_data['kappa_radpm'].values
            max_curvature = np.max(np.abs(curvature))
            stats.append(f"Max Curvature: {max_curvature:.3f} rad/m")
        
        return "\n".join(stats)
    
    def plot_speed_profile(self):
        """Plot speed profile along the track."""
        if self.raceline_data is None or 'vx_mps' not in self.raceline_data.columns:
            print("No speed data available for plotting")
            return
        
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Calculate distance along track
        race_x, race_y = self.extract_coordinates(self.raceline_data)
        if race_x is not None:
            distances = np.sqrt(np.diff(race_x)**2 + np.diff(race_y)**2)
            cumulative_distance = np.concatenate([[0], np.cumsum(distances)])
        else:
            cumulative_distance = range(len(self.raceline_data))
        
        speeds = self.raceline_data['vx_mps'].values
        
        ax.plot(cumulative_distance, speeds, 'b-', linewidth=2)
        ax.fill_between(cumulative_distance, speeds, alpha=0.3)
        ax.set_xlabel('Distance along Track (m)')
        ax.set_ylabel('Speed (m/s)')
        ax.set_title('Speed Profile Along Raceline')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig, ax
    
    def interactive_plot(self):
        """Create an interactive plot with both track and speed profile."""
        if self.raceline_data is not None and 'vx_mps' in self.raceline_data.columns:
            # Create subplots
            fig = plt.figure(figsize=(15, 10))
            
            # Track plot
            ax1 = plt.subplot(2, 1, 1)
            plt.sca(ax1)
            self.plot_track_with_raceline(figsize=(15, 6), show_speed=True)
            
            # Speed profile
            ax2 = plt.subplot(2, 1, 2)
            plt.sca(ax2)
            self.plot_speed_profile()
            
            plt.tight_layout()
        else:
            self.plot_track_with_raceline(figsize=(12, 8))
        
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Visualize raceline and track data')
    parser.add_argument('centerline', help='Path to centerline CSV file')
    parser.add_argument('--raceline', help='Path to raceline CSV file (optional)')
    parser.add_argument('--width', type=float, default=10.0, help='Track width in meters')
    parser.add_argument('--speed', action='store_true', help='Show speed-colored raceline')
    parser.add_argument('--save', help='Save plot to file instead of showing')
    
    args = parser.parse_args()
    
    # Create visualizer
    viz = RacelineVisualizer(args.centerline, args.raceline)
    
    # Load data
    if not viz.load_centerline():
        return
    
    viz.load_raceline()
    
    # Create visualization
    if args.save:
        fig, ax = viz.plot_track_with_raceline(track_width=args.width, show_speed=args.speed)
        plt.savefig(args.save, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {args.save}")
    else:
        viz.interactive_plot()

if __name__ == "__main__":
    # Example usage when run directly
    # You can modify these paths to match your file structure
    
    # Example file paths - modify these to match your actual files
    centerline_file = "/global_racetrajectory_optimization/inputs/tracks/levine_2nd.csv"  # Output from lane_generator
    raceline_file = "/global_racetrajectory_optimization/outputs/traj_race_cl.csv"      # Output from main_globaltraj
    
    # Check if example files exist
    if os.path.exists(centerline_file):
        viz = RacelineVisualizer(centerline_file, raceline_file if os.path.exists(raceline_file) else None)
        
        if viz.load_centerline():
            viz.load_raceline()
            viz.interactive_plot()
        else:
            print("Failed to load centerline data")
    else:
        print(f"Centerline file '{centerline_file}' not found.")
        print("Usage examples:")
        print("python raceline_visualization.py centerline.csv --raceline raceline.csv")
        print("python raceline_visualization.py centerline.csv --width 12.0 --speed")
        print("python raceline_visualization.py centerline.csv --save track_plot.png")