"""
Utility functions for plotting and visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
import os


def setup_plot_style():
    """Set up consistent plot styling."""
    plt.style.use('default')
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10


def ensure_output_dir(output_dir, subdir=None):
    """Ensure output directory exists."""
    if subdir:
        full_path = os.path.join(output_dir, subdir)
    else:
        full_path = output_dir
    
    os.makedirs(full_path, exist_ok=True)
    return full_path


def save_plot(fig, filename, output_dir="../outputs/images", dpi=300):
    """Save plot with consistent formatting."""
    ensure_output_dir(output_dir)
    filepath = os.path.join(output_dir, filename)
    
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close(fig)
    
    print(f"✓ Plot saved to {filepath}")
    return filepath


def plot_time_series(data, title, ylabel, xlabel="Hour", save_name=None, output_dir="../outputs/images"):
    """Create a standardized time series plot."""
    setup_plot_style()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if isinstance(data, dict):
        for label, values in data.items():
            ax.plot(range(len(values)), values, label=label, linewidth=2)
        ax.legend()
    else:
        ax.plot(range(len(data)), data, linewidth=2)
    
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    
    if save_name:
        save_plot(fig, save_name, output_dir)
    else:
        plt.show()
    
    return fig, ax


def plot_comparison_bars(data, title, ylabel, save_name=None, output_dir="../outputs/images"):
    """Create a comparison bar chart."""
    setup_plot_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if isinstance(data, dict):
        labels = list(data.keys())
        values = list(data.values())
        
        if isinstance(values[0], tuple):  # (mean, std) pairs
            means = [v[0] for v in values]
            stds = [v[1] for v in values]
            bars = ax.bar(labels, means, yerr=stds, capsize=5, alpha=0.7)
        else:
            bars = ax.bar(labels, values, alpha=0.7)
        
        # Color bars with different colors
        colors = plt.cm.tab10(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
    
    ax.set_title(title, fontweight='bold')
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_name:
        save_plot(fig, save_name, output_dir)
    else:
        plt.show()
    
    return fig, ax
