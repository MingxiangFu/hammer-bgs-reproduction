import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
import time
import gc
import psutil

# Add the current directory to the system path for imports
sys.path.insert(0, os.path.abspath('.'))

def load_yaml_config(config_file):
    """Load configuration from a YAML file."""
    if not os.path.exists(config_file):
        print(f"Config file not found: {config_file}")
        return {}
    
    try:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
            return config
    except Exception as e:
        print(f"Error loading config file: {e}")
        return {}

def create_density_map(x, y, ax, title=None, alpha=0.5, s=5, max_points=50000, show_ticks=False):
    """Create a simple density-like scatter plot (no KDE)."""
    start_time = time.time()
    print(f"Creating density map with {len(x)} points...")
    
    # Sample points if there are too many
    if len(x) > max_points:
        print(f"Sampling {max_points} points for density visualization...")
        indices = np.random.choice(len(x), max_points, replace=False)
        x_sample = x[indices]
        y_sample = y[indices]
    else:
        x_sample = x
        y_sample = y
    
    # Create a simple scatter plot with black points and low alpha for density effect
    ax.scatter(x_sample, y_sample, c='black', alpha=alpha/5, s=s)
    
    if title:
        # 垂直标题
        ax.set_title(title, fontsize=12, fontweight='bold', rotation=90, x=-0.15, y=0.5, va='center')
    ax.grid(alpha=0.3)
    # Fill the subplot box allocated by figure size / layout (may stretch UMAP axes)
    ax.set_aspect('auto')
    
    # 控制是否显示刻度
    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        # 添加刻度但保持简洁
        ax.tick_params(axis='both', which='major', labelsize=8)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    
    print(f"Density map created in {time.time() - start_time:.2f} seconds")

def create_plot_with_outliers(ax, data, mask, color, title=None, alpha=0.5, point_size=5, x_lim=None, y_lim=None, show_ticks=False):
    """Create plot with inset for outliers."""
    start_time = time.time()
    # Get coordinates for plot
    x = data.loc[mask, 'umap_x'].values
    y = data.loc[mask, 'umap_y'].values
    is_outlier = data.loc[mask, 'is_outlier'].values
    
    # Split data into main region and outliers
    main_mask = ~is_outlier
    outlier_mask = is_outlier
    
    # Only plot non-outlier points in the main plot
    main_points = np.sum(main_mask)
    if main_points > 0:
        ax.scatter(
            x[main_mask],
            y[main_mask],
            c=color,
            alpha=alpha,
            s=point_size
        )
    
    # Create inset for outliers if they exist
    outlier_points = np.sum(outlier_mask)
    if outlier_points > 0:
        # Calculate center of outliers
        outlier_x = x[outlier_mask]
        outlier_y = y[outlier_mask]
        
        # Calculate center of outliers for inset positioning
        center_x = np.mean(outlier_x)
        center_y = np.mean(outlier_y)
        
        # Calculate relative position for inset
        #inset_width = 0.3/3
        #inset_height = 0.3/3
        inset_width = 0.5/2
        inset_height = 0.5/2
        #inset_x = 0.95 - inset_width  # Right edge
        #inset_y = 0.98 - inset_height  # Top edge
        inset_x = 0.92 - inset_width  # Right edge
        inset_y = 0.82 - inset_height  # Top edge
        
        ax_inset = ax.inset_axes([inset_x, inset_y, inset_width, inset_height])
        
        # Plot outliers in inset
        ax_inset.scatter(
            outlier_x,
            outlier_y,
            c=color,
            alpha=alpha,
            s=point_size/2
        )
        
        ax_inset.set_title(f'Outliers\n(n={outlier_points})', fontsize=24)
        
        # Set the limits around the center
        margin = 0.1  # Adjust this value to control zoom level
        ax_inset.set_xlim(center_x - margin, center_x + margin)
        ax_inset.set_ylim(center_y - margin, center_y + margin)
        
        # Adjust tick parameters for inset
        ax_inset.tick_params(axis='both', which='major', labelsize=18)
        
        # Match parent subplot fill behavior
        ax_inset.set_aspect('auto')
    
    # Set title with count of points (non-outliers and outliers)
    if title:
        if outlier_points > 0:
            title_with_count = f"{title} (n={main_points}+{outlier_points})"
        else:
            title_with_count = f"{title} (n={main_points})"
        # 垂直标题
        ax.set_title(title_with_count, fontsize=12, fontweight='bold', rotation=90, x=-0.15, y=0.5, va='center')
    
    ax.grid(alpha=0.3)
    # Fill the subplot box allocated by figure size / layout (may stretch UMAP axes)
    ax.set_aspect('auto')
    
    # Set limits if provided
    if x_lim is not None:
        ax.set_xlim(x_lim)
    if y_lim is not None:
        ax.set_ylim(y_lim)
    
    # 控制是否显示刻度
    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        # 添加刻度但保持简洁
        ax.tick_params(axis='both', which='major', labelsize=26)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    
    print(f"Plot created in {time.time() - start_time:.2f} seconds - Main: {main_points}, Outliers: {outlier_points}")

def visualize_umap_main_labels(data, output_file, config):
    """Plot each main_label category in a 2×4 grid (last cell left blank).

    The first seven unique main labels are plotted using create_plot_with_outliers.
    Axes spines and tick widths are increased for better readability.
    """

    print("\n===== Creating UMAP Main-Label Visualizations =====")

    # Optional sampling for speed
    max_samples = config.get('max_samples', 0)
    if max_samples > 0 and len(data) > max_samples:
        print(f"Sampling {max_samples} of {len(data)} points for visualization …")
        data = data.sample(max_samples, random_state=42)

    # Ensure is_outlier boolean column exists
    if 'is_outlier' not in data.columns:
        data['is_outlier'] = False
    else:
        data['is_outlier'] = data['is_outlier'].astype(bool)

    # Prepare label list – respect custom order if provided
    main_labels = data['main_label'].unique()
    if config.get('main_label_order'):
        ordered = [lbl for lbl in config['main_label_order'] if lbl in main_labels]
        # Append any unforeseen labels to keep robustness
        ordered.extend([lbl for lbl in main_labels if lbl not in ordered])
        main_labels_list = ordered[:7]
    else:
        main_labels_list = sorted(main_labels)[:7]

    print(f"Main labels to plot: {main_labels_list}")

    # Color scheme
    color_scheme = config.get('color_scheme', [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f'
    ])
    main_label_colors = {lbl: color_scheme[i % len(color_scheme)] for i, lbl in enumerate(main_labels_list)}

    # Figure / axes setup: 2 rows × 4 columns
    fig_width = config.get('figure_width', 16)
    fig_height = config.get('figure_height', 8)
    #fig, axes = plt.subplots(2, 4, figsize=(fig_width, fig_height))
    fig, axes = plt.subplots(4, 2, figsize=(fig_width, fig_height))
    axes = axes.flatten()

    # Compute common axis limits based on non-outlier points for consistency
    non_outlier = ~data['is_outlier']
    x_min, x_max = data.loc[non_outlier, 'umap_x'].agg(['min', 'max'])
    y_min, y_max = data.loc[non_outlier, 'umap_y'].agg(['min', 'max'])
    margin_x = 0.02 * (x_max - x_min)
    margin_y = 0.02 * (y_max - y_min)
    x_lim = (x_min - margin_x, x_max + margin_x)
    y_lim = (y_min - margin_y, y_max + margin_y)

    # Plot each label
    alpha = config.get('umap_alpha', 0.1)
    point_size = config.get('point_size', 5)
    show_ticks = config.get('show_ticks', False)

    for idx, lbl in enumerate(main_labels_list):
        ax = axes[idx]
        mask = data['main_label'] == lbl

        # 不再为每幅子图添加标题，将标签集中到图例
        create_plot_with_outliers(
            ax,
            data,
            mask,
            main_label_colors[lbl],
            title=None,
            alpha=alpha,
            point_size=point_size,
            x_lim=x_lim,
            y_lim=y_lim,
            show_ticks=show_ticks
        )

        # 加粗边框与刻度
        ax.tick_params(width=1.5, length=4)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

    # 将右下角空白区域用作图例
    legend_ax = axes[7]
    # legend_ax.axis('off')  # Remove this to keep the frame visible

    # Add border configuration to match other subplots
    legend_ax.set_frame_on(True)
    legend_ax.set_xticks([])
    legend_ax.set_yticks([])
    for spine in legend_ax.spines.values():
        spine.set_linewidth(1.5)
    legend_ax.set_aspect('auto')
    legend_ax.grid(alpha=0)  # No grid for legend

    # Set same limits as other plots to ensure identical size
    legend_ax.set_xlim(x_lim)
    legend_ax.set_ylim(y_lim)

    # 构造带样本数量的图例条目（纵向单列）；支持 display_name_map
    display_name_map = config.get('display_name_map') or {}
    handles = []
    for lbl in main_labels_list:
        count = int((data['main_label'] == lbl).sum())
        #label_text = f"{lbl} (n={count})"
        label_text = display_name_map.get(lbl, lbl)
        handles.append(plt.Line2D([], [], marker='o', linestyle='', color=main_label_colors[lbl], label=label_text))

    legend_fontsize = config.get('legend_fontsize', 10)
    legend_ax.legend(handles=handles,
                     loc='center left',
                     fontsize=legend_fontsize,
                     frameon=False,
                     ncol=1,
                     handletextpad=0,  # Reduced from 0.4 to minimize gap between marker and text
                     columnspacing=0.8,
                     borderaxespad=-0.6,  # Reduced to 0 to move legend closer to the left edge
                     bbox_to_anchor=(0.0, 0.5))  # Anchor to left center to utilize left space

    # 隐藏其余（如果有）未使用的子图
    for j in range(len(main_labels_list), 7):
        axes[j].axis('off')

    # 调整整体布局（先 legend 再 tight_layout，可避免被覆盖）
    plt.tight_layout()

    # 保存图像
    print(f"Saving figure to {output_file} …")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    fig.savefig(output_file, dpi=config.get('dpi', 300), bbox_inches='tight')
    plt.close(fig)
    print("Visualization saved.")

def main():
    # Start timer
    start_time = time.time()
    
    parser = argparse.ArgumentParser(description='Visualize UMAP data with main and secondary labels')
    parser.add_argument('--catalog_file', help='Path to the catalog file with UMAP coordinates', 
                       default='data/merged_main_classifications_with_umap.csv')
    parser.add_argument('--output_file', default='output/Fig13_umap_labels_visualization.png', 
                       help='Output file for visualization')
    parser.add_argument('--config', help='YAML config file to load settings from', 
                       default='categories_config.yaml')
    parser.add_argument('--max_samples', type=int, help='Maximum number of samples to use (0 = use all)', 
                       default=0)
    
    args = parser.parse_args()
    
    # Create config object, starting with defaults
    config = {
        'catalog_file': 'data/merged_main_classifications_with_umap.csv',
        'output_file': 'output/Fig13_umap_labels_visualization.png',
        'figure_width': 20,
        'figure_height': 8,
        'umap_alpha': 0.1,
        'density_alpha': 0.5,
        'point_size': 5,
        'dpi': 300,
        'exclude_outliers': False,
        'max_samples': 0,  # 0 means use all data
        'max_points_kde': 50000,  # Maximum points to use for density visualization
        'subplot_ratio': 1.0,  # Default subplot ratio
        'show_ticks': False,  # Default show_ticks
        'wspace': 0.2,  # Default wspace
        'hspace': 0.2,  # Default hspace
        'legend_fontsize': 7,  # Default legend_fontsize
        'title': 'UMAP Visualization of Galaxy Classifications',  # Default title
        'title_fontsize': 16,  # Default title_fontsize
        'title_y': 0.97,  # Default title_y
        'left_margin': 0.02,  # Default left_margin
        'right_margin': 0.98,  # Default right_margin
        'bottom_margin': 0,  # Default bottom_margin
        'top_margin': 0.95,  # Default top_margin
        'left_title_width': 0.02,  # Default left_title_width
        'left_title_position': 0.01,  # Default left_title_position
        'adjust_left_margin': True,  # Default adjust_left_margin
        'use_tight_layout': True,  # Default use_tight_layout
        'display_name_map': {},  # Map internal class names to legend display names
    }

    # Override with command line arguments if provided
    if args.catalog_file:
        config['catalog_file'] = args.catalog_file
    if args.output_file:
        config['output_file'] = args.output_file
    if args.max_samples > 0:
        config['max_samples'] = args.max_samples
    
    # If a config file is provided, update with those settings
    if args.config:
        file_config = load_yaml_config(args.config)
        config.update(file_config)
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(config['output_file'])
    if not os.path.exists(output_dir) and output_dir:
        os.makedirs(output_dir)
    
    # Display memory usage
    process = psutil.Process(os.getpid())
    print(f"Initial memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")
    
    # Load catalog
    try:
        print(f"Loading catalog from {config['catalog_file']}")
        data = pd.read_csv(config['catalog_file'])
        
        # Check required columns
        required_columns = ['umap_x', 'umap_y', 'main_label', 'secondary_label']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Catalog is missing required columns: {missing_columns}")
        
        # Check for 'is_outlier' column, add if missing
        if 'is_outlier' not in data.columns:
            print("No 'is_outlier' column found, assuming all points are not outliers")
            data['is_outlier'] = False
        else:
            # Ensure it's boolean
            data['is_outlier'] = data['is_outlier'].astype(bool)
        
        # Display memory usage after loading data
        print(f"Loaded {len(data)} samples. Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")
        
    except Exception as e:
        print(f"Error loading or filtering catalog: {e}")
        return
    
    # Create UMAP visualizations (main labels only)
    visualize_umap_main_labels(data, config['output_file'], config)
    
    # Display final memory usage and elapsed time
    print(f"Final memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")
    print(f"Total execution time: {time.time() - start_time:.2f} seconds")
    print("\nVisualization complete!")

if __name__ == "__main__":
    main() 