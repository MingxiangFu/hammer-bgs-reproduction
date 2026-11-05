import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import argparse
import importlib
import inspect
import sys
from typing import Dict, List, Callable, Optional, Tuple, Set

# Define a fixed color scheme for consistent visualization
# Using a perceptually distinct color palette
COLOR_SCHEME = [
    '#1f77b4',  # blue
    '#ff7f0e',  # orange
    '#2ca02c',  # green
    '#d62728',  # red
    '#9467bd',  # purple
    '#8c564b',  # brown
    '#e377c2',  # pink
    '#7f7f7f',  # gray
    '#bcbd22',  # yellow-green
    '#17becf',  # cyan
    '#aec7e8',  # light blue
    '#ffbb78',  # light orange
    '#98df8a',  # light green
    '#ff9896',  # light red
    '#c5b0d5',  # light purple
    '#c49c94',  # light brown
]

def load_catalog_with_umap(catalog_file):
    """Load catalog with UMAP coordinates."""
    catalog = pd.read_csv(catalog_file)
    # Check if catalog has UMAP coordinates
    required_columns = ['umap_x', 'umap_y', 'is_outlier', 'index']
    missing_columns = [col for col in required_columns if col not in catalog.columns]
    if missing_columns:
        raise ValueError(f"Catalog is missing required columns: {missing_columns}")
    
    return catalog

def load_functions_from_module(module_path):
    """Dynamically load functions from a module."""
    try:
        # Get the directory containing the module
        module_dir = os.path.dirname(module_path)
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        
        # Import module
        module_name = os.path.basename(module_path).replace('.py', '')
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Get all functions that take a DataFrame as input and return a DataFrame
        functions = {}
        for name, obj in inspect.getmembers(module):
            if inspect.isfunction(obj) and 'df' in inspect.signature(obj).parameters:
                functions[name] = obj
        
        return functions
    except Exception as e:
        print(f"Error loading functions from module: {e}")
        return {}

def get_available_functions(functions):
    """Get list of available functions."""
    return list(functions.keys())

def apply_selection(catalog, selection_function):
    """Apply selection function to catalog."""
    try:
        # Apply selection function
        result = selection_function(catalog)
        # Return indices of selected rows
        if isinstance(result, pd.DataFrame):
            return result['index'].values
        else:
            return []
    except Exception as e:
        print(f"Error applying selection: {e}")
        return []

def apply_classification(catalog, classification_function):
    """Apply classification function to catalog."""
    try:
        # Apply classification function
        result = classification_function(catalog)
        # Return indices of selected rows
        if isinstance(result, pd.DataFrame):
            return result['index'].values
        else:
            return []
    except Exception as e:
        print(f"Error applying classification: {e}")
        return []

def calculate_adaptive_alpha(point_counts, min_alpha=0.02, max_alpha=0.3):
    """Calculate adaptive alpha value based on point counts.
    
    Uses median point density as reference to adjust transparency.
    """
    if not point_counts:
        return max_alpha
    
    # 从字典中提取计数值并计算中位数
    counts = list(point_counts.values())
    median_count = np.median(counts)
    
    # If median is very small, use maximum alpha
    if median_count < 100:
        return max_alpha
    
    # Scale alpha inversely proportional to count, but keep within bounds
    alphas = {}
    for name, count in point_counts.items():
        alpha = max(min_alpha, min(max_alpha, median_count / max(count, 1)))
        alphas[name] = alpha
    
    return alphas

def create_plot(ax, data, mask, colors, title=None, show_others=True, 
                show_legend=False, class_colors=None, unique_classes=None,
                alpha=0.5, point_size=15, inset_alpha=None):
    """Create plot with inset for outliers."""
    embedding = data[['umap_x', 'umap_y']].values
    is_outlier = data['is_outlier'].values.astype(bool)
    
    # Set inset alpha if not provided
    if inset_alpha is None:
        inset_alpha = alpha
    
    # Split data into main region and outliers
    main_mask = ~is_outlier
    outlier_mask = is_outlier
    
    if show_others:
        # Plot other classes in background
        other_mask = ~mask
        ax.scatter(
            embedding[other_mask & main_mask, 0],
            embedding[other_mask & main_mask, 1],
            c='lightgray',
            alpha=0.1,
            s=3
        )
    
    # Plot main region
    points_to_plot = mask & main_mask
    if np.any(points_to_plot):
        ax.scatter(
            embedding[points_to_plot, 0],
            embedding[points_to_plot, 1],
            c=colors if isinstance(colors, str) else [colors[i] for i in np.where(points_to_plot)[0]],
            alpha=alpha,
            s=point_size
        )
    
    # Create inset for outliers if they exist
    if np.any(outlier_mask & mask):
        # Calculate center of outliers
        outlier_points = embedding[mask & outlier_mask]
        if len(outlier_points) > 0:
            center_x = np.mean(outlier_points[:, 0])
            center_y = np.mean(outlier_points[:, 1])
            
            # Calculate relative position for inset
            inset_width = 0.3/3
            inset_height = 0.3/3
            inset_x = 0.95 - inset_width  # Place near right edge
            inset_y = 0.95 - inset_height  # Place near top edge
            
            ax_inset = ax.inset_axes([inset_x, inset_y, inset_width, inset_height])
            
            if show_others:
                ax_inset.scatter(
                    embedding[other_mask & outlier_mask, 0],
                    embedding[other_mask & outlier_mask, 1],
                    c='lightgray',
                    alpha=0.1,
                    s=1
                )
            
            points_to_plot = mask & outlier_mask
            ax_inset.scatter(
                embedding[points_to_plot, 0],
                embedding[points_to_plot, 1],
                c=colors if isinstance(colors, str) else [colors[i] for i in np.where(points_to_plot)[0]],
                alpha=inset_alpha,
                s=3
            )
            ax_inset.set_title('Outliers', fontsize=6)
            
            # Set the limits around the center
            margin = 0.5  # Adjust this value to control zoom level
            ax_inset.set_xlim(center_x - margin, center_x + margin)
            ax_inset.set_ylim(center_y - margin, center_y + margin)
            
            # Adjust tick parameters for inset
            ax_inset.tick_params(axis='both', which='major', labelsize=4)
            
            # Make sure axes are equal for inset
            ax_inset.set_aspect('equal')
    
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # Make sure axes are equal for main plot
    ax.set_aspect('equal')
    
    if show_legend and class_colors is not None and unique_classes is not None:
        handles = [plt.scatter([], [], c=class_colors[name], label=name) for name in unique_classes]
        ax.legend(handles=handles, fontsize=8, loc='lower right', markerscale=2)

def visualize_classifications(catalog, classifications, 
                             output_base="classification_umap",
                             custom_colors=None,
                             manual_alpha=None,
                             figure_width=None,
                             figure_height=None,
                             n_cols=2,
                             wspace=0.3,
                             hspace=0.4,
                             dpi=300):
    """Visualize UMAP for multiple classifications.
    
    Parameters:
    -----------
    catalog : pandas.DataFrame
        DataFrame containing UMAP coordinates
    classifications : dict
        Dictionary mapping classification names to indices
    output_base : str
        Base name for output files
    custom_colors : dict, optional
        Custom color mapping
    manual_alpha : float or dict, optional
        Manual alpha value(s). Can be a single float for all classes or a dict mapping class names to alpha values
    figure_width : float, optional
        Width of the figure in inches (default is calculated based on n_cols)
    figure_height : float, optional
        Height of the figure in inches (default is calculated based on row count)
    n_cols : int, optional
        Number of columns in the grid layout
    wspace : float, optional
        Width spacing between subplots
    hspace : float, optional
        Height spacing between subplots
    dpi : int, optional
        DPI for saved figure
    """
    
    # Combine data and create color array
    data = catalog
    embedding = data[['umap_x', 'umap_y']].values
    
    # Get classification names in the order they were specified
    classification_names = list(classifications.keys())
    
    # Create color mapping based on the order of classifications
    class_colors = {}
    for idx, class_name in enumerate(classification_names):
        class_colors[class_name] = COLOR_SCHEME[idx % len(COLOR_SCHEME)]
    
    # Override with custom colors if provided
    if custom_colors:
        for class_name, color in custom_colors.items():
            if class_name in classification_names:
                class_colors[class_name] = color
    
    # Calculate grid dimensions
    n_plots = len(classifications) + 1
    n_rows = (n_plots + n_cols - 1) // n_cols  # Ceiling division
    
    # Set figure dimensions
    if figure_width is None:
        figure_width = 12 * n_cols
    if figure_height is None:
        figure_height = 6 * n_rows
    
    # Create figure
    fig = plt.figure(figsize=(figure_width, figure_height))
    gs = GridSpec(n_rows, n_cols, figure=fig, wspace=wspace, hspace=hspace)
    
    # Determine alpha values
    if manual_alpha is not None:
        # If manual_alpha is a single value, apply to all classes
        if isinstance(manual_alpha, (int, float)):
            alphas = {class_name: manual_alpha for class_name in classification_names}
        # If manual_alpha is a dict, use it directly
        elif isinstance(manual_alpha, dict):
            alphas = manual_alpha
            # Fill in missing classes with default alpha
            for class_name in classification_names:
                if class_name not in alphas:
                    alphas[class_name] = 0.5
        else:
            # Fall back to adaptive alpha if manual_alpha is invalid
            point_counts = {class_name: len(indices) for class_name, indices in classifications.items()}
            alphas = calculate_adaptive_alpha(point_counts)
    else:
        # Use adaptive alpha
        point_counts = {class_name: len(indices) for class_name, indices in classifications.items()}
        alphas = calculate_adaptive_alpha(point_counts)
    
    # Create "All Classes" plot with all classified points
    ax_all = fig.add_subplot(gs[0, 0])
    
    # Get consistent axis limits from all data
    main_mask = ~data['is_outlier'].values.astype(bool)
    x_min, x_max = np.min(embedding[main_mask, 0]), np.max(embedding[main_mask, 0])
    y_min, y_max = np.min(embedding[main_mask, 1]), np.max(embedding[main_mask, 1])

    all_class_mask = np.zeros(len(data), dtype=bool)

    # Add background for points not in any classification
    other_mask = ~all_class_mask
    if np.any(other_mask & main_mask):
        ax_all.scatter(
            embedding[other_mask & main_mask, 0],
            embedding[other_mask & main_mask, 1],
            c='lightgray',
            alpha=0.1,
            s=3
        )
    
    # Plot all classifications together
    for class_name, indices in classifications.items():
        class_mask = np.zeros(len(data), dtype=bool)
        class_mask[data['index'].isin(indices)] = True
        # Plot each class with its own color
        create_plot(ax_all, data, class_mask, class_colors[class_name], 
                   show_others=False, alpha=alphas[class_name])
        all_class_mask = all_class_mask | class_mask
    
    ax_all.set_title('All Classes', fontsize=14, fontweight='bold')
    ax_all.grid(alpha=0.3)
    ax_all.set_aspect('equal')

    
    
    # Add legend for "All Classes" plot
    handles = [plt.scatter([], [], c=class_colors[name], label=name) for name in classification_names]
    ax_all.legend(handles=handles, fontsize=8, loc='best', markerscale=2)
    
    # Set axis limits
    ax_all.set_xlim(x_min, x_max)
    ax_all.set_ylim(y_min, y_max)
    
    # Create individual plots for each classification
    for idx, (class_name, indices) in enumerate(classifications.items()):
        # Calculate position in the grid, starting from position 1 (0,1)
        grid_idx = idx + 1  # +1 because position 0,0 is taken by "all" plot
        row = grid_idx // n_cols
        col = grid_idx % n_cols
        
        ax = fig.add_subplot(gs[row, col])
        
        # Create mask for this classification
        mask = np.zeros(len(data), dtype=bool)
        mask[data['index'].isin(indices)] = True
        
        # Get color from the ordered color scheme
        color = class_colors[class_name]
        
        # Create plot with appropriate alpha
        create_plot(ax, data, mask, color, class_name, alpha=alphas[class_name])
        
        # Set consistent axis limits
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    
    plt.suptitle('UMAP Visualization of Galaxy Classifications', fontsize=16, fontweight='bold')
    plt.savefig(f"{output_base}.png", dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Classification UMAP visualization saved to {output_base}.png")

def main():
    parser = argparse.ArgumentParser(description='Visualize UMAP plots based on custom classifications')
    parser.add_argument('--catalog_file', help='Path to the catalog file with UMAP coordinates', default='data/merged_main_classifications_with_umap.csv')
    parser.add_argument('--classification_module', help='Path to Python module with classification functions', default='scripts/utils/target_classification.py')
    parser.add_argument('--selection_module', help='Path to Python module with selection functions', default='scripts/utils/target_selection.py')
    parser.add_argument('--output_base', default='classification_umap', help='Base name for output files')
    parser.add_argument('--selection', required=True, help='Selection function to use')
    parser.add_argument('--classifications', nargs='+', required=True, help='List of classification functions to use')
    # 添加新的参数
    parser.add_argument('--alpha', type=float, help='Manual alpha value for all classes (0.0-1.0)')
    parser.add_argument('--figure_width', type=float, help='Figure width in inches')
    parser.add_argument('--figure_height', type=float, help='Figure height in inches')
    parser.add_argument('--n_cols', type=int, default=2, help='Number of columns in the grid layout (default: 2)')
    parser.add_argument('--wspace', type=float, default=0.3, help='Width spacing between subplots (default: 0.3)')
    parser.add_argument('--hspace', type=float, default=0.4, help='Height spacing between subplots (default: 0.4)')
    parser.add_argument('--dpi', type=int, default=300, help='DPI for saved figure (default: 300)')
    
    args = parser.parse_args()
    
    # Load catalog
    print(f"Loading catalog from {args.catalog_file}")
    catalog = load_catalog_with_umap(args.catalog_file)
    
    # Load selection functions
    print(f"Loading selection functions from {args.selection_module}")
    selection_functions = load_functions_from_module(args.selection_module)
    
    # Load classification functions
    print(f"Loading classification functions from {args.classification_module}")
    classification_functions = load_functions_from_module(args.classification_module)
    
    # Show available functions if requested
    if not args.selection or not args.classifications:
        print("\nAvailable selection functions:")
        print(get_available_functions(selection_functions))
        print("\nAvailable classification functions:")
        print(get_available_functions(classification_functions))
        return
    
    # Check if requested selection function is available
    if args.selection not in selection_functions:
        print(f"Error: Selection function '{args.selection}' not found")
        print("Available selection functions:", get_available_functions(selection_functions))
        return
    
    # Check if requested classification functions are available
    missing_classifications = [c for c in args.classifications if c not in classification_functions]
    if missing_classifications:
        print(f"Error: The following classification functions were not found: {missing_classifications}")
        print("Available classification functions:", get_available_functions(classification_functions))
        return
    
    # Apply selection first
    print(f"\nApplying selection: {args.selection}")
    selected_indices = apply_selection(catalog, selection_functions[args.selection])
    if not selected_indices.size:
        print("No points selected after applying selection function")
        return
    
    print(f"Selected {len(selected_indices)} points")
    selected_catalog = catalog[catalog['index'].isin(selected_indices)].copy()
    
    # Apply classifications to selected subset
    classifications = {}
    for class_name in args.classifications:
        print(f"\nApplying classification: {class_name}")
        indices = apply_classification(selected_catalog, classification_functions[class_name])
        if indices.size:
            classifications[class_name] = indices
            print(f"  -> Selected {len(indices)} points")
        else:
            print(f"  -> No points selected")
    
    # Visualize
    if classifications:
        print("\nGenerating visualization...")
        visualize_classifications(
            catalog, 
            classifications, 
            args.output_base,
            manual_alpha=args.alpha,
            figure_width=args.figure_width,
            figure_height=args.figure_height,
            n_cols=args.n_cols,
            wspace=args.wspace,
            hspace=args.hspace,
            dpi=args.dpi
        )
    else:
        print("No valid classifications to visualize")

if __name__ == "__main__":
    main() 