import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import os
import argparse
import io
from PIL import Image
import json

# Parse command line arguments
parser = argparse.ArgumentParser(description='Process and visualize label data from CSV.')
parser.add_argument('--main_label_key', type=str, default='main_label', help='Main label key')
parser.add_argument('--secondary_label_key', type=str, default='secondary_label', help='Secondary label key')
parser.add_argument('--include_expert', action='store_true', help='Include expert label visualizations')
parser.add_argument('--plot_individual', action='store_true', help='Plot individual subset visualizations')
parser.add_argument('--plot_combined', action='store_true', help='Plot combined subset visualizations')
parser.add_argument('--plot_counts', action='store_true', help='Plot count matrices')
parser.add_argument('--plot_percentages', action='store_true', help='Plot percentage matrices')
parser.add_argument('--horizontal_layout', action='store_true', help='Use horizontal layout for two plots (default is vertical)')
parser.add_argument('--individual_fig_width', type=float, default=7, help='Individual plot width')
parser.add_argument('--individual_fig_height', type=float, default=7, help='Individual plot height')
parser.add_argument('--combined_fig_width', type=float, default=22, help='Figure width for combined plots')
parser.add_argument('--combined_fig_height', type=float, default=20, help='Figure height for combined plots')
parser.add_argument('--cbar_width', type=float, default=0.02, help='Colorbar width as a fraction of figure width')
parser.add_argument('--cbar_height', type=float, default=0.8, help='Colorbar height as a fraction of figure height')
parser.add_argument('--annotation_fontsize', type=int, default=14, help='Font size for matrix annotations')
parser.add_argument('--title_fontsize', type=int, default=20, help='Font size for plot titles')
parser.add_argument('--label_fontsize', type=int, default=18, help='Font size for axis labels')
parser.add_argument('--tick_label_fontsize', type=int, default=15, help='Font size for heat-map axis tick labels')
parser.add_argument('--category_tick_rotation', type=float, default=45,
                    help='Rotation angle (degrees) for category tick labels on histogram/matrix x-axes')
parser.add_argument('--column_sum_height', type=float, default=3, help='Height (in inches) of the top bar plot that shows per-class totals')
parser.add_argument('--input_file', type=str, default='data/merged_main_classifications_with_umap.csv', 
                   help='Path to input CSV file')
parser.add_argument('--output_dir', type=str, default='output', help='Directory to save output files')
parser.add_argument('--individual_colorbars', action='store_true', 
                   help='Use individual colorbars for each heatmap instead of a shared one')
parser.add_argument('--prefix', type=str, default='', help='Prefix for output files')
parser.add_argument('--bar_stem', type=str, default=None,
                    help='Filename stem for the main-label count panel, without an extension')
parser.add_argument('--matrix_stem', type=str, default=None,
                    help='Filename stem for the label-combination panel, without an extension')
parser.add_argument('--show_row_sums', action='store_true',
                   help='Show row sums (total counts and percentages) next to the matrix in combined plots')
parser.add_argument('--row_sum_bar_height', type=float, default=0.8,
                   help='Height of bars in row sum plot (default: 0.8)')
parser.add_argument('--colorbar_height_scale', type=float, default=0.05,
                   help='Scale factor for colorbar height (default: 0.05)')
parser.add_argument('--row_sum_height_ratio', type=float, default=0.8,
                   help='Height ratio of row sum plot relative to matrix height (default: 0.8)')
parser.add_argument('--matrix_width', type=float, default=8,
                   help='Width of the matrix plot in inches (default: 8)')
parser.add_argument('--matrix_height', type=float, default=8,
                   help='Height of the matrix plot in inches (default: 8)')
parser.add_argument('--row_sum_width', type=float, default=3,
                   help='Width of the row sum plot in inches (default: 3)')
parser.add_argument('--colorbar_height', type=float, default=0.5,
                   help='Height of the colorbar in inches (default: 0.5)')
parser.add_argument('--colorbar_width', type=float, default=8,
                   help='Width of the colorbar in inches (default: 8)')
parser.add_argument('--spacing', type=float, default=0.5,
                   help='Spacing between components in inches (default: 0.5)')
parser.add_argument('--dpi', type=int, default=300,
                   help='DPI for the output image (default: 300)')
parser.add_argument('--matrix_title_pad', type=float, default=20,
                   help='Padding for matrix title (default: 20)')
parser.add_argument('--row_sum_title_pad', type=float, default=30,
                   help='Padding for row sum title (default: 30)')
parser.add_argument('--vertical_spacing', type=int, default=30,
                   help='Vertical spacing between content regions in pixels (default: 30, 0 means no content reflow)')
parser.add_argument('--min_whitespace_height', type=int, default=10,
                   help='Minimum height of white space regions to remove in pixels (default: 10, smaller white spaces like character gaps will be preserved)')
parser.add_argument('--colorbar_x_offset', type=int, default=0,
                   help='X offset for colorbar (default: 0)')
parser.add_argument('--stats_x_offset', type=int, default=0,
                   help='X offset for stats panel (default: 0)')
parser.add_argument('--stats_y_offset', type=int, default=0,
                   help='Y offset for stats panel (default: 0)')
parser.add_argument('--label_name_map', type=str, default='',
                    help='Mapping of original category names to display names. '
                         'Format: "orig1=disp1,orig2=disp2" or provide path to JSON file.')
parser.add_argument('--output_width', type=int, default=800,
                    help='Final figure width in pixels when combining components (default: 800)')
parser.add_argument('--bar_left_pad', type=int, default=80, help='Left padding for top bar chart (pixels)')
parser.add_argument('--bar_right_pad', type=int, default=None, help='Right padding for top bar chart (pixels)')
parser.add_argument('--matrix_left_pad', type=int, default=None, help='Left padding for heat-map matrix (pixels)')
parser.add_argument('--matrix_right_pad', type=int, default=None, help='Right padding for heat-map matrix (pixels)')
parser.add_argument('--cbar_left_pad', type=int, default=160, help='Left padding for color bar (pixels)')
parser.add_argument('--cbar_right_pad', type=int, default=None, help='Right padding for color bar (pixels)')
args = parser.parse_args()

# If neither plot type is specified, enable both by default
if not (args.plot_individual or args.plot_combined):
    args.plot_individual = True
    args.plot_combined = True

# If neither count nor percentages specified, enable both by default
if not (args.plot_counts or args.plot_percentages):
    args.plot_counts = True
    args.plot_percentages = True

# Create output directory if it doesn't exist
os.makedirs(args.output_dir, exist_ok=True)

# User-defined order for categories
# You can modify these lists to change the order of categories displayed in the matrices
MAIN_LABEL_ORDER = ['unbarred_spirals', 'barred_spirals','smooth', 'irregular', 'edge_on_with_bulge', 'edge_on_no_bulge','defective', 'mergers', 'pair_group']  # Example order
SECONDARY_LABEL_ORDER = MAIN_LABEL_ORDER
MAIN_LABEL_EXPERT_ORDER = MAIN_LABEL_ORDER
SECONDARY_LABEL_EXPERT_ORDER = MAIN_LABEL_ORDER
INVALID_LABELS = ['NA_Value', 'low_confidence']

# Optional user-defined display names; edit to customise.
MAIN_LABEL_DISPLAY_NAMES = [
    'Unbarred\nSpirals',
    'Barred\nSpirals',
    'Smooth',
    'Irregular',
    'Edge-On\nWith Bulge',
    'Edge-On\nNo Bulge',
    'Defective',
    'Mergers',
    'Pair /\nGroup'
]  # Ensure length matches MAIN_LABEL_ORDER. Modify as needed.

# Read CSV file
print(f"Reading CSV file {args.input_file}...")
df = pd.read_csv(args.input_file)

# Filter out rows with subset_no < 0
df_filtered = df[df['subset_no'] >= 0]

# Get unique subset numbers
subset_numbers = sorted(df_filtered['subset_no'].unique())

# Function to reorder a dataframe according to specified index and column orders
def reorder_dataframe(df, index_order, column_order):
    # Filter to only include categories that are in the data
    index_order = [idx for idx in index_order if idx in df.index]
    column_order = [col for col in column_order if col in df.columns]
    
    # Add any categories that are in the data but not in the order list
    missing_indices = [idx for idx in df.index if idx not in index_order]
    missing_columns = [col for col in df.columns if col not in column_order]
    
    # Complete orders
    complete_index_order = index_order + sorted(missing_indices)
    complete_column_order = column_order + sorted(missing_columns)
    
    # Reorder and return
    return df.reindex(index=complete_index_order, columns=complete_column_order)

# Define function to process a specific subset and label types
def process_subset(subset_data, label_type='user', exclude_na=True, normalize=True):
    if label_type == 'user':
        main_col = args.main_label_key
        secondary_col = args.secondary_label_key
        main_order = MAIN_LABEL_ORDER
        secondary_order = SECONDARY_LABEL_ORDER
    elif label_type == 'expert':
        main_col = 'main_label_expert'
        secondary_col = 'secondary_label_expert'
        main_order = MAIN_LABEL_EXPERT_ORDER
        secondary_order = SECONDARY_LABEL_EXPERT_ORDER
    
    # Filter out NA_Value if requested
    if exclude_na:
        #subset_data = subset_data[(subset_data[main_col] != 'NA_Value') & 
        #                         (subset_data[secondary_col] != 'NA_Value')]
        subset_data = subset_data[~subset_data[main_col].isin(INVALID_LABELS)]
        subset_data = subset_data[~subset_data[secondary_col].isin(INVALID_LABELS)]
    
    # Count combinations
    cross_counts = pd.crosstab(
        index=subset_data[main_col],
        columns=subset_data[secondary_col],
        normalize='index' if normalize else False  # Normalize by row (main label) instead of total
    )
    
    # Reorder according to user-defined order
    cross_counts = reorder_dataframe(cross_counts, main_order, secondary_order)
    
    return cross_counts

# Function to combine matrices across all subsets
def combine_matrices(matrices, method='sum'):
    # Initialize with the first matrix
    if not matrices:
        return None
    
    # Get all unique indices and columns across all matrices
    all_indices = set()
    all_columns = set()
    
    for matrix in matrices.values():
        all_indices.update(matrix.index)
        all_columns.update(matrix.columns)
    
    # Create a combined DataFrame with zeros
    all_indices = sorted(list(all_indices))
    all_columns = sorted(list(all_columns))
    
    combined = pd.DataFrame(0, index=all_indices, columns=all_columns)
    
    # Fill in values
    for matrix in matrices.values():
        for idx in matrix.index:
            for col in matrix.columns:
                combined.loc[idx, col] += matrix.loc[idx, col]
    
    # For matrices with percentages (float values), we need to handle them differently
    # Since we now normalize by row, we can't simply sum percentages across subsets
    # Instead, this function should now be used only for count matrices
    # The percentage combination will be handled by first combining counts, then normalizing
    if method == 'average' and all(isinstance(matrices[key].iloc[0, 0], float) for key in matrices if len(matrices[key]) > 0):
        combined = combined / len(matrices)
    
    return combined

# Process data for all subsets
def process_all_data():
    # Process each subset for user and expert labels
    user_matrices = {}
    expert_matrices = {}
    user_count_matrices = {}
    expert_count_matrices = {}

    for subset in subset_numbers:
        subset_data = df_filtered[df_filtered['subset_no'] == subset]
        
        # Process user labels (percentages)
        user_matrices[subset] = process_subset(subset_data, label_type='user', normalize=True)
        
        # Process user labels (counts)
        user_count_matrices[subset] = process_subset(subset_data, label_type='user', normalize=False)
        
        # Process expert labels if requested
        if args.include_expert:
            expert_matrices[subset] = process_subset(subset_data, label_type='expert', normalize=True)
            expert_count_matrices[subset] = process_subset(subset_data, label_type='expert', normalize=False)
    
    return user_matrices, user_count_matrices, expert_matrices, expert_count_matrices

# Function to plot individual subset matrices
def plot_individual_subsets(user_matrices, expert_matrices=None):
    print("Creating individual subset visualizations...")
    num_subsets = len(subset_numbers)
    
    # Calculate grid dimensions - we want a 2-row layout
    num_cols = 5  # Fixed at 5 columns as per requirements
    num_rows = 2  # Fixed at 2 rows as per requirements
    
    # Calculate overall figure size based on individual plot size
    fig_width = num_cols * args.individual_fig_width
    if args.individual_colorbars:
        # No need for extra space for colorbar column
        fig_height = num_rows * args.individual_fig_height
    else:
        # Add a little extra height to accommodate shared colorbar label
        fig_height = num_rows * args.individual_fig_height + 0.5

    # Find the global min and max for consistent color scaling
    vmin = min(mat.min().min() for mat in user_matrices.values() if not mat.empty)
    vmax = max(mat.max().max() for mat in user_matrices.values() if not mat.empty)

    if args.individual_colorbars:
        # Create figure with individual colorbars
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height))
        axes = axes.flatten()  # Flatten to make indexing easier
        
        # Plot each subset with its own colorbar
        for i, subset in enumerate(subset_numbers):
            if i < len(axes):
                ax = axes[i]
                sns.heatmap(user_matrices[subset], annot=True, fmt='.1%', cmap='YlGnBu',
                           ax=ax, cbar=True, vmin=vmin, vmax=vmax, square=True,
                           cbar_kws={'shrink': 0.7})  # Make colorbar slightly smaller
                ax.set_title(f'Subset {subset} - User Labels', fontsize=args.title_fontsize)
                ax.set_xlabel('Secondary Label', fontsize=args.label_fontsize)
                ax.set_ylabel('Main Label', fontsize=args.label_fontsize)
                # Set font size of annotations
                for text in ax.texts:
                    text.set_fontsize(args.annotation_fontsize)
    else:
        # Plot user labels with shared colorbar
        fig = plt.figure(figsize=(fig_width, fig_height))
        # Create gridspec with extra space at the bottom for colorbar
        gs = fig.add_gridspec(num_rows + 1, num_cols, 
                            height_ratios=[1]*num_rows + [0.1])
        
        # Create axes for the matrices
        axes = []
        for i in range(num_rows):
            for j in range(num_cols):
                axes.append(fig.add_subplot(gs[i, j]))
        
        # Create a separate axis for the colorbar at the bottom spanning all columns
        cbar_ax = fig.add_subplot(gs[-1, :])
        
        # Plot each subset without individual colorbars
        for i, subset in enumerate(subset_numbers):
            if i < len(axes):
                ax = axes[i]
                sns.heatmap(user_matrices[subset], annot=True, fmt='.1%', cmap='YlGnBu', 
                           ax=ax, cbar=False, vmin=vmin, vmax=vmax, square=True)
                ax.set_title(f'Subset {subset} - User Labels', fontsize=args.title_fontsize)
                ax.set_xlabel('Secondary Label', fontsize=args.label_fontsize)
                ax.set_ylabel('Main Label', fontsize=args.label_fontsize)
                # Set font size of annotations
                for text in ax.texts:
                    text.set_fontsize(args.annotation_fontsize)
        
        # Add a single horizontal colorbar at the bottom
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap='YlGnBu', norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Percentage', fontsize=args.label_fontsize)

    plt.tight_layout()
    # Save as PNG
    plt.savefig(f'{args.output_dir}/{args.prefix}_user_labels_by_subset.png', dpi=300, bbox_inches='tight')
    # Also save as PDF
    plt.savefig(f'{args.output_dir}/{args.prefix}_user_labels_by_subset.pdf', bbox_inches='tight')
    plt.close()

    # Plot expert labels if requested
    if args.include_expert and expert_matrices:
        # Find the global min and max for consistent color scaling
        vmin = min(mat.min().min() for mat in expert_matrices.values() if not mat.empty)
        vmax = max(mat.max().max() for mat in expert_matrices.values() if not mat.empty)
        
        if args.individual_colorbars:
            # Create figure with individual colorbars
            fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height))
            axes = axes.flatten()  # Flatten to make indexing easier
            
            # Plot each subset with its own colorbar
            for i, subset in enumerate(subset_numbers):
                if i < len(axes):
                    ax = axes[i]
                    sns.heatmap(expert_matrices[subset], annot=True, fmt='.1%', cmap='YlGnBu',
                               ax=ax, cbar=True, vmin=vmin, vmax=vmax, square=True,
                               cbar_kws={'shrink': 0.7})  # Make colorbar slightly smaller
                    ax.set_title(f'Subset {subset} - Expert Labels', fontsize=args.title_fontsize)
                    ax.set_xlabel('Secondary Label', fontsize=args.label_fontsize)
                    ax.set_ylabel('Main Label', fontsize=args.label_fontsize)
                    # Set font size of annotations
                    for text in ax.texts:
                        text.set_fontsize(args.annotation_fontsize)
        else:
            # Plot expert labels with shared colorbar
            fig = plt.figure(figsize=(fig_width, fig_height))
            # Create gridspec with extra space at the bottom for colorbar
            gs = fig.add_gridspec(num_rows + 1, num_cols, 
                                height_ratios=[1]*num_rows + [0.1])
            
            # Create axes for the matrices
            axes = []
            for i in range(num_rows):
                for j in range(num_cols):
                    axes.append(fig.add_subplot(gs[i, j]))
            
            # Create a separate axis for the colorbar at the bottom spanning all columns
            cbar_ax = fig.add_subplot(gs[-1, :])
            
            # Plot each subset without individual colorbars
            for i, subset in enumerate(subset_numbers):
                if i < len(axes):
                    ax = axes[i]
                    sns.heatmap(expert_matrices[subset], annot=True, fmt='.1%', cmap='YlGnBu', 
                               ax=ax, cbar=False, vmin=vmin, vmax=vmax, square=True)
                    ax.set_title(f'Subset {subset} - Expert Labels', fontsize=args.title_fontsize)
                    ax.set_xlabel('Secondary Label', fontsize=args.label_fontsize)
                    ax.set_ylabel('Main Label', fontsize=args.label_fontsize)
                    # Set font size of annotations
                    for text in ax.texts:
                        text.set_fontsize(args.annotation_fontsize)
            
            # Add a single horizontal colorbar at the bottom
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            sm = plt.cm.ScalarMappable(cmap='YlGnBu', norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
            cbar.set_label('Percentage', fontsize=args.label_fontsize)
        
        plt.tight_layout()
        # Save as PNG
        plt.savefig(f'{args.output_dir}/{args.prefix}_expert_labels_by_subset.png', dpi=300, bbox_inches='tight')
        # Also save as PDF
        plt.savefig(f'{args.output_dir}/{args.prefix}_expert_labels_by_subset.pdf', bbox_inches='tight')
        plt.close()

# Function to plot row sums
def plot_row_sums(matrix, ax, is_percentage=False, fontsize=10, norm=None, cmap='YlGnBu', title_pad=None, count_matrix=None):
    """
    Plot row sums as a bar chart
    
    Args:
        matrix: The matrix to calculate row sums from
        ax: The axis to plot on
        is_percentage: Whether the matrix contains percentages
        fontsize: Font size for annotations
        norm: Normalization object for color mapping
        cmap: Colormap to use for bars
        title_pad: Padding for the title
        count_matrix: Count matrix to use for calculating absolute counts and percentages (for row-normalized percentage matrices)
    """
    # Use count matrix for calculations if provided (for row-normalized percentage matrices)
    if count_matrix is not None:
        # For row-normalized percentage matrices, use count matrix for bar heights and percentages
        row_sums = count_matrix.sum(axis=1)
        total_sum = count_matrix.sum().sum()
        percentages = row_sums / total_sum * 100
    else:
        # For count matrices or when no count matrix provided
        row_sums = matrix.sum(axis=1)
        total_sum = row_sums.sum()
        percentages = row_sums / total_sum * 100
    
    # Create horizontal bar chart with the same y-positions as the matrix
    num_rows = len(row_sums)
    y_positions = np.arange(num_rows)[::-1]  # Reverse the order to match matrix
    
    # Reverse row_sums and percentages to match the y_positions order
    #row_sums = row_sums.iloc[::-1]
    #percentages = percentages.iloc[::-1]
    
    # Create color array based on values
    if norm is not None:
        if is_percentage:
            # For percentage matrices, use percentage values for color mapping
            # Convert percentages from 0-100 range to 0-1 range to match matrix values
            percentage_values = percentages / 100.0
            colors = plt.colormaps.get_cmap(cmap)(norm(percentage_values))
        else:
            # For count matrices, use absolute count values for color mapping
            colors = plt.colormaps.get_cmap(cmap)(norm(row_sums))
    else:
        colors = 'lightgray'
    
    # Calculate bar height to match matrix cell height
    bar_height = args.row_sum_bar_height * (1.0 / args.row_sum_height_ratio)
    
    # Plot bars
    bars = ax.barh(y_positions, row_sums, color=colors, height=bar_height)
    
    # Add value annotations consistently on the left side
    for i, (count, pct) in enumerate(zip(row_sums, percentages)):
        # Format text based on value size - always show count and percentage
        if pct < 0.1:
            text = f'{int(count)} ({pct:.2f}%)'
        else:
            text = f'{int(count)} ({pct:.1f}%)'
            
        # Place all labels on the left side with consistent spacing
        ax.text(-max(row_sums) * 0.02, y_positions[i], text,
                va='center', fontsize=fontsize, ha='right')
    
    # Set y-axis limits to match the matrix height ratio
    y_range = num_rows / args.row_sum_height_ratio
    y_center = (num_rows - 1) / 2
    y_min = y_center - y_range/2
    y_max = y_center + y_range/2
    ax.set_ylim(y_min - 0.5, y_max + 0.5)
    
    # Adjust x-axis limit to accommodate the left-side text
    ax.set_xlim(-max(row_sums) * 0.25, max(row_sums) * 1.05)
    
    # Remove spines and ticks
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(left=False, bottom=False)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Set title with specified padding
    if title_pad is not None:
        ax.set_title('Main Label Sums', fontsize=args.title_fontsize, pad=title_pad)
    else:
        ax.set_title('Main Label Sums', fontsize=args.title_fontsize)
    
    return ax

# ============================  New: column-sum bar (top)  ============================
def plot_column_sums(display_matrix, ax, is_percentage=False, fontsize=10, norm=None, cmap='YlGnBu', title_pad=None, count_matrix=None):
    """Plot column (class) totals as vertical bars that align with the heat-map columns.

    Args:
        display_matrix: The matrix that is actually drawn (already transposed so that columns are main labels).
        ax: Matplotlib axis to draw on.
        is_percentage: Whether *display_matrix* contains percentages.
        fontsize: Annotation font size.
        norm: Shared Normalize object derived from heat-map values – ensures consistent colours.
        cmap: Colormap to use for the bars.
        title_pad: Extra padding for the title.
        count_matrix: Count matrix that corresponds to *display_matrix*. Required when *is_percentage* is True so that absolute numbers can be recovered.
    """

    category_order = list(display_matrix.columns)

    # Determine absolute counts per category.
    if count_matrix is not None:
        # Recover counts using the original orientation (rows == main labels).
        col_sums = count_matrix.sum(axis=1).reindex(category_order)
        total_sum = count_matrix.sum().sum()
    else:
        # display_matrix already contains counts.
        col_sums = display_matrix.sum(axis=0)
        total_sum = col_sums.sum()

    percentages = col_sums / total_sum * 100

    x_pos = np.arange(len(category_order))

    # Colour bars with same colormap as heat-map for coherence.
    if norm is not None:
        if is_percentage:
            colour_values = (percentages / 100.0).values
        else:
            colour_values = col_sums.values
        colours = plt.colormaps.get_cmap(cmap)(norm(colour_values))
    else:
        colours = 'lightgray'

    bars = ax.bar(x_pos, col_sums.values, color=colours, width=0.8)

    # Annotations – always show count & percentage above each bar.
    for i, (cnt, pct) in enumerate(zip(col_sums, percentages)):
        if pct < 0.1:
            text = f'{int(cnt)}\n({pct:.2f}%)'
        else:
            text = f'{int(cnt)}\n({pct:.1f}%)'
        ax.text(i, cnt, text, ha='center', va='bottom', fontsize=fontsize)

    ax.set_xlim(-0.5, len(category_order) - 0.5)
    ax.set_xticks(x_pos)
    apply_slanted_category_ticks(
        ax,
        [display_name(c) for c in category_order],
        fontsize=args.tick_label_fontsize,
    )

    # Remove unneeded spines/ticks.
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.tick_params(axis='y', labelsize=fontsize)
    ax.yaxis.set_major_formatter(COMPACT_COUNT_FORMATTER)

    # Title
    if title_pad is not None:
        ax.set_title('Main Label Totals', fontsize=args.title_fontsize, pad=title_pad)
    else:
        ax.set_title('Main Label Totals', fontsize=args.title_fontsize)

    return ax

# Function to plot combined matrices
def plot_combined_matrices(user_matrices, user_count_matrices, expert_matrices=None, expert_count_matrices=None):
    print("Creating combined visualizations...")
    
    # Create combined count matrices first
    user_count_sum = combine_matrices(user_count_matrices, 'sum')
    
    # Create combined percentage matrices from count matrices (normalize by row)
    user_pct_sum = user_count_sum.div(user_count_sum.sum(axis=1), axis=0)
    
    # Reorder the combined matrices according to user-defined order
    user_pct_sum = reorder_dataframe(user_pct_sum, MAIN_LABEL_ORDER, SECONDARY_LABEL_ORDER)
    user_count_sum = reorder_dataframe(user_count_sum, MAIN_LABEL_ORDER, SECONDARY_LABEL_ORDER)
    
    if args.include_expert and expert_matrices and expert_count_matrices:
        # Create combined matrices for expert data
        expert_count_sum = combine_matrices(expert_count_matrices, 'sum')
        expert_pct_sum = expert_count_sum.div(expert_count_sum.sum(axis=1), axis=0)
        
        # Reorder the combined matrices according to user-defined order
        expert_pct_sum = reorder_dataframe(expert_pct_sum, MAIN_LABEL_EXPERT_ORDER, SECONDARY_LABEL_EXPERT_ORDER)
        expert_count_sum = reorder_dataframe(expert_count_sum, MAIN_LABEL_EXPERT_ORDER, SECONDARY_LABEL_EXPERT_ORDER)
    else:
        expert_pct_sum = None
        expert_count_sum = None
    
    # Create plots based on user options
    if args.plot_counts:
        plot_matrix_with_sums('user', 'count', user_count_sum, user_pct_sum, expert_count_sum, expert_pct_sum)
        if args.include_expert and expert_matrices:
            plot_matrix_with_sums('expert', 'count', user_count_sum, user_pct_sum, expert_count_sum, expert_pct_sum)
            
    if args.plot_percentages:
        plot_matrix_with_sums('user', 'pct', user_count_sum, user_pct_sum, expert_count_sum, expert_pct_sum)
        if args.include_expert and expert_matrices:
            plot_matrix_with_sums('expert', 'pct', user_count_sum, user_pct_sum, expert_count_sum, expert_pct_sum)

def create_component_plot(plot_func, width, height, dpi=300, height_ratio=1.0):
    """Create a single plot component and return it as a PIL Image
    
    Args:
        plot_func: Function to create the plot
        width: Width in inches
        height: Height in inches
        dpi: Resolution in dots per inch
        height_ratio: Ratio of plot height to figure height (default: 1.0)
    """
    # Create a new figure with specified size
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    
    # Calculate the position and size of the subplot
    # [left, bottom, width, height]
    left = 0.1  # 10% margin on left
    right = 0.9  # 10% margin on right
    plot_width = right - left
    
    if height_ratio < 1.0:
        # Calculate the position of the subplot
        plot_height = height_ratio
        bottom = 0.1  # 10% margin on bottom
        ax = fig.add_axes([left, bottom, plot_width, plot_height])
    else:
        # For full-height plots
        ax = fig.add_axes([left, 0.1, plot_width, 0.8])
    
    # Call the plotting function
    plot_func(ax)
    
    # Save the plot to a buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    
    # Convert buffer to PIL Image
    buf.seek(0)
    return Image.open(buf)

def reflow_image_content(image, vertical_spacing, min_whitespace_height=3):
    """
    Reflow image content by removing excessive whitespace and adding controlled spacing.
    
    Args:
        image: PIL Image to process
        vertical_spacing: Number of pixels to insert between content regions
        min_whitespace_height: Minimum height of white space regions to remove (default: 3)
                             Smaller white spaces like character gaps will be preserved
    
    Returns:
        PIL Image with reflowed content
    """
    if vertical_spacing <= 0:
        return image
        
    # Convert to numpy array for easier processing
    img_array = np.array(image)
    
    # Convert to grayscale for white space detection
    if len(img_array.shape) == 3:
        # For RGB images, check if all channels are 255
        is_white = np.logical_and.reduce([img_array[..., i] == 255 for i in range(img_array.shape[2])])
    else:
        # For grayscale images
        is_white = (img_array == 255)
    
    # Find non-white rows
    non_white_rows = ~is_white.all(axis=1)
    
    # Find all white space regions (continuous white rows)
    white_regions = []
    start = None
    for i, is_white_row in enumerate(is_white.all(axis=1)):
        if is_white_row and start is None:
            start = i
        elif not is_white_row and start is not None:
            white_regions.append((start, i))
            start = None
    if start is not None:
        white_regions.append((start, len(is_white)))
    
    # Filter white regions: only consider regions above threshold as separators
    significant_white_regions = []
    for start, end in white_regions:
        height = end - start
        if height >= min_whitespace_height:
            significant_white_regions.append((start, end))
    
    # Find content regions by considering only significant white space as separators
    content_regions = []
    last_end = 0
    
    for white_start, white_end in significant_white_regions:
        # Add content region before this significant white space
        if white_start > last_end:
            content_regions.append((last_end, white_start))
        last_end = white_end
    
    # Add final content region if there's content after the last significant white space
    if last_end < len(non_white_rows):
        content_regions.append((last_end, len(non_white_rows)))
    
    # If no significant white regions found, treat entire image as one content region
    if not significant_white_regions and len(non_white_rows) > 0:
        content_regions = [(0, len(non_white_rows))]
    
    if not content_regions:
        return image
    
    # Calculate new image height
    new_height = sum(end - start for start, end in content_regions)  # Content height
    new_height += vertical_spacing * (len(content_regions) + 1)  # Spacing between regions and at top/bottom
    
    # Create new image
    new_image = Image.new('RGB', (image.width, new_height), 'white')
    
    # Paste content regions with spacing
    current_y = vertical_spacing  # Start after top spacing
    for start, end in content_regions:
        region_height = end - start
        region = image.crop((0, start, image.width, end))
        new_image.paste(region, (0, current_y))
        current_y += region_height + vertical_spacing
    
    return new_image

def create_stats_panel(matrix, is_percentage=False, width=None, height=None, dpi=300, total_samples=None, count_matrix=None):
    """
    Create a statistics panel with summary information about the matrix data.
    
    Args:
        matrix: The data matrix to analyze
        is_percentage: Whether the matrix contains percentage values
        width: Width of the panel in pixels
        height: Height of the panel in pixels
        dpi: Resolution in dots per inch
        total_samples: Total number of samples (required for percentage matrices)
        count_matrix: Count matrix to use for calculating statistics based on absolute numbers
    
    Returns:
        PIL Image containing the statistics panel
    """
    # Use count matrix for statistics calculations if provided (for row-normalized percentage matrices)
    stats_matrix = count_matrix if count_matrix is not None else matrix
    
    # Calculate total samples
    if is_percentage:
        if total_samples is None:
            raise ValueError("total_samples must be provided for percentage matrices")
        total_sum = total_samples
    else:
        total_sum = stats_matrix.sum().sum()
    
    # Calculate diagonal sum (where main_label == secondary_label) using stats_matrix
    diagonal_sum = np.diag(stats_matrix).sum()
    diagonal_percentage = (diagonal_sum / total_sum) * 100
    
    # Calculate statistics for specific secondary labels using stats_matrix
    stats = {}
    for category in ['mergers', 'pair_group']:
        if category in stats_matrix.columns:
            # Always use count matrix for accurate statistics
            column_sum = stats_matrix[category].sum()
            stats[category] = {
                'sum': column_sum,
                'percentage': (column_sum / total_sum) * 100
            }
        else:
            stats[category] = {'sum': 0, 'percentage': 0}
    
    # Create figure for stats
    fig = plt.figure(figsize=(width/dpi, height/dpi), dpi=dpi)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    
    # Prepare text content
    text_content = [
        "Statistics Summary",
        "─" * 20,
    ]
    
    # Add total samples
    text_content.append(f"Total samples: {int(total_sum):,}")
    
    # Add diagonal statistics
    text_content.append(f"Main = Secondary: {int(diagonal_sum):,} ({diagonal_percentage:.1f}%)")
    
    # Add statistics for specific secondary labels
    for category in ['mergers', 'pair_group']:
        text_content.append(
            f"Secondary = {category}: {int(stats[category]['sum']):,} ({stats[category]['percentage']:.1f}%)"
        )
    
    # Remove axis elements
    ax.axis('off')
    
    # Add text
    ax.text(0.02, 0.98, '\n'.join(text_content),
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace')
    
    # Save to buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=dpi)
    plt.close(fig)
    
    # Convert to PIL Image
    buf.seek(0)
    return Image.open(buf)

# -------------------- Label Display Mapping --------------------
def _load_label_name_map(arg_str):
    """Parse the --label_name_map argument into a dict."""
    if not arg_str:
        return {}
    if os.path.isfile(arg_str):
        with open(arg_str, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except Exception:
                raise ValueError('If a file path is provided to --label_name_map, it must be a valid JSON file.')
    mapping = {}
    for item in arg_str.split(','):
        if '=' in item:
            k, v = item.split('=', 1)
            mapping[k.strip()] = v.strip()
    return mapping

LIST_MAP = {}
if len(MAIN_LABEL_DISPLAY_NAMES) == len(MAIN_LABEL_ORDER):
    LIST_MAP = {orig: disp for orig, disp in zip(MAIN_LABEL_ORDER, MAIN_LABEL_DISPLAY_NAMES)}

# CLI mapping overrides list mapping if keys overlap
CLI_MAP = _load_label_name_map(args.label_name_map)

LABEL_DISPLAY_MAP = {**LIST_MAP, **CLI_MAP}

def display_name(category):
    """Return the display-friendly name for a category, with '_' replaced by line breaks."""
    name = LABEL_DISPLAY_MAP.get(category, category)
    return name.replace('_', '\n').title()


def format_compact_count(value, _pos=None):
    """Format large integers compactly (e.g. 10000 -> '10k')."""
    if value is None or not np.isfinite(value):
        return ''
    sign = '-' if value < 0 else ''
    abs_val = abs(float(value))

    def _trim(num, suffix):
        text = f'{num:.1f}'.rstrip('0').rstrip('.')
        return f'{sign}{text}{suffix}'

    if abs_val >= 1e6:
        return _trim(abs_val / 1e6, 'M')
    if abs_val >= 1000:
        return _trim(abs_val / 1000.0, 'k')
    if abs(abs_val - round(abs_val)) < 1e-6:
        return f'{sign}{int(round(abs_val))}'
    return f'{sign}{abs_val:g}'


COMPACT_COUNT_FORMATTER = FuncFormatter(format_compact_count)


def apply_slanted_category_ticks(ax, labels, fontsize):
    """Set category tick labels on the x-axis with diagonal orientation."""
    ax.set_xticklabels(
        labels,
        fontsize=fontsize,
        rotation=args.category_tick_rotation,
        ha='right',
        rotation_mode='anchor',
    )

# ===================== Horizontal Trim Utility =====================
def trim_horizontal_whitespace(pil_img, white_thresh=250):
    """Trim continuous white columns from left and right edges.

    Returns:
        trimmed_img (PIL.Image), left_pad (int), right_pad (int)
    """
    img = pil_img.convert('RGB')
    arr = np.array(img)
    # Determine white columns
    white_mask = (arr[:, :, 0] >= white_thresh) & (arr[:, :, 1] >= white_thresh) & (arr[:, :, 2] >= white_thresh)
    col_white = white_mask.all(axis=0)

    # Left pad
    left_pad = 0
    for i in range(len(col_white)):
        if col_white[i]:
            left_pad += 1
        else:
            break
    # Right pad
    right_pad = 0
    for i in range(len(col_white) - 1, -1, -1):
        if col_white[i]:
            right_pad += 1
        else:
            break

    # Crop
    cropped = img.crop((left_pad, 0, img.width - right_pad, img.height)) if (left_pad + right_pad) < img.width else img.copy()
    return cropped, left_pad, right_pad

# ===================== New combine_plots function =====================
def _prepare_component(img, total_width, override_left=None, override_right=None):
    """Trim horizontal whitespace, apply optional custom paddings, then scale inner region."""
    trimmed, auto_left, auto_right = trim_horizontal_whitespace(img)

    l_pad = auto_left if override_left is None else override_left
    r_pad = auto_right if override_right is None else override_right

    # Ensure non-negative pads
    l_pad = max(0, l_pad)
    r_pad = max(0, r_pad)

    target_inner_w = max(1, total_width - l_pad - r_pad)
    if trimmed.width != target_inner_w:
        scale_h = int(trimmed.height * (target_inner_w / trimmed.width))
        trimmed = trimmed.resize((target_inner_w, scale_h), Image.LANCZOS)
    return trimmed, l_pad, r_pad

def combine_plots(matrix_img, top_bar_img, colorbar_img, output_path, spacing=0.5, dpi=300, total_width=800):
    """Stack *top_bar_img* above *matrix_img* and put *colorbar_img* underneath.

    The resulting figure is narrower (no side bar) which allows larger rendering
    when inserted into manuscripts.
    """
    # Optional vertical whitespace reflow first
    if args.vertical_spacing > 0:
        matrix_img = reflow_image_content(matrix_img, args.vertical_spacing, args.min_whitespace_height)
        top_bar_img = reflow_image_content(top_bar_img, args.vertical_spacing, args.min_whitespace_height)

    # Prepare components (trim + scale)
    top_trimmed, top_lp, top_rp = _prepare_component(top_bar_img, total_width, args.bar_left_pad, args.bar_right_pad)
    matrix_trimmed, mat_lp, mat_rp = _prepare_component(matrix_img, total_width, args.matrix_left_pad, args.matrix_right_pad)
    cbar_trimmed, cb_lp, cb_rp = _prepare_component(colorbar_img, total_width, args.cbar_left_pad, args.cbar_right_pad)

    spacing_px = int(spacing * dpi)

    total_height = top_trimmed.height + spacing_px + matrix_trimmed.height + spacing_px + cbar_trimmed.height

    combined = Image.new('RGB', (total_width, total_height), 'white')

    # Paste components respecting paddings
    y_cursor = 0
    combined.paste(top_trimmed, (top_lp, y_cursor))
    y_cursor += top_trimmed.height + spacing_px

    combined.paste(matrix_trimmed, (mat_lp, y_cursor))
    y_cursor += matrix_trimmed.height + spacing_px

    combined.paste(cbar_trimmed, (cb_lp + args.colorbar_x_offset, y_cursor))

    # Final vertical reflow to eliminate any residual whitespace after concatenation
    combined = reflow_image_content(combined, args.vertical_spacing, args.min_whitespace_height)

    combined.save(output_path, dpi=(dpi, dpi))

    # ------------------- New: split combined image -------------------
    def _split_and_save(img, base_path, whitespace_thresh=args.min_whitespace_height):
        """Split *img* into top (bar) and bottom (matrix+colourbar) parts.

        The split location is determined automatically by finding the first
        significant horizontal whitespace band (\u2265 *whitespace_thresh* rows)
        that separates the bar chart from the matrix. The two parts are then
        saved with suffixes ``_bar`` and ``_matrix`` so that
        ``PIL.Image.concatenate([bar, matrix], axis=0)`` reproduces the original
        figure exactly.
        """
        arr = np.array(img)
        # A row is considered white when all pixels are 255 across RGB channels.
        white_row = (arr == 255).all(axis=2)
        full_white = white_row.all(axis=1)

        h = len(full_white)
        gap_len = 0
        split_y = None
        for i in range(h):
            if full_white[i]:
                gap_len += 1
            else:
                if gap_len >= whitespace_thresh and i - gap_len > 0:
                    split_y = i - whitespace_thresh  # first non-white row after the gap
                    break
                gap_len = 0
        # Fallback: if no gap found, split at half height
        if split_y is None:
            split_y = h // 2

        bar_part = img.crop((0, 0, img.width, split_y))
        matrix_part = img.crop((0, split_y, img.width, img.height))

        stem, ext = os.path.splitext(base_path)
        if args.bar_stem and args.matrix_stem:
            bar_path = os.path.join(args.output_dir, f"{args.bar_stem}{ext}")
            matrix_path = os.path.join(args.output_dir, f"{args.matrix_stem}{ext}")
        else:
            bar_path = f"{stem}_bar{ext}"
            matrix_path = f"{stem}_matrix{ext}"
        bar_part.save(bar_path, dpi=(dpi, dpi))
        matrix_part.save(matrix_path, dpi=(dpi, dpi))

    # Call the splitter to output additional images.
    _split_and_save(combined, output_path)

    return combined

def plot_matrix_with_sums(source, plot_type, user_count_sum, user_pct_sum, expert_count_sum, expert_pct_sum):
    """Create separate components and combine them using PIL"""
    if source == 'user' and plot_type == 'count':
        matrix = user_count_sum
        count_matrix = None  # For count matrices, no separate count matrix needed
        title = 'Labeler Labels - Counts'
        fmt = 'd'
        is_percentage = False
        total_samples = None  # Not needed for count matrix
    elif source == 'user' and plot_type == 'pct':
        matrix = user_pct_sum
        count_matrix = user_count_sum  # Pass count matrix for correct statistics calculation
        title = 'Labeler Labels - Percentages'
        fmt = '.1%'
        is_percentage = True
        total_samples = user_count_sum.sum().sum()  # Get total samples from count matrix
    elif source == 'expert' and plot_type == 'count':
        matrix = expert_count_sum
        count_matrix = None  # For count matrices, no separate count matrix needed
        title = 'Expert Labels - Counts'
        fmt = 'd'
        is_percentage = False
        total_samples = None  # Not needed for count matrix
    else:  # expert and pct
        matrix = expert_pct_sum
        count_matrix = expert_count_sum  # Pass count matrix for correct statistics calculation
        title = 'Expert Labels - Percentages'
        fmt = '.1%'
        is_percentage = True
        total_samples = expert_count_sum.sum().sum()  # Get total samples from count matrix

    # Transpose for new orientation: columns become main labels.
    display_matrix = matrix.T

    # Normalisation based on display matrix.
    norm = plt.Normalize(vmin=display_matrix.min().min(), vmax=display_matrix.max().max())
    
    # Create matrix plot
    def plot_matrix(ax):
        sns.heatmap(display_matrix, annot=True, fmt=fmt, cmap='YlGnBu',
                    ax=ax, square=True, cbar=False)
        ax.set_title(title, fontsize=args.title_fontsize, pad=args.matrix_title_pad)
        ax.set_xlabel('Main Label', fontsize=args.label_fontsize)
        ax.set_ylabel('Secondary Label', fontsize=args.label_fontsize)

        # Slanted category names on x-axis; keep y-axis horizontal for readability.
        apply_slanted_category_ticks(
            ax,
            [display_name(lbl) for lbl in display_matrix.columns],
            fontsize=args.tick_label_fontsize,
        )
        ax.set_yticklabels(
            [display_name(lbl) for lbl in display_matrix.index],
            fontsize=args.tick_label_fontsize,
            rotation=0,
        )

        for text in ax.texts:
            text.set_fontsize(args.annotation_fontsize)
    
    # Create row sum plot
    # change sum plot fontsize here
    def plot_sums(ax):
        plot_column_sums(display_matrix, ax, is_percentage=is_percentage,
                         fontsize=args.annotation_fontsize + 4, norm=norm,
                         title_pad=args.row_sum_title_pad, count_matrix=count_matrix)
    
    # Create colorbar plot
    def plot_cbar(ax):
        sm = plt.cm.ScalarMappable(cmap='YlGnBu', norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=ax, orientation='horizontal', label='Value')
        cbar.ax.tick_params(labelsize=args.annotation_fontsize)
        if not is_percentage:
            cbar.ax.xaxis.set_major_formatter(COMPACT_COUNT_FORMATTER)
        cbar.ax.set_xlabel('Value', fontsize=args.label_fontsize)
        ax.set_box_aspect(args.colorbar_height_scale)
    
    # Generate component images
    matrix_img = create_component_plot(
        plot_matrix,
        args.matrix_width,
        args.matrix_height,
        args.dpi,
        height_ratio=1.0  # Matrix should use full height
    )
    
    row_sum_img = create_component_plot(
        plot_sums,
        args.matrix_width,
        args.column_sum_height,
        args.dpi,
        height_ratio=1.0
    )
    
    colorbar_img = create_component_plot(
        plot_cbar,
        args.colorbar_width,
        args.colorbar_height,
        args.dpi
    )
    
    # Combine images
    output_path = f'{args.output_dir}/{args.prefix}_{source}_{plot_type}_matrix.png'
    combine_plots(matrix_img, row_sum_img, colorbar_img, output_path, args.spacing, args.dpi, args.output_width)
    
    # Also save as PDF
    pdf_path = output_path.replace('.png', '.pdf')
    combine_plots(matrix_img, row_sum_img, colorbar_img, pdf_path, args.spacing, args.dpi, args.output_width)

# Main execution
if __name__ == "__main__":
    # Process all data
    user_matrices, user_count_matrices, expert_matrices, expert_count_matrices = process_all_data()
    
    # Create visualizations based on user options
    if args.plot_individual:
        plot_individual_subsets(user_matrices, expert_matrices if args.include_expert else None)
    
    if args.plot_combined:
        plot_combined_matrices(
            user_matrices, 
            user_count_matrices,
            expert_matrices if args.include_expert else None,
            expert_count_matrices if args.include_expert else None
        )
    
    print(f"Analysis complete. Visualizations saved to the {args.output_dir} directory.")
    print("Available options:")
    print("  --include_expert: Include expert label visualizations")
    print("  --plot_individual: Plot individual subset visualizations")
    print("  --plot_combined: Plot combined matrix visualizations")
    print("  --plot_counts: Plot count matrices")
    print("  --plot_percentages: Plot percentage matrices")
    print("  --horizontal_layout: Use horizontal layout for two plots (default is vertical)")
    print("  --individual_fig_width, --individual_fig_height: Control size of individual plots")
    print("  --combined_fig_width, --combined_fig_height: Control size of combined plots")
    print("  --annotation_fontsize, --title_fontsize, --label_fontsize: Control text sizes")
    print("  --individual_colorbars: Use individual colorbars for each heatmap")
    print("  --show_row_sums: Show row sums (total counts and percentages) next to the matrix in combined plots")
    print("  --row_sum_bar_height: Height of bars in row sum plot (default: 0.8)")
    print("  --colorbar_height_scale: Scale factor for colorbar height (default: 0.02)")
    print("  --row_sum_height_ratio: Height ratio of row sum plot relative to matrix height (default: 0.9)")
    print("  --matrix_width, --matrix_height: Control size of matrix plots")
    print("  --row_sum_width, --colorbar_height: Control size of row sum and colorbar plots")
    print("  --colorbar_width, --spacing: Control size and spacing of colorbars")
    print("  --dpi: DPI for the output image")
    print("  --matrix_title_pad: Padding for matrix title")
    print("  --row_sum_title_pad: Padding for row sum title")
    print("  --vertical_spacing: Vertical spacing between content regions in pixels (default: 0, 0 means no content reflow)")
    print("  --min_whitespace_height: Minimum height of white space regions to remove in pixels (default: 3, smaller white spaces like character gaps will be preserved)")
    print("  --colorbar_x_offset: X offset for colorbar (default: 0)")
    print("  --stats_x_offset: X offset for stats panel (default: 0)")
    print("  --stats_y_offset: Y offset for stats panel (default: 0)")
    print("  --label_name_map: Mapping of original category names to display names")
    print("  --output_width: Final figure width in pixels when combining components (default: 800)")
    print("  --bar_left_pad / --bar_right_pad: Override paddings for top bar chart")
    print("  --matrix_left_pad / --matrix_right_pad: Override paddings for heat-map")
    print("  --cbar_left_pad / --cbar_right_pad: Override paddings for color bar")