import argparse
import gc
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

# Sibling utils/ keeps this figure script self-contained when copied elsewhere.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from utils.external_legend import create_single_panel_figure_with_external_legend

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.labelsize'] = 18
matplotlib.rcParams['axes.titlesize'] = 20
matplotlib.rcParams['xtick.labelsize'] = 16
matplotlib.rcParams['ytick.labelsize'] = 16
matplotlib.rcParams['legend.fontsize'] = 14
matplotlib.rcParams['figure.dpi'] = 300
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['savefig.bbox'] = 'tight'

output_dir = "output"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

parser = argparse.ArgumentParser(
    description='Accuracy trend analysis with uncertainty (global or per-class sampling).'
)
parser.add_argument(
    '--per-class',
    action='store_true',
    help='Use per-class score normalization and per-class top-n%% sampling.',
)
args = parser.parse_args()
per_class = args.per_class

# Configuration
catalog_path = "data/labeled_catalog.csv"
original_label_column = 'main_label'
score_type = 'combined_score'
calibrated_label_column = f'{score_type}_main_label'
truth_column = 'main_label_expert'

# Sampling parameters
threshold_method = 'desired_sample_percentage'  # Options: 'threshold' or 'desired_sample_percentage'

# List of desired sample percentage values (the percentage of samples we want to keep above threshold)
# These will be used to find the corresponding threshold values where sample_percentage = desired_value
desired_sample_percentages = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]

# New feature: Single class analysis
single_class_mode = False  # Set to True to enable single class analysis
target_class = None  # e.g., 'GALAXY', 'STAR', etc. Only used when single_class_mode = True

# New feature: Pre-threshold filtering for accuracy analysis
# Set pre_thresholds to filter samples before calculating accuracy curves
# Each pre_threshold will generate one accuracy curve
# Set to None or empty list to disable
pre_thresholds = [0, 0.1, 0.3]  # Example: [0, 0.1, 0.3] means 3 curves will be plotted
# Note: When normalize_scores=True, pre_thresholds should be values between 0 and 1
# since scores are normalized to [0, 1] range (e.g., [0.1, 0.5, 0.8])

# New feature: Score normalization
# Set normalize_scores = True to enable score normalization before applying thresholds
# Normalization formula: S = (s - x) / (s_max - x), where x is the zero point
normalize_scores = True  # Set to True to enable score normalization
normalization_zero_point = 1  # Zero point x in the normalization formula (default = 1)

# New feature: Uncertainty estimation through subsampling
# Method 1: Divide dataset into k non-overlapping folds and compute accuracy for each fold
# Method 2: Perform m random samplings, each sampling n% of the dataset
sampling_method = 'folds'  # Options: 'folds' or 'bootstrap'
num_folds = 5  # For 'folds' method: number of non-overlapping folds
num_bootstrap = 10  # For 'bootstrap' method: number of bootstrap samples
bootstrap_sample_percentage = 80  # For 'bootstrap' method: percentage of data to sample each time

# Stratified sampling option
use_stratified_sampling = False  # Whether to use stratified sampling (by class labels)

threshold_range = []  # Used only when threshold_method == 'threshold'

legend_fontsize = 18
legend_ncol = 2
legend_height_scale = 1.0

print("Loading data with memory optimization" + (" (per-class variant)..." if per_class else "..."))
if normalize_scores:
    if per_class:
        print(f"Per-class score normalization enabled with zero point = {normalization_zero_point}")
    else:
        print(f"Score normalization enabled with zero point = {normalization_zero_point}")
sampling_method_desc = f"{num_folds}-fold cross-validation" if sampling_method == 'folds' else f"{num_bootstrap} bootstrap samples ({bootstrap_sample_percentage}% each)"
stratified_desc = " with stratified sampling" if use_stratified_sampling else ""
print(f"Uncertainty estimation: {sampling_method_desc}{stratified_desc}")

# Define columns we need to read
required_columns = [
    original_label_column, calibrated_label_column, truth_column
]

# Add score columns for all possible classes
possible_classes = ['barred_spirals', 'edge_on_no_bulge', 'edge_on_with_bulge',
                   'irregular', 'poor_quality', 'smooth', 'unbarred_spirals']
for cls in possible_classes:
    score_col = f'mapped_{cls}_{score_type}'
    required_columns.append(score_col)

print(f"Reading {len(required_columns)} columns: {required_columns[:5]}...")

try:
    catalog_df = pd.read_csv(catalog_path, usecols=required_columns)
    print(f"Data loaded successfully. Shape: {catalog_df.shape}")
    print(f"Memory usage: {catalog_df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

    if normalize_scores and not per_class:
        print(f"Applying score normalization with zero point = {normalization_zero_point}")

        # First, find the global maximum across all score columns
        global_max = 0
        score_columns = []
        for col in required_columns:
            if col.startswith('mapped_') and col.endswith('_score'):
                score_columns.append(col)
                col_max = catalog_df[col].max()
                if col_max > global_max:
                    global_max = col_max

        print(f"  Global maximum across all score columns: {global_max:.3f}")

        # Then apply normalization using the global maximum
        for col in score_columns:
            if global_max > normalization_zero_point:
                catalog_df[col] = (catalog_df[col] - normalization_zero_point) / (global_max - normalization_zero_point)
                col_max = catalog_df[col].max()
                print(f"  Normalized {col}: max = {global_max:.3f} -> {col_max:.3f}")
            else:
                print(f"  Warning: Global max value ({global_max}) <= zero point ({normalization_zero_point}), skipping normalization for {col}")

except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Force garbage collection
gc.collect()

try:
    original_labels = catalog_df[original_label_column].values
    calibrated_labels = catalog_df[calibrated_label_column].values
    truth_labels = catalog_df[truth_column].values
    print("Basic columns extracted successfully")
except Exception as e:
    print(f"Error extracting columns: {e}")
    exit(1)

# Base filter: samples with valid original labels, truth labels, and non-low_confidence calibrated labels
if single_class_mode:
    if target_class is None:
        raise ValueError("target_class must be specified when single_class_mode = True")

    score_column_name = f'mapped_{target_class}_{score_type}'
    if score_column_name not in catalog_df.columns:
        raise ValueError(f"Score column '{score_column_name}' not found in data")

    base_mask = (truth_labels != 'NA_Value') & (~catalog_df[score_column_name].isna())
    base_indices = np.where(base_mask)[0]

    print(f"Single class mode: Analyzing class '{target_class}'")
    unique_calibrated_labels = [target_class]

else:
    base_mask = (original_labels != 'NA_Value') & (truth_labels != 'NA_Value') & (calibrated_labels != 'low_confidence')
    base_indices = np.where(base_mask)[0]

    # Get unique calibrated labels (excluding NA_Value and low_confidence)
    unique_calibrated_labels = np.unique(calibrated_labels[base_indices])
    unique_calibrated_labels = [label for label in unique_calibrated_labels if label not in ['NA_Value', 'low_confidence']]

print(f"Total samples: {len(original_labels)}")
print(f"Base valid samples: {len(base_indices)}")
print(f"Unique calibrated labels: {unique_calibrated_labels}")

if len(base_indices) == 0:
    raise ValueError("No valid samples found with base conditions!")

if normalize_scores and per_class:
    print(f"\nApplying per-class score normalization with zero point = {normalization_zero_point}")
    for label in unique_calibrated_labels:
        score_col = f'mapped_{label}_{score_type}'
        if score_col not in catalog_df.columns:
            print(f"  Warning: Score column '{score_col}' not found, skipping")
            continue

        if single_class_mode:
            label_indices = base_indices
        else:
            label_indices = np.where((calibrated_labels == label) & base_mask)[0]

        if len(label_indices) == 0:
            print(f"  Class '{label}': no valid samples, skipping normalization")
            continue

        class_max = catalog_df[score_col].values[label_indices].max()
        if class_max > normalization_zero_point:
            catalog_df.loc[label_indices, score_col] = (
                (catalog_df.loc[label_indices, score_col] - normalization_zero_point)
                / (class_max - normalization_zero_point)
            )
            norm_max = catalog_df.loc[label_indices, score_col].max()
            print(f"  Class '{label}': class_max = {class_max:.3f} -> normalized max = {norm_max:.3f} ({len(label_indices)} samples)")
        else:
            print(f"  Class '{label}': class_max ({class_max}) <= zero point ({normalization_zero_point}), skipping normalization")

def create_stratified_folds(indices, labels, num_folds):
    """Create stratified folds ensuring class balance across folds."""
    folds = [[] for _ in range(num_folds)]

    # Group indices by class labels
    unique_labels = np.unique(labels)
    label_to_indices = {}
    for label in unique_labels:
        label_to_indices[label] = indices[labels == label]

    # For each class, distribute samples across folds
    for label, label_indices in label_to_indices.items():
        np.random.shuffle(label_indices)  # Shuffle within class

        # Distribute samples of this class across folds
        for i, idx in enumerate(label_indices):
            fold_idx = i % num_folds
            folds[fold_idx].append(idx)

    # Convert to numpy arrays
    folds = [np.array(fold) for fold in folds]
    return folds

def create_stratified_bootstrap(indices, labels, num_samples, num_bootstrap):
    """Create stratified bootstrap samples ensuring class balance."""
    bootstrap_samples = []

    # Group indices by class labels
    unique_labels = np.unique(labels)
    label_to_indices = {}
    for label in unique_labels:
        label_to_indices[label] = indices[labels == label]

    for _ in range(num_bootstrap):
        sample = []

        # For each class, sample proportionally
        for label, label_indices in label_to_indices.items():
            # Sample with replacement from this class
            class_sample_size = max(1, int(len(label_indices) * num_samples / len(indices)))
            sampled_indices = np.random.choice(label_indices, size=class_sample_size, replace=True)
            sample.extend(sampled_indices)

        bootstrap_samples.append(np.array(sample))

    return bootstrap_samples

# Calculate accuracy for each parameter value
param_range = threshold_range if threshold_method == 'threshold' else desired_sample_percentages

# Pre-calculate global thresholds for desired_sample_percentage method (global mode only)
global_thresholds_by_pre_thresh = {}
if threshold_method == 'desired_sample_percentage' and not per_class:
    for pre_thresh in pre_thresholds:
        global_thresholds_by_pre_thresh[pre_thresh] = {}
        for param in param_range:
            all_scores = []
            for label in unique_calibrated_labels:
                score_column_name = f'mapped_{label}_{score_type}'
                if score_column_name not in catalog_df.columns:
                    continue

                if single_class_mode:
                    label_indices = base_indices
                else:
                    label_indices = np.where((calibrated_labels == label) & base_mask)[0]

                if len(label_indices) == 0:
                    continue

                if pre_thresh is not None:
                    label_scores = catalog_df[score_column_name].values[label_indices]
                    pre_mask = label_scores >= pre_thresh
                    filtered_scores = label_scores[pre_mask]
                    all_scores.extend(filtered_scores)
                else:
                    label_scores = catalog_df[score_column_name].values[label_indices]
                    all_scores.extend(label_scores)

            if len(all_scores) > 0:
                global_thresholds_by_pre_thresh[pre_thresh][param] = np.percentile(all_scores, 100 - param)
            else:
                global_thresholds_by_pre_thresh[pre_thresh][param] = param

param_name = 'Threshold' if threshold_method == 'threshold' else 'Desired Sample Percentage (%)'

print(f"\nCalculating accuracy for different {param_name} values...")
print(f"Method: {threshold_method}")
if threshold_method == 'desired_sample_percentage':
    print(f"Desired sample percentages: {param_range}")

# Create sampling indices based on the chosen method
np.random.seed(42)  # For reproducibility

if sampling_method == 'folds':
    if use_stratified_sampling:
        # Stratified k-fold cross-validation
        stratified_labels = calibrated_labels[base_indices] if not single_class_mode else np.full(len(base_indices), target_class)
        sampling_groups = create_stratified_folds(base_indices, stratified_labels, num_folds)
    else:
        # Regular k-fold cross-validation
        fold_indices = np.random.permutation(len(base_indices))
        fold_sizes = np.full(num_folds, len(base_indices) // num_folds, dtype=int)
        fold_sizes[:len(base_indices) % num_folds] += 1  # Distribute remainder

        sampling_groups = []
        start_idx = 0
        for fold_size in fold_sizes:
            end_idx = start_idx + fold_size
            fold_mask = fold_indices[start_idx:end_idx]
            sampling_groups.append(base_indices[fold_mask])
            start_idx = end_idx

    print(f"Created {num_folds} non-overlapping folds with sizes: {[len(group) for group in sampling_groups]}")

elif sampling_method == 'bootstrap':
    if use_stratified_sampling:
        # Stratified bootstrap sampling
        stratified_labels = calibrated_labels[base_indices] if not single_class_mode else np.full(len(base_indices), target_class)
        sample_size = int(len(base_indices) * bootstrap_sample_percentage / 100)
        sampling_groups = create_stratified_bootstrap(base_indices, stratified_labels, sample_size, num_bootstrap)
    else:
        # Regular bootstrap sampling
        sampling_groups = []
        sample_size = int(len(base_indices) * bootstrap_sample_percentage / 100)

        for i in range(num_bootstrap):
            # Sample with replacement
            sampled_indices = np.random.choice(base_indices, size=sample_size, replace=True)
            sampling_groups.append(sampled_indices)

    print(f"Created {num_bootstrap} bootstrap samples, each with average size: {np.mean([len(group) for group in sampling_groups]):.0f}")

else:
    raise ValueError("Invalid sampling_method. Choose 'folds' or 'bootstrap'")

# Calculate accuracy for each sampling group
results_by_pre_threshold = {}

for pre_thresh in pre_thresholds:
    print(f"\n--- Processing pre_threshold = {pre_thresh} ---")

    # Store results for each parameter across all sampling groups
    param_results = {}

    for param in param_range:
        group_accuracies = []

        for group_idx, group_indices in enumerate(sampling_groups):
            try:
                global_thresh = None
                if threshold_method == 'desired_sample_percentage' and not per_class:
                    global_thresh = global_thresholds_by_pre_thresh[pre_thresh].get(param, param)

                # Filter samples for this group
                group_mask = np.isin(base_indices, group_indices)
                group_filtered_indices = base_indices[group_mask]

                if threshold_method == 'desired_sample_percentage':
                    high_conf_indices = []

                    for label in unique_calibrated_labels:
                        score_column_name = f'mapped_{label}_{score_type}'
                        if score_column_name not in catalog_df.columns:
                            continue

                        if single_class_mode:
                            label_indices = base_indices
                        else:
                            label_indices = np.where((calibrated_labels == label) & base_mask)[0]

                        if len(label_indices) == 0:
                            continue

                        if pre_thresh is not None:
                            label_scores = catalog_df[score_column_name].values[label_indices]
                            pre_mask = label_scores >= pre_thresh
                            label_indices = label_indices[pre_mask]

                            if len(label_indices) == 0:
                                continue

                        group_pre_filtered_mask = np.isin(label_indices, group_filtered_indices)
                        group_label_indices = label_indices[group_pre_filtered_mask]

                        if len(group_label_indices) == 0:
                            continue

                        label_scores = catalog_df[score_column_name].values[group_label_indices]
                        if per_class:
                            percentile_threshold = np.percentile(label_scores, 100 - param)
                            high_conf_mask = label_scores >= percentile_threshold
                        else:
                            high_conf_mask = label_scores >= global_thresh
                        high_conf_indices.extend(group_label_indices[high_conf_mask])

                    # Remove duplicates
                    high_conf_indices = list(set(high_conf_indices))

                    if len(high_conf_indices) == 0:
                        group_accuracies.append(np.nan)
                        continue

                    # Get labels for high confidence samples
                    if single_class_mode:
                        high_conf_calibrated_labels = [target_class] * len(high_conf_indices)
                        high_conf_truth_labels = truth_labels[high_conf_indices]
                    else:
                        high_conf_calibrated_labels = calibrated_labels[high_conf_indices]
                        high_conf_truth_labels = truth_labels[high_conf_indices]

                    # Calculate accuracy
                    if len(high_conf_truth_labels) > 0:
                        acc = accuracy_score(high_conf_truth_labels, high_conf_calibrated_labels)
                        group_accuracies.append(acc)
                    else:
                        group_accuracies.append(np.nan)

                else:
                    # For threshold method, we would implement similar logic
                    group_accuracies.append(np.nan)  # Placeholder

            except Exception as e:
                print(f"Error processing group {group_idx}, param {param}: {e}")
                group_accuracies.append(np.nan)

        # Calculate statistics for this parameter
        valid_accuracies = [acc for acc in group_accuracies if not np.isnan(acc)]
        if len(valid_accuracies) > 0:
            param_results[param] = {
                'mean': np.mean(valid_accuracies),
                'std': np.std(valid_accuracies),
                'accuracies': valid_accuracies,
                'num_valid_groups': len(valid_accuracies)
            }
        else:
            param_results[param] = {
                'mean': np.nan,
                'std': np.nan,
                'accuracies': [],
                'num_valid_groups': 0
            }

        thresh_info = f" (pre_thresh={pre_thresh})" if pre_thresh is not None else ""
        mean_acc = param_results[param]['mean']
        std_acc = param_results[param]['std']
        num_valid = param_results[param]['num_valid_groups']

        if not np.isnan(mean_acc):
            print(f"{param_name} = {param}{thresh_info}: Mean Acc = {mean_acc:.4f} ± {std_acc:.4f} (from {num_valid} groups)")
        else:
            print(f"{param_name} = {param}{thresh_info}: No valid results")

    results_by_pre_threshold[pre_thresh] = param_results

if len(results_by_pre_threshold) == 0:
    raise ValueError("No valid results found for any pre_threshold value!")

print(f"\nProcessed {len(results_by_pre_threshold)} pre_threshold conditions successfully")

# Clean up memory before plotting
gc.collect()

# Collect all accuracy values for y-axis adjustment
all_mean_accuracies = []
for pre_thresh, results in results_by_pre_threshold.items():
    for param, stats in results.items():
        if not np.isnan(stats['mean']):
            all_mean_accuracies.append(stats['mean'])

acc_min = np.nanmin(all_mean_accuracies) if all_mean_accuracies else 0
acc_max = np.nanmax(all_mean_accuracies) if all_mean_accuracies else 1
acc_range = acc_max - acc_min

if acc_range > 0:
    padding = max(acc_range * 0.05, 0.01)
    y_min = max(0, acc_min - padding)
    y_max = min(1.0, acc_max + padding)
else:
    y_min = max(0, acc_min - 0.02)
    y_max = min(1.0, acc_max + 0.02)

# ========== Figure 1: Accuracy Trends with Uncertainty ==========
#colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#4A90E2', '#7ED321']
colors = [
    '#1f77b4',  # 蓝色
    '#ff7f0e',  # 橙色
    '#2ca02c',  # 绿色
    '#d62728',  # 红色
    '#9467bd',  # 紫色
    '#8c564b',  # 棕色
    '#e377c2',  # 粉色
    '#7f7f7f',  # 灰色
]
markers = ['o', 's', '^', 'D', 'v', 'p']

title_suffix = f" ({target_class})" if single_class_mode else ""
#per_class_suffix = " [per-class]" if per_class else ""
#plot_title = f'Calibrated Accuracy vs. {param_name}{title_suffix}{per_class_suffix}'
#plot_title = f'Calibrated Accuracy vs. {param_name}{title_suffix}'
if per_class:
    plot_title = f'Accuracy Trends with Per-Class Normalized Scores'
else:
    plot_title = f'Accuracy Trends with Global Normalized Scores'

legend_handles = []
legend_labels = []
for i, pre_thresh in enumerate(results_by_pre_threshold.keys()):
    color_idx = i % len(colors)
    marker_idx = i % len(markers)
    #label_suffix = f"thd≥{pre_thresh}" if pre_thresh is not None else "no pre-filter"
    label_suffix = f"Normaized score ≥ {pre_thresh}" if pre_thresh is not None else "no pre-filter"
    legend_handles.append(
        plt.Line2D(
            [0],
            [0],
            marker=markers[marker_idx],
            linestyle='-',
            linewidth=2.5,
            markersize=7,
            color=colors[color_idx],
            markerfacecolor=colors[color_idx],
            markeredgecolor='white',
            markeredgewidth=1.5,
        )
    )
    #legend_labels.append(f'Calibrated ({label_suffix})')
    legend_labels.append(f'{label_suffix}')
legend_labels.append('Shaded bands: ±1σ uncertainty')
legend_handles.append(plt.Line2D([0], [0], color='0.7', linewidth=6, alpha=0.35))

fig1, ax1, _, _ = create_single_panel_figure_with_external_legend(
    (8, 6.8),
    title=plot_title,
    title_fontsize=20,
    legend_handles=legend_handles,
    legend_labels=legend_labels,
    legend_fontsize=legend_fontsize,
    legend_ncol=legend_ncol,
    legend_height_scale=legend_height_scale,
    stack_hspace=0.06,
)

# Plot accuracy curves for each pre_threshold
for i, (pre_thresh, results) in enumerate(results_by_pre_threshold.items()):
    color_idx = i % len(colors)
    marker_idx = i % len(markers)

    # Extract data for plotting
    params = []
    means = []
    stds = []

    for param in sorted(results.keys()):
        stats = results[param]
        if not np.isnan(stats['mean']):
            params.append(param)
            means.append(stats['mean'])
            stds.append(stats['std'])

    if len(params) == 0:
        continue

    params = np.array(params)
    means = np.array(means)
    stds = np.array(stds)

    # Plot mean line
    ax1.plot(params, means, marker=markers[marker_idx], linestyle='-', linewidth=2.5,
             markersize=7, color=colors[color_idx], markerfacecolor=colors[color_idx],
             markeredgecolor='white', markeredgewidth=1.5, zorder=3)

    # Plot error bars as filled area (no separate legend entry)
    ax1.fill_between(params, means - stds, means + stds,
                     alpha=0.3, color=colors[color_idx], zorder=2)

ax1.set_xlabel(param_name, fontweight='bold')
ax1.set_ylabel('Accuracy', fontweight='bold')
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, zorder=1)
ax1.set_ylim([y_min, y_max])

mode_suffix = f"_{target_class}" if single_class_mode else ""
sampling_suffix = f"_{sampling_method}_{num_folds if sampling_method == 'folds' else num_bootstrap}"
output_suffix = f'{mode_suffix}{sampling_suffix}' + ('_per_class' if per_class else '')
panel = 'b' if per_class else 'a'

output_filename_acc = os.path.join(output_dir, f'Fig18{panel}_accuracy_trend_{threshold_method}{output_suffix}.png')
plt.savefig(output_filename_acc, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"\nAccuracy figure saved to: {output_filename_acc}")

output_filename_acc_pdf = os.path.join(output_dir, f'Fig18{panel}_accuracy_trend_{threshold_method}{output_suffix}.pdf')
plt.savefig(output_filename_acc_pdf, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Accuracy figure saved to: {output_filename_acc_pdf}")

plt.close(fig1)

# Save numerical results to CSV
all_results = []
for pre_thresh, results in results_by_pre_threshold.items():
    for param in sorted(results.keys()):
        stats = results[param]
        row = {
            'Pre_Threshold': pre_thresh,
            param_name: param,
            'Mean_Accuracy': stats['mean'],
            'Std_Accuracy': stats['std'],
            'Num_Valid_Groups': stats['num_valid_groups']
        }
        for j, acc in enumerate(stats['accuracies']):
            row[f'Group_{j+1}_Accuracy'] = acc
        all_results.append(row)

results_df = pd.DataFrame(all_results)
results_csv = os.path.join(output_dir, f'Fig18{panel}_accuracy_trend_{threshold_method}{output_suffix}.csv')
results_df.to_csv(results_csv, index=False)
print(f"Numerical results saved to: {results_csv}")

# Print summary statistics for each pre_threshold
print(f"\n=== Summary Statistics ===")
for pre_thresh, results in results_by_pre_threshold.items():
    thresh_info = f" (pre_threshold >= {pre_thresh})" if pre_thresh is not None else " (no pre-filtering)"
    print(f"\n--- Results for pre_threshold = {pre_thresh}{thresh_info} ---")

    valid_params = [p for p, stats in results.items() if not np.isnan(stats['mean'])]
    if len(valid_params) > 0:
        mean_accuracies = [results[p]['mean'] for p in valid_params]
        std_accuracies = [results[p]['std'] for p in valid_params]

        print(f"Parameter range: {min(valid_params)} - {max(valid_params)}")
        print(f"Mean accuracy range: {min(mean_accuracies):.4f} - {max(mean_accuracies):.4f}")
        print(f"Average uncertainty (std): {np.mean(std_accuracies):.4f}")
        print(f"Max uncertainty: {max(std_accuracies):.4f}")

print(f"\n--- Overall Statistics ---")
print(f"Y-axis range for accuracy plot: [{y_min:.4f}, {y_max:.4f}]")
print(f"Sampling method: {sampling_method}")
if sampling_method == 'folds':
    print(f"Number of folds: {num_folds}")
elif sampling_method == 'bootstrap':
    print(f"Number of bootstrap samples: {num_bootstrap}")
    print(f"Bootstrap sample percentage: {bootstrap_sample_percentage}%")
print(f"Stratified sampling: {'Enabled' if use_stratified_sampling else 'Disabled'}")

print("\nAll processing completed successfully!")

print("\n" + "="*80)
print("SAMPLING METHOD COMPARISON")
print("="*80)

print("\nMethod 1: Non-overlapping Folds (k-fold cross-validation)")
print("Advantages:")
print("  + Uses all data efficiently (no waste)")
print("  + Provides unbiased estimate of model performance")
print("  + Each sample appears exactly once in testing")
print("  + Good for understanding model stability across different data subsets")
print("Disadvantages:")
print("  - Requires careful data stratification if classes are imbalanced")
print("  - Computational cost scales with number of folds")
print("  - May have higher variance if data is heterogeneous")

print("\nMethod 2: Bootstrap Sampling (random sampling with replacement)")
print("Advantages:")
print("  + Simple to implement and understand")
print("  + Can generate as many samples as needed")
print("  + Provides good variance estimation")
print("  + Less sensitive to data ordering")
print("Disadvantages:")
print("  - Some data points may be sampled multiple times, others not at all")
print("  - May not use all available data efficiently")
print("  - Can be biased if sample size is too small")

print("\nUsage Recommendations:")
print("1. Use FOLDS when:")
print("   - You want to use all available data")
print("   - Data is relatively homogeneous")
print("   - You need unbiased performance estimates")
print("   - Computational cost is acceptable")
print("\n2. Use BOOTSTRAP when:")
print("   - You have limited data and want to maximize samples")
print("   - You need quick variance estimates")
print("   - Data is heterogeneous or has complex patterns")
print("   - Computational resources are limited")

print("\nGeneral Advice:")
print("- Start with 5-10 folds or 50-100 bootstrap samples")
print("- Use stratified sampling if classes are imbalanced (set use_stratified_sampling=True)")
print("- Consider both sampling methods for comprehensive uncertainty analysis")
print("- Stratified sampling ensures class balance across folds/bootstrap samples")
print("="*80)