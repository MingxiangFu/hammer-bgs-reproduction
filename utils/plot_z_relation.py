import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.offsetbox import DrawingArea, HPacker
from typing import Dict, List, Tuple, Optional, Callable


class LegendSpacer:
    """Proxy handle for text-only legend entries (no icon / no reserved handle width)."""


class HandlerLegendSpacer(HandlerBase):
    """Collapse the legend handle DrawingArea so spacer entries keep no icon gap."""

    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        handlebox.set_width(0)
        handlebox.set_height(0)
        handlebox.xdescent = 0
        handlebox.ydescent = 0
        return None


LEGEND_SPACER_HANDLER_MAP = {LegendSpacer: HandlerLegendSpacer()}


def _tighten_spacer_legend_pads(legend):
    """Remove leftover handle-text separation for zero-width spacer entries."""

    def _handle_width(drawing_area):
        if hasattr(drawing_area, 'get_width'):
            return drawing_area.get_width()
        return getattr(drawing_area, 'width', None)

    def _walk(node):
        if isinstance(node, HPacker):
            children = getattr(node, '_children', None) or []
            if (len(children) == 2 and isinstance(children[0], DrawingArea)
                    and _handle_width(children[0]) == 0):
                node.sep = 0
        for child in getattr(node, '_children', None) or []:
            _walk(child)

    handle_box = getattr(legend, '_legend_handle_box', None)
    if handle_box is not None:
        _walk(handle_box)

color_schemes = [
    '#1f77b4',  # 蓝色
    '#ff7f0e',  # 橙色
    '#2ca02c',  # 绿色
    '#d62728',  # 红色
    '#9467bd',  # 紫色
    '#8c564b',  # 棕色
    '#e377c2',  # 粉色
    '#7f7f7f',  # 灰色
]

def process_data(data_label_pair: Dict[str, np.ndarray], z_bins: np.ndarray, debug: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """
    处理数据并计算统计信息
    
    Args:
        data_label_pair: 包含不同标签数据的字典
        z_bins: redshift的bin边界
        debug: 是否输出调试信息
    
    Returns:
        raw_counts: 每个标签在每个bin中的原始计数
        percentages: 每个标签在每个bin中的百分比
        errs: 每个标签在每个bin中的误差
        z_centers: 每个bin的中心值
    """
    z_centers = (z_bins[:-1] + z_bins[1:]) / 2
    percentages = {}
    raw_counts = {}  # 存储原始计数
    
    if debug:
        print(f"\n=== 数据处理调试信息 ===")
        print(f"红移范围: {z_bins[0]:.3f} - {z_bins[-1]:.3f}")
        print(f"红移bins数量: {len(z_bins)-1}")
        
        total_input_samples = 0
        total_valid_samples = 0
        total_in_range_samples = 0
        
        for label, z_data in data_label_pair.items():
            input_count = len(z_data)
            
            # 检查NaN值
            valid_mask = ~np.isnan(z_data)
            valid_count = np.sum(valid_mask)
            nan_count = input_count - valid_count
            
            # 检查范围内的数据
            if valid_count > 0:
                valid_z_data = z_data[valid_mask]
                in_range_mask = (valid_z_data >= z_bins[0]) & (valid_z_data <= z_bins[-1])
                in_range_count = np.sum(in_range_mask)
                out_of_range_count = valid_count - in_range_count
                
                if out_of_range_count > 0:
                    out_of_range_z = valid_z_data[~in_range_mask]
                    z_min_out = np.min(out_of_range_z) if len(out_of_range_z) > 0 else None
                    z_max_out = np.max(out_of_range_z) if len(out_of_range_z) > 0 else None
            else:
                in_range_count = 0
                out_of_range_count = 0
                z_min_out = z_max_out = None
            
            print(f"\n标签 '{label}':")
            print(f"  输入样本数: {input_count}")
            print(f"  有效样本数: {valid_count} (NaN: {nan_count})")
            print(f"  范围内样本数: {in_range_count} (范围外: {out_of_range_count})")
            if out_of_range_count > 0:
                print(f"  范围外红移范围: {z_min_out:.3f} - {z_max_out:.3f}")
            
            total_input_samples += input_count
            total_valid_samples += valid_count
            total_in_range_samples += in_range_count
        
        print(f"\n总计:")
        print(f"  输入样本总数: {total_input_samples}")
        print(f"  有效样本总数: {total_valid_samples} (损失: {total_input_samples - total_valid_samples})")
        print(f"  范围内样本总数: {total_in_range_samples} (损失: {total_valid_samples - total_in_range_samples})")
    
    # 初始化计数
    for label in data_label_pair.keys():
        percentages[label] = np.zeros(len(z_bins) - 1)
        raw_counts[label] = np.zeros(len(z_bins) - 1)
    
    # 计算每个bin中的计数
    for i in range(len(z_bins) - 1):
        z_min, z_max = z_bins[i], z_bins[i+1]
        for label in data_label_pair.keys():
            z_data = data_label_pair[label]
            # 只计算有效且在范围内的数据
            valid_mask = ~np.isnan(z_data)
            if np.any(valid_mask):
                valid_z_data = z_data[valid_mask]
                raw_counts[label][i] = np.sum((valid_z_data >= z_min) & (valid_z_data < z_max))
            else:
                raw_counts[label][i] = 0
    
    # 计算每个bin的总计数
    total_counts = np.zeros(len(z_bins) - 1)
    for label in raw_counts.keys():
        total_counts += raw_counts[label]
    
    # 计算百分比
    for label in data_label_pair.keys():
        for i in range(len(z_bins) - 1):
            if total_counts[i] > 0:
                percentages[label][i] = raw_counts[label][i] / total_counts[i] * 100
            else:
                percentages[label][i] = np.nan
    
    # 计算误差
    errs = {}
    for label in data_label_pair.keys():
        errs[label] = np.zeros(len(z_bins) - 1)
        for i in range(len(z_bins) - 1):
            if total_counts[i] > 0:
                f = percentages[label][i] / 100
                errs[label][i] = np.sqrt(f * (1 - f) / total_counts[i]) * 100
            else:
                errs[label][i] = np.nan
    
    if debug:
        final_total_count = int(np.sum(total_counts))
        print(f"\n最终统计:")
        print(f"  图表中显示的总样本数: {final_total_count}")
        print(f"  与输入数据的差异: {total_input_samples - final_total_count}")
        print("=== 调试信息结束 ===\n")
    
    return raw_counts, percentages, errs, z_centers

def save_results(raw_counts: Dict[str, np.ndarray], percentages: Dict[str, np.ndarray], 
                errs: Dict[str, np.ndarray], z_bins: np.ndarray, z_centers: np.ndarray, 
                save_path: str):
    """保存结果到CSV文件"""
    results_df = pd.DataFrame({
        'z_min': z_bins[:-1],
        'z_max': z_bins[1:],
        'z_center': z_centers,
        **{f"{label}_count": raw_counts[label] for label in raw_counts.keys()},
        **{f"{label}_percent": percentages[label] for label in percentages.keys()},
        **{f"{label}_err": errs[label] for label in errs.keys()}
    })
    results_df.to_csv(f'{save_path}.csv', index=False)

def plot_single_data(ax: plt.Axes, raw_counts: Dict[str, np.ndarray], 
                    percentages: Dict[str, np.ndarray], errs: Dict[str, np.ndarray], 
                    z_centers: np.ndarray, title: str, label_order: List[str] = None):
    """绘制单个数据集的百分比图"""
    # 计算总样本数
    total_sample_counts = int(np.sum(np.sum(list(raw_counts.values()), axis=0)))
    
    # 如果没有指定标签顺序，使用原有顺序
    if label_order is None:
        label_order = list(percentages.keys())
    
    # Plot percentages with error bands
    for idx, label in enumerate(label_order):
        if label not in percentages:
            continue  # 跳过当前子图中不存在的标签
            
        color = color_schemes[idx % len(color_schemes)]
        y = percentages[label]
        yerr = errs[label]
        
        # Plot 3-sigma error band
        ax.fill_between(z_centers, 
                        y - 3*yerr, 
                        y + 3*yerr, 
                        color=color,
                        alpha=0.1)
        
        # Plot 1-sigma error band
        ax.fill_between(z_centers, 
                        y - yerr, 
                        y + yerr, 
                        color=color,
                        alpha=0.2)
        
        # Plot the main line
        ax.plot(z_centers, y, '-o', 
                label=label, 
                color=color, 
                linewidth=2,
                markersize=6)
    
    ax.set_xlabel('redshift')
    ax.set_ylabel('Percentage (%)')
    ax.set_title(f'{title} (N={total_sample_counts})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

def plot_z_relation(data_label_pair: Dict[str, np.ndarray], title: str, save_path: str, debug: bool = False, label_order: List[str] = None):
    """绘制单个数据集的统计图
    
    Args:
        data_label_pair: 包含不同标签数据的字典
        title: 图像标题
        save_path: 保存路径
        debug: 是否启用调试模式
        label_order: 标签顺序列表，用于确保颜色一致性
    """
    #z_bins = np.linspace(-0.005, 0.6, 30)  # 扩展范围以包含负红移值
    z_bins = np.linspace(0, 0.6, 30)  # 扩展范围以包含负红移值
    raw_counts, percentages, errs, z_centers = process_data(data_label_pair, z_bins, debug=debug)
    save_results(raw_counts, percentages, errs, z_bins, z_centers, save_path)
    
    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    
    plot_single_data(ax, raw_counts, percentages, errs, z_centers, title, label_order)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}.png')
    plt.close()

def plot_multiple_z_relations(data_label_pairs: List[Dict[str, np.ndarray]], 
                            titles: List[str], save_path: str, label_order: List[str] = None):
    """
    绘制多个数据集的统计图
    
    Args:
        data_label_pairs: 包含多个数据集的列表
        titles: 每个数据集的标题
        save_path: 保存路径
        label_order: 标签顺序列表，用于确保颜色一致性
    """
    n_plots = len(data_label_pairs)
    n_rows = (n_plots + 1) // 2  # 向上取整
    n_cols = 2
    
    plt.figure(figsize=(24, 6*n_rows))
    
    z_bins = np.linspace(-0.005, 0.6, 30)  # 扩展范围以包含负红移值
    
    for idx, (data_label_pair, title) in enumerate(zip(data_label_pairs, titles)):
        # 处理数据
        raw_counts, percentages, errs, z_centers = process_data(data_label_pair, z_bins)
        
        # 创建子图
        ax = plt.subplot(n_rows, n_cols, idx + 1)
        
        # 绘制数据
        plot_single_data(ax, raw_counts, percentages, errs, z_centers, title, label_order)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}.png')
    plt.close()

def apply_filters(df: pd.DataFrame, filters: List[Dict[str, any]]) -> List[Tuple[pd.DataFrame, str]]:
    """
    根据筛选条件拆分数据
    
    Args:
        df: 原始数据框
        filters: 筛选条件列表，每个条件包含 'condition' (函数) 和 'name' (描述)
    
    Returns:
        filtered_data_list: 筛选后的数据和描述的列表
    """
    filtered_data_list = []
    
    for filter_dict in filters:
        condition = filter_dict['condition']
        name = filter_dict['name']
        
        # 应用筛选条件
        mask = condition(df)
        filtered_df = df[mask]
        
        if len(filtered_df) > 0:
            filtered_data_list.append((filtered_df, name))
        else:
            print(f"Warning: No data found for condition '{name}'")
    
    return filtered_data_list

def merge_and_build_pairs(df: pd.DataFrame, label_col: str, redshift_col: str,
                           label_mapping: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
    """Return dict {merged_label: z_values}. If label_mapping provided, map/merge labels first."""
    if label_mapping is None:
        label_mapping = {}

    # Apply mapping, creating a new column in a copy to avoid side-effects
    tmp = df[[label_col, redshift_col]].copy()
    tmp['merged_label'] = tmp[label_col].apply(lambda x: label_mapping.get(x, x))

    data_label_pair: Dict[str, np.ndarray] = {}
    for lbl in tmp['merged_label'].unique():
        data_label_pair[lbl] = tmp[tmp['merged_label'] == lbl][redshift_col].values

    return data_label_pair

def compute_secondary_bounds(df: pd.DataFrame, label_col: str, secondary_label_col: str,
                             target_label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return three boolean masks for baseline, lower (intersection), upper (union)."""
    baseline_mask = df[label_col] == target_label
    lower_mask = baseline_mask & (df[secondary_label_col] == target_label)
    upper_mask = baseline_mask | (df[secondary_label_col] == target_label)
    return baseline_mask, lower_mask, upper_mask

def process_data_with_secondary(df: pd.DataFrame, label_col: str, secondary_label_col: str,
                                target_labels: List[str], redshift_col: str, z_bins: np.ndarray,
                                label_mapping: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Compute baseline percentage and asymmetric errors derived from secondary label bounds.

    Returns:
        percentages: dict[label] -> baseline percentage per bin
        yerrs: dict[label] -> tuple (lower_err, upper_err) arrays per bin
        z_centers: bin centers
    """
    # Apply label mapping if provided -> build merged columns
    if label_mapping:
        df = df.copy()
        df['merged_label'] = df[label_col].apply(lambda x: label_mapping.get(x, x))
        df['merged_secondary'] = df[secondary_label_col].apply(lambda x: label_mapping.get(x, x))
        label_col_eff = 'merged_label'
        secondary_col_eff = 'merged_secondary'
    else:
        label_col_eff = label_col
        secondary_col_eff = secondary_label_col

    # initialize dicts
    baseline_counts = {lbl: np.zeros(len(z_bins)-1) for lbl in target_labels}
    lower_counts = {lbl: np.zeros(len(z_bins)-1) for lbl in target_labels}
    upper_counts = {lbl: np.zeros(len(z_bins)-1) for lbl in target_labels}

    # For efficiency, iterate bins and compute counts per label
    for i in range(len(z_bins)-1):
        z_min, z_max = z_bins[i], z_bins[i+1]
        bin_mask = (df[redshift_col] >= z_min) & (df[redshift_col] < z_max) & ~df[redshift_col].isna()

        total_in_bin = bin_mask.sum()
        if total_in_bin == 0:
            continue

        for lbl in target_labels:
            baseline_mask, lower_mask, upper_mask = compute_secondary_bounds(df, label_col_eff, secondary_col_eff, lbl)
            baseline_counts[lbl][i] = (bin_mask & baseline_mask).sum()
            lower_counts[lbl][i] = (bin_mask & lower_mask).sum()
            upper_counts[lbl][i] = (bin_mask & upper_mask).sum()

    # total counts per bin
    total_counts = np.zeros(len(z_bins)-1)
    for lbl in target_labels:
        total_counts += baseline_counts[lbl]

    percentages: Dict[str, np.ndarray] = {}
    yerrs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for lbl in target_labels:
        p = np.zeros(len(z_bins)-1)
        lower_err = np.zeros(len(z_bins)-1)
        upper_err = np.zeros(len(z_bins)-1)
        for i in range(len(z_bins)-1):
            if total_counts[i] > 0:
                p[i] = baseline_counts[lbl][i] / total_counts[i] * 100
                lower_err[i] = (p[i] - lower_counts[lbl][i] / total_counts[i] * 100)
                upper_err[i] = (upper_counts[lbl][i] / total_counts[i] * 100 - p[i])
            else:
                p[i] = np.nan
                lower_err[i] = upper_err[i] = np.nan
        percentages[lbl] = p
        yerrs[lbl] = (lower_err, upper_err)

    z_centers = (z_bins[:-1] + z_bins[1:]) / 2
    return percentages, yerrs, z_centers

def _apply_axis_fontsizes(ax: plt.Axes, xlabel_fontsize: float, ylabel_fontsize: float,
                          xtick_fontsize: float, ytick_fontsize: float):
    """Apply font sizes to axis labels and tick labels."""
    ax.xaxis.label.set_size(xlabel_fontsize)
    ax.yaxis.label.set_size(ylabel_fontsize)
    ax.tick_params(axis='x', labelsize=xtick_fontsize)
    ax.tick_params(axis='y', labelsize=ytick_fontsize)


def _flatten_legend_grid_column_major(
    grid: List[List[Tuple[any, str]]],
) -> Tuple[List[any], List[str], int]:
    """Flatten a visual (row-major) legend grid into matplotlib's column-major order.

    Matplotlib fills legend entries top-to-bottom within each column, then left-to-right.
    Build the desired on-screen grid first, then convert with this helper.
    """
    if not grid:
        return [], [], 1

    nrows = len(grid)
    ncol = max(len(row) for row in grid)
    spacer = LegendSpacer()

    # Pad incomplete rows so column-major indexing stays aligned
    padded = []
    for row in grid:
        padded_row = list(row) + [(spacer, '')] * (ncol - len(row))
        padded.append(padded_row)

    handles: List[any] = []
    labels: List[str] = []
    for col in range(ncol):
        for row in range(nrows):
            handle, label = padded[row][col]
            handles.append(handle)
            labels.append(label)
    return handles, labels, ncol


def build_overlay_legend_entries(handle_dict: Dict[str, any], label_order: List[str],
                                 filter_names: List[str], legend_layout: str
                                 ) -> Tuple[List[any], List[str], int]:
    """Build legend handles, labels, and column count for overlay plots.

    legend_layout options:
        'row': each row is one filter, columns are categories (default).
        'column': each row is one category, columns are filters.
        'row_grouped': each row starts with a filter label, followed by category names only.

    Note: matplotlib legends fill column-first (top-to-bottom, then next column),
    so entries are ordered accordingly via `_flatten_legend_grid_column_major`.
    """
    spacer = LegendSpacer()
    grid: List[List[Tuple[any, str]]] = []

    if legend_layout == 'column':
        # Desired display: one category per row, filters as columns
        for base in label_order:
            row = []
            for fname in filter_names:
                key = f"{base} [{fname}]"
                if key in handle_dict:
                    row.append((handle_dict[key], key))
            if row:
                grid.append(row)

    elif legend_layout == 'row_grouped':
        # Desired display: filter name in first column, then category names only
        for fname in filter_names:
            row = [(spacer, fname)]
            row_has_entries = False
            for base in label_order:
                key = f"{base} [{fname}]"
                if key in handle_dict:
                    row.append((handle_dict[key], base))
                    row_has_entries = True
                else:
                    row.append((spacer, ''))
            if row_has_entries:
                grid.append(row)

    else:
        # 'row': each row is one filter, columns are categories (full labels)
        for fname in filter_names:
            row = []
            for base in label_order:
                key = f"{base} [{fname}]"
                if key in handle_dict:
                    row.append((handle_dict[key], key))
            if row:
                grid.append(row)

    return _flatten_legend_grid_column_major(grid)


def plot_single_data_adv(ax: plt.Axes, z_centers: np.ndarray, percentages: Dict[str, np.ndarray],
                         yerrs: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
                         errs_sigma: Optional[Dict[str, np.ndarray]] = None,
                         shading_mode: str = 'band',
                         line_style: str = '-',
                         marker: str = 'o',
                         title: str = '',
                         label_order: List[str] = None,
                         title_fontsize: float = 16,
                         xlabel_fontsize: float = 14,
                         ylabel_fontsize: float = 14,
                         xtick_fontsize: float = 12,
                         ytick_fontsize: float = 12):
    """Plot with either sigma bands or error bars. Provide either errs_sigma or yerrs (asymmetric)."""
    # 如果未指定标签顺序，则根据数据中的标签推断（去除可能的后缀）
    if label_order is None:
        label_order = sorted({lbl.split(' [')[0].split(' (')[0] for lbl in percentages.keys()})

    # ---- 构建按照 label_order 排序的标签列表 ----
    ordered_labels = []
    for base in label_order:
        # 允许带有诸如 "[mass < 10^11]" 或 "(subset)" 等后缀的标签，
        # 仅基于 base label 进行匹配。
        matches = [k for k in percentages.keys() if k.split(' [')[0].split(' (')[0] == base]
        # 按照键名自身顺序（而非 dict 插入顺序）稳定排序，确保多种后缀时也有确定顺序
        ordered_labels.extend(sorted(matches))

    # 如果某些标签缺失（例如当前筛选条件下该类别无数据），则不会出现在 ordered_labels 中

    # ---- 依次绘制 ----
    for label in ordered_labels:
        y = percentages[label]

        # 颜色按 base label 对应的 idx 决定，确保不同筛选条件的同一 base label 使用一致颜色
        base_label = label.split(' [')[0].split(' (')[0]
        if base_label in label_order:
            base_idx = label_order.index(base_label)
        else:
            # 理论上不会发生，但为安全起见
            label_order.append(base_label)
            base_idx = label_order.index(base_label)

        color = color_schemes[base_idx % len(color_schemes)]

        if shading_mode == 'band' and errs_sigma is not None and label in errs_sigma:
            yerr = errs_sigma[label]
            # 3-sigma and 1-sigma bands
            ax.fill_between(z_centers, y - 3*yerr, y + 3*yerr, color=color, alpha=0.1)
            ax.fill_between(z_centers, y - yerr, y + yerr, color=color, alpha=0.2)
            ax.plot(z_centers, y, line_style+marker, label=label, color=color, linewidth=2, markersize=6)
        elif shading_mode == 'errorbar':
            if yerrs is not None and label in yerrs:
                lower, upper = yerrs[label]
                ax.errorbar(z_centers, y, yerr=[lower, upper], fmt=line_style+marker, label=label,
                            color=color, linewidth=2, markersize=6, capsize=3)
            elif errs_sigma is not None and label in errs_sigma:
                sym_err = errs_sigma[label]
                ax.errorbar(z_centers, y, yerr=sym_err, fmt=line_style+marker, label=label,
                            color=color, linewidth=2, markersize=6, capsize=3)
            else:
                ax.plot(z_centers, y, line_style+marker, label=label, color=color, linewidth=2, markersize=6)

    ax.set_xlabel('redshift', fontsize=xlabel_fontsize)
    ax.set_ylabel('Percentage (%)', fontsize=ylabel_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    _apply_axis_fontsizes(ax, xlabel_fontsize, ylabel_fontsize, xtick_fontsize, ytick_fontsize)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

def plot_z_relation_with_filters(df: pd.DataFrame, label_col: str, redshift_col: str,
                                filters: List[Dict[str, any]], main_title: str, save_path: str,
                                debug: bool = False, label_order: List[str] = None,
                                overlay_filters: bool = False,
                                shading_mode: str = 'band',
                                label_mapping: Optional[Dict[str, str]] = None,
                                secondary_label_col: Optional[str] = None,
                                legend_fontsize: int = 12,
                                legend_layout: str = 'row',
                                suptitle_y: float = 0.98,
                                legend_y: float = 1.25,
                                subplot_top: float = 0.75,
                                title_fontsize: float = 16,
                                suptitle_fontsize: Optional[float] = None,
                                xlabel_fontsize: float = 14,
                                ylabel_fontsize: float = 14,
                                xtick_fontsize: float = 12,
                                ytick_fontsize: float = 12):
    """Enhanced version allowing overlay plotting, custom shading/error bars, label merging, and secondary-label errors."""

    if legend_layout not in {'row', 'column', 'row_grouped'}:
        raise ValueError(
            f"legend_layout must be 'row', 'column', or 'row_grouped', got {legend_layout!r}"
        )

    if suptitle_fontsize is None:
        suptitle_fontsize = title_fontsize

    filtered_data_list = apply_filters(df, filters)
    if not filtered_data_list:
        print("No valid filtered data found!")
        return

    # Determine label order if not provided
    if label_order is None:
        all_labels = set()
        for filtered_df, _ in filtered_data_list:
            mapped_series = filtered_df[label_col].apply(lambda x: label_mapping.get(x, x) if label_mapping else x)
            all_labels.update(mapped_series.unique())
        label_order = sorted(list(all_labels))

    z_bins = np.linspace(0, 0.6, 30)

    # 为两种绘图模式准备统一的线型/标记循环表
    style_cycle = ['-', '--', ':', '-.']
    marker_cycle = ['o', 's', '^', 'D']

    if overlay_filters:
        # Single figure, overlay different filters using line styles
        plt.figure(figsize=(12, 6))
        ax = plt.gca()

        base_label_order = label_order  # preserve for color mapping

        for idx, (filtered_df, filter_name) in enumerate(filtered_data_list):
            line_style = style_cycle[idx % len(style_cycle)]
            marker = marker_cycle[idx % len(marker_cycle)]

            if secondary_label_col:
                percentages, yerrs, z_centers = process_data_with_secondary(
                    filtered_df, label_col, secondary_label_col, base_label_order, redshift_col, z_bins, label_mapping)

                # Append suffix to label keys for legend differentiation
                suffix = f"{filter_name}"
                percentages = {f"{k} [{suffix}]": v for k, v in percentages.items()}
                yerrs = {f"{k} [{suffix}]": v for k, v in yerrs.items()}

                plot_single_data_adv(ax, z_centers, percentages, yerrs=yerrs,
                                     shading_mode='errorbar',
                                     line_style=line_style, marker=marker,
                                     title='', label_order=base_label_order,
                                     title_fontsize=title_fontsize,
                                     xlabel_fontsize=xlabel_fontsize,
                                     ylabel_fontsize=ylabel_fontsize,
                                     xtick_fontsize=xtick_fontsize,
                                     ytick_fontsize=ytick_fontsize)
            else:
                data_label_pair = merge_and_build_pairs(filtered_df, label_col, redshift_col, label_mapping)
                raw_counts, percentages_sigma, errs_sigma, z_centers = process_data(data_label_pair, z_bins, debug=debug)

                suffix = f"{filter_name}"
                percentages_sigma = {f"{k} [{suffix}]": v for k, v in percentages_sigma.items()}
                errs_sigma = {f"{k} [{suffix}]": v for k, v in errs_sigma.items()}

                plot_single_data_adv(ax, z_centers, percentages_sigma, errs_sigma=errs_sigma,
                                     shading_mode=shading_mode, line_style=line_style, marker=marker,
                                     title='', label_order=base_label_order,
                                     title_fontsize=title_fontsize,
                                     xlabel_fontsize=xlabel_fontsize,
                                     ylabel_fontsize=ylabel_fontsize,
                                     xtick_fontsize=xtick_fontsize,
                                     ytick_fontsize=ytick_fontsize)

        fig = plt.gcf()
        fig.suptitle(main_title, fontsize=suptitle_fontsize, y=suptitle_y)
        handles, labels = ax.get_legend_handles_labels()

        filter_names = [name for _, name in filtered_data_list]
        handle_dict = dict(zip(labels, handles))
        new_handles, new_labels, legend_ncol = build_overlay_legend_entries(
            handle_dict, label_order, filter_names, legend_layout
        )

        legend_kwargs = dict(
            loc='upper center',
            bbox_to_anchor=(0.5, legend_y),
            ncol=legend_ncol,
            fontsize=legend_fontsize,
            borderaxespad=0.1,
            columnspacing=1.0,
            handlelength=2.0,
        )
        if legend_layout == 'row_grouped':
            legend_kwargs['handler_map'] = LEGEND_SPACER_HANDLER_MAP
        legend = ax.legend(new_handles, new_labels, **legend_kwargs)
        if legend_layout == 'row_grouped':
            _tighten_spacer_legend_pads(legend)
        fig.subplots_adjust(top=subplot_top)
        plt.savefig(f'{save_path}_overlay.png', dpi=300, bbox_inches='tight')
        plt.close()
    else:
        # Original behavior: one subplot per filter
        n_plots = len(filtered_data_list)
        plt.figure(figsize=(6*n_plots, 5))

        for idx, (filtered_df, filter_name) in enumerate(filtered_data_list):
            ax = plt.subplot(1, n_plots, idx+1)
            marker = marker_cycle[idx % len(marker_cycle)]

            if secondary_label_col:
                percentages, yerrs, z_centers = process_data_with_secondary(
                    filtered_df, label_col, secondary_label_col, label_order, redshift_col, z_bins, label_mapping)
                plot_single_data_adv(ax, z_centers, percentages, yerrs=yerrs,
                                     shading_mode='errorbar', line_style='-', marker=marker,
                                     title=filter_name, label_order=label_order,
                                     title_fontsize=title_fontsize,
                                     xlabel_fontsize=xlabel_fontsize,
                                     ylabel_fontsize=ylabel_fontsize,
                                     xtick_fontsize=xtick_fontsize,
                                     ytick_fontsize=ytick_fontsize)
                ax.legend(fontsize=legend_fontsize)
            else:
                data_label_pair = merge_and_build_pairs(filtered_df, label_col, redshift_col, label_mapping)
                raw_counts, percentages_sigma, errs_sigma, z_centers = process_data(data_label_pair, z_bins, debug=debug)
                plot_single_data_adv(ax, z_centers, percentages_sigma, errs_sigma=errs_sigma,
                                     shading_mode=shading_mode, line_style='-', marker=marker,
                                     title=filter_name, label_order=label_order,
                                     title_fontsize=title_fontsize,
                                     xlabel_fontsize=xlabel_fontsize,
                                     ylabel_fontsize=ylabel_fontsize,
                                     xtick_fontsize=xtick_fontsize,
                                     ytick_fontsize=ytick_fontsize)
                ax.legend(fontsize=legend_fontsize)

        plt.tight_layout()
        plt.savefig(f'{save_path}_filtered.png', dpi=300, bbox_inches='tight')
        plt.close()

