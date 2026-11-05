import os
import sys
import argparse
import importlib
import inspect
import pandas as pd
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import random
import h5py
import glob
import yaml
from scipy.spatial import distance

from utils.main_label_classification import get_main_label_classifications, get_unique_main_labels

# Import visualize_classification_umap functionality
from utils.visualize_classification_umap import (
    load_catalog_with_umap,
    load_functions_from_module,
    get_available_functions,
    apply_selection
)

def get_optimal_font_size(text_width, image_size):
    """Calculate optimal font size based on text width and image size."""
    base_size = image_size // 5
    return max(24, min(48, int(base_size * (20 / max(len(text_width), 1)))))

def load_font(size):
    """Try to load a system font with specified size."""
    try:
        return ImageFont.truetype("/System/Library/Fonts/Arial.ttf", size)
    except:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
        except:
            return ImageFont.load_default()

def get_centroid_samples(catalog, class_indices, n_samples=9, umap_cols=['umap_x', 'umap_y']):
    """Get samples closest to the centroid in UMAP space.
    
    Args:
        catalog: DataFrame containing samples
        class_indices: Indices of samples in this class to consider
        n_samples: Number of samples to return
        umap_cols: Column names for UMAP coordinates
        
    Returns:
        List of indices for samples closest to centroid
    """
    # 修复：确保 class_indices 是 Python 列表而不是 numpy 数组
    class_indices_list = list(class_indices)
    
    if len(class_indices_list) <= n_samples:
        return class_indices_list
    
    # Get subset of catalog with given indices
    subset = catalog[catalog['index'].isin(class_indices_list)]
    
    # Calculate centroid in UMAP space
    centroid = subset[umap_cols].mean().values
    
    # Calculate distances to centroid - avoid using apply which can trigger boolean ambiguity
    distances = []
    for _, row in subset.iterrows():
        coord = row[umap_cols].values
        dist = distance.euclidean(coord, centroid)
        distances.append((row['index'], dist))
    
    # Sort by distance and take closest n_samples
    distances.sort(key=lambda x: x[1])
    closest_indices = [x[0] for x in distances[:n_samples]]
    
    return closest_indices

def estimate_kde(points, bandwidth=0.1):
    """Estimate kernel density at each point using Gaussian KDE.
    
    Args:
        points: Array of shape (n_samples, n_features) containing UMAP coordinates
        bandwidth: Bandwidth for Gaussian kernel
        
    Returns:
        Array of shape (n_samples,) containing estimated density at each point
    """
    from sklearn.neighbors import KernelDensity
    
    # Create and fit KDE model
    kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde.fit(points)
    
    # Estimate log density at each point
    log_density = kde.score_samples(points)
    
    # Convert log density to density
    density = np.exp(log_density)
    
    return density

def get_density_samples(catalog, class_indices, n_samples=9, umap_cols=['umap_x', 'umap_y'], 
                        density_values=None, selection_name=None, force_recompute=False, 
                        catalog_output_file=None, original_catalog_file=None, r_thd=None,
                        is_secondary=False):
    """Get samples from highest density regions in UMAP space using KDE.
    
    Args:
        catalog: DataFrame containing samples
        class_indices: Indices of samples in this class to consider
        n_samples: Number of samples to return
        umap_cols: Column names for UMAP coordinates
        density_values: Pre-computed density values (if None, they should be in catalog)
        selection_name: Name of the selection function to use for caching density values
        force_recompute: If True, force recomputation of density even if cached values exist
        catalog_output_file: Path to save the updated catalog with density values
        original_catalog_file: Path to the original catalog file for reading complete dataset
        r_thd: Shape radius threshold for filtering samples
        is_secondary: Whether to use secondary density
        
    Returns:
        List of indices for samples from high-density regions
    """
    # 确保 class_indices 是 Python 列表而不是 numpy 数组
    class_indices_list = list(class_indices)
    
    if len(class_indices_list) <= n_samples:
        return class_indices_list
    
    # Get subset of catalog with given indices
    subset = catalog[catalog['index'].isin(class_indices_list)]
    
    # If density_values is not None, we're using externally computed class-specific densities
    if density_values is not None:
        density = density_values
    else:
        # Otherwise, check if we can use cached density values
        density_key = f"{selection_name}_density" if selection_name else None
        if density_key and density_key in subset.columns and not force_recompute:
            # Use pre-computed density values
            print(f"Using cached density values for '{selection_name}'")
            density = subset[density_key].values
        else:
            # This is a fallback case - ideally external densities should be provided
            print(f"Warning: No density values provided or found for class. This should not happen.")
            # Get UMAP coordinates
            points = subset[umap_cols].values
            density = estimate_kde(points, bandwidth=0.1)  # Use default bandwidth
    
    # Create density-index pairs
    density_indices = list(zip(subset['index'].values, density))
    
    # Sort by density (highest first)
    density_indices.sort(key=lambda x: x[1], reverse=True)

    # 根据 r_thd（如果提供）过滤 shape_r 较小的样本
    selected_indices = []
    for idx, _ in density_indices:
        if r_thd is not None and 'shape_r' in catalog.columns:
            try:
                shape_val = catalog.loc[catalog['index'] == idx, 'shape_r'].values[0]
                if shape_val <= r_thd:
                    continue  # 跳过不满足阈值的样本
            except Exception:
                # 如果无法获取 shape_r，视为不满足条件
                continue
        selected_indices.append(idx)
        if len(selected_indices) == n_samples:
            break

    # 如果过滤后样本不足，使用剩余样本补充
    if len(selected_indices) < n_samples:
        for idx, _ in density_indices:
            if idx not in selected_indices:
                selected_indices.append(idx)
            if len(selected_indices) == n_samples:
                break

    return selected_indices

def compute_class_density(catalog, class_indices, class_name, umap_cols=['umap_x', 'umap_y'], 
                          bandwidth=0.1, selection_name=None, force_recompute=False,
                          catalog_output_file=None, original_catalog_file=None,
                          is_secondary=False):
    """
    为特定类别计算密度值，并保存到目录
    
    Args:
        catalog: 原始目录DataFrame
        class_indices: 该类别的样本索引
        class_name: 类别名称
        umap_cols: UMAP坐标列
        bandwidth: KDE带宽参数
        selection_name: 选择函数名称（用于创建密度列名）
        force_recompute: 强制重新计算
        catalog_output_file: 输出文件路径
        original_catalog_file: 原始目录文件路径
        is_secondary: Whether to use secondary density
        
    Returns:
        该类别样本的密度值列表
    """
    # 确保使用Python列表而非NumPy数组
    class_indices_list = list(class_indices)
    
    # 获取该类别的子集
    subset = catalog[catalog['index'].isin(class_indices_list)]
    
    # 如果类别样本过少，返回空结果
    if len(subset) < 2:
        print(f"Warning: Class '{class_name}' has too few samples ({len(subset)}) for density estimation")
        return [1.0] * len(subset)  # 返回统一密度
    
    # 提取UMAP坐标
    points = subset[umap_cols].values
    
    # 创建统一的密度列名（所有类别共用一个密度列）
    density_key = f"{selection_name}_density" if selection_name else "density"
    if is_secondary:
        density_key += "_secondary"
    
    # 检查是否可以直接使用已存在的密度列（放宽旧版限制）
    # 如果子集中密度列存在且数值有效（不全为缺省 -99），则直接使用，除非显式要求重新计算。
    temp_key = f"_temp_{class_name}_computed"
    has_density_col = density_key in subset.columns
    valid_density = has_density_col and (subset[density_key] != -99).all()
    use_cached = valid_density and not force_recompute
    
    # 检查是否可以使用已缓存的密度值
    if use_cached:
        print(f"Using cached density values for class '{class_name}' (pre-computed column '{density_key}')")
        density = subset[density_key].values
    else:
        # 计算该类别的密度
        print(f"Computing density values for class '{class_name}'")
        density = estimate_kde(points, bandwidth=bandwidth)
        
        # 保存密度值到catalog
        # 创建临时DataFrame，包含索引和密度值
        temp_df = pd.DataFrame({
            'index': subset['index'].values,
            density_key: density
        })
        
        # 转换索引为相同类型，避免合并问题
        temp_df['index'] = temp_df['index'].astype(catalog['index'].dtype)
        
        # 初始化密度列，默认值为-99（如果不存在）
        if density_key not in catalog.columns:
            catalog[density_key] = -99
        
        # 更新选定样本的密度值
        for idx, row in temp_df.iterrows():
            catalog.loc[catalog['index'] == row['index'], density_key] = row[density_key]
        
        # 标记该类别已计算密度（用于缓存检查）
        if temp_key not in catalog.columns:
            catalog[temp_key] = False
        catalog.loc[catalog['index'].isin(class_indices_list), temp_key] = True
        
        print(f"Saved class '{class_name}' density values to catalog column '{density_key}'")
        
        # 如果提供了输出文件路径和原始目录路径，更新并保存完整目录
        if catalog_output_file and original_catalog_file and os.path.exists(original_catalog_file):
            try:
                # 仅在处理第一个类别时读取原始目录
                if not hasattr(compute_class_density, 'full_catalog'):
                    print(f"Reading original catalog from {original_catalog_file}")
                    compute_class_density.full_catalog = pd.read_csv(original_catalog_file)
                    
                full_catalog = compute_class_density.full_catalog
                
                # 确保full_catalog有index列
                if 'index' not in full_catalog.columns:
                    print("Warning: Original catalog does not have 'index' column. Cannot update density values.")
                else:
                    # 初始化密度列，默认值为-99
                    if density_key not in full_catalog.columns:
                        full_catalog[density_key] = -99
                    
                    # 使用temp_df更新full_catalog中的密度值
                    for idx, row in temp_df.iterrows():
                        full_catalog.loc[full_catalog['index'] == row['index'], density_key] = row[density_key]
                    
                    # 暂不保存，等待所有类别处理完成后统一保存
                    print(f"Density values for class '{class_name}' will be saved to full catalog")
            except Exception as e:
                print(f"Error updating full catalog for class '{class_name}': {e}")
                
    return density

def save_full_catalog(catalog_output_file):
    """保存完整的目录到文件"""
    if hasattr(compute_class_density, 'full_catalog') and catalog_output_file:
        try:
            # 删除临时标记列
            full_catalog = compute_class_density.full_catalog
            temp_cols = [col for col in full_catalog.columns if col.startswith('_temp_') and col.endswith('_computed')]
            for col in temp_cols:
                if col in full_catalog.columns:
                    full_catalog.drop(col, axis=1, inplace=True)
            
            print(f"Saving updated full catalog to {catalog_output_file}")
            full_catalog.to_csv(catalog_output_file, index=False)
            
            # 清除缓存的目录
            delattr(compute_class_density, 'full_catalog')
            return True
        except Exception as e:
            print(f"Error saving full catalog: {e}")
            return False
    return False

def cleanup_temp_columns(catalog):
    """清理临时标记列"""
    temp_cols = [col for col in catalog.columns if col.startswith('_temp_') and col.endswith('_computed')]
    for col in temp_cols:
        if col in catalog.columns:
            catalog.drop(col, axis=1, inplace=True)
    return catalog

def get_kmeans_samples(catalog, class_indices, n_samples=9, umap_cols=['umap_x', 'umap_y'], n_clusters=None):
    """Get representative samples using K-means clustering in UMAP space.
    
    Args:
        catalog: DataFrame containing samples
        class_indices: Indices of samples in this class to consider
        n_samples: Number of samples to return
        umap_cols: Column names for UMAP coordinates
        n_clusters: Number of clusters (defaults to n_samples)
        
    Returns:
        List of indices for samples from K-means clusters
    """
    from sklearn.cluster import KMeans
    
    # 确保 class_indices 是 Python 列表而不是 numpy 数组
    class_indices_list = list(class_indices)
    
    if len(class_indices_list) <= n_samples:
        return class_indices_list
    
    # Get subset of catalog with given indices
    subset = catalog[catalog['index'].isin(class_indices_list)]
    
    # Determine number of clusters
    if n_clusters is None:
        n_clusters = min(n_samples, len(subset))
    else:
        n_clusters = min(n_clusters, len(subset))
    
    # Extract UMAP coordinates
    points = subset[umap_cols].values
    
    # Apply K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(points)
    
    # Find points closest to each cluster center
    centers = kmeans.cluster_centers_
    
    closest_points = []
    for i in range(n_clusters):
        # Get points in this cluster
        cluster_points = points[cluster_labels == i]
        cluster_indices = subset.iloc[cluster_labels == i]['index'].values
        
        if len(cluster_points) == 0:
            continue
            
        # Calculate distances to cluster center
        center = centers[i]
        distances = []
        for j, point in enumerate(cluster_points):
            dist = distance.euclidean(point, center)
            distances.append((cluster_indices[j], dist))
        
        # Sort by distance and take the closest one
        distances.sort(key=lambda x: x[1])
        if distances:
            closest_points.append(distances[0][0])
    
    # If we need more samples, get the rest from centroid method
    if len(closest_points) < n_samples:
        remaining_samples = n_samples - len(closest_points)
        # Exclude already selected indices
        remaining_indices = [idx for idx in class_indices_list if idx not in closest_points]
        if remaining_indices:
            centroid_indices = get_centroid_samples(
                catalog, 
                remaining_indices, 
                remaining_samples, 
                umap_cols
            )
            closest_points.extend(centroid_indices)
    
    # If we have too many samples, take the first n_samples
    return closest_points[:n_samples]

def get_diverse_samples(catalog, class_indices, n_samples=9, umap_cols=['umap_x', 'umap_y']):
    """Get diverse samples using maximal diversity sampling in UMAP space.
    
    This method prioritizes samples that are as different from each other as possible,
    by iteratively selecting the point that is furthest from already selected points.
    
    Args:
        catalog: DataFrame containing samples
        class_indices: Indices of samples in this class to consider
        n_samples: Number of samples to return
        umap_cols: Column names for UMAP coordinates
        
    Returns:
        List of indices for diverse samples
    """
    # 确保 class_indices 是 Python 列表而不是 numpy 数组
    class_indices_list = list(class_indices)
    
    if len(class_indices_list) <= n_samples:
        return class_indices_list
    
    # Get subset of catalog with given indices
    subset = catalog[catalog['index'].isin(class_indices_list)]
    
    # Extract UMAP coordinates
    points = subset[umap_cols].values
    
    # Calculate centroid to start from
    centroid = points.mean(axis=0)
    
    # Start with the point closest to the centroid
    distances_to_centroid = []
    for i, point in enumerate(points):
        dist = distance.euclidean(point, centroid)
        distances_to_centroid.append((subset['index'].iloc[i], i, dist))
    
    distances_to_centroid.sort(key=lambda x: x[2])
    selected_indices = [distances_to_centroid[0][0]]  # index in original catalog
    selected_points_idx = [distances_to_centroid[0][1]]  # index in subset
    
    # Iteratively select points furthest from already selected points
    while len(selected_indices) < n_samples:
        max_min_dist = -1
        next_point_idx = -1
        next_point_catalog_idx = -1
        
        # For each unselected point
        for i, point in enumerate(points):
            if i in selected_points_idx:
                continue
                
            # Find minimum distance to any selected point
            min_dist = float('inf')
            for selected_idx in selected_points_idx:
                dist = distance.euclidean(point, points[selected_idx])
                min_dist = min(min_dist, dist)
            
            # Keep track of point with maximum minimum distance
            if min_dist > max_min_dist:
                max_min_dist = min_dist
                next_point_idx = i
                next_point_catalog_idx = subset['index'].iloc[i]
        
        # Add the point with maximum diversity
        if next_point_idx != -1:
            selected_indices.append(next_point_catalog_idx)
            selected_points_idx.append(next_point_idx)
        else:
            # If we can't find any more points, break
            break
    
    return selected_indices

def sample_images_from_data(indices, image_dir, num_samples=9, debug=False, catalog=None, class_name=None):
    """Sample random images from a data source using indices.
    
    Args:
        indices: List of indices to sample from
        image_dir: Directory containing image files
        num_samples: Number of samples to return
        debug: Whether to print debug information
        catalog: DataFrame containing the full catalog (for debug info)
        class_name: Name of the class being processed (for debug info)
    """
    if not indices or len(indices) == 0:
        print(f"Warning: No indices provided for sampling.")
        return [], []
        
    # 确保 indices 是 Python 列表而不是 numpy 数组，以避免布尔歧义问题
    indices_list = list(indices)
    
    if len(indices_list) < num_samples:
        print(f"Warning: Only {len(indices_list)} images available. Using all available images.")
        sampled_indices = indices_list
    else:
        sampled_indices = random.sample(indices_list, num_samples)
    
    # 直接使用索引构建图片路径，而不是通过模式匹配
    image_files = []
    found_indices = []  # 记录成功找到图像的索引
    missing_indices = []
    
    for idx in sampled_indices:
        # 直接构建图片路径
        jpg_path = f"{image_dir}/{idx}.jpg"
        png_path = f"{image_dir}/{idx}.png"
        
        # 检查文件是否存在
        if os.path.exists(jpg_path):
            image_files.append(jpg_path)
            found_indices.append(idx)
        elif os.path.exists(png_path):
            image_files.append(png_path)
            found_indices.append(idx)
        else:
            missing_indices.append(idx)
    
    if missing_indices:
        print(f"Warning: Could not find images for {len(missing_indices)} indices in {image_dir}")
        if missing_indices:  # 添加额外检查避免空列表索引错误
            print(f"First few missing indices: {missing_indices[:min(5, len(missing_indices))]}")
            print(f"Expected file paths: {image_dir}/{missing_indices[0]}.jpg or {image_dir}/{missing_indices[0]}.png")
    
    if not image_files:
        print(f"Error: No image files found for any of the {len(sampled_indices)} sampled indices in {image_dir}")
        if sampled_indices:  # 添加额外检查避免空列表索引错误
            print(f"Indices sample: {sampled_indices[:min(5, len(sampled_indices))]}")
        print(f"Make sure the image directory contains files with the format: <index>.jpg or <index>.png")
    
    # 调试模式：仅打印实际绘制样本的信息
    if debug and catalog is not None and class_name is not None and found_indices:
        print(f"\n调试信息 - 实际绘制的 '{class_name}' 样本:")
        for idx in found_indices:
            # 确保索引存在于目录中
            sample_rows = catalog[catalog['index'] == idx]
            if not sample_rows.empty:
                sample = sample_rows.iloc[0]
                # 从catalog直接读取main_label进行二次验证
                # 确定使用的实际图片路径
                image_path = f"{image_dir}/{idx}.jpg" if os.path.exists(f"{image_dir}/{idx}.jpg") else f"{image_dir}/{idx}.png"
                print(f"  索引: {idx}, UMAP坐标: ({sample['umap_x']:.4f}, {sample['umap_y']:.4f}), " +
                      f"类别: {sample['main_label']}, 次要类别: {sample.get('secondary_label', 'N/A')}, " +
                      f"图片路径: {image_path}")
    
    return image_files, found_indices  # 返回图像文件列表和成功找到的索引列表

def create_grid_layout(classifications, catalog, image_dir, output_base="main_label_samples_grid", 
                 max_classes=7, grid_size=3, sample_strategy='random', debug=False, 
                 kde_bandwidth=0.1, kmeans_clusters=None, selection_name=None, force_recompute_density=False,
                 catalog_output_file=None, original_catalog_file=None, r_thd=None):
    """Create a grid layout where each class has its own n×n grid of samples.
    
    Args:
        grid_size: Size of the grid (n for n×n layout) for each class
        sample_strategy: Strategy for selecting samples ('random', 'centroid', 'density', 'kmeans', 'diverse')
        debug: If True, print detailed sample information
        kde_bandwidth: Bandwidth for kernel density estimation (used with density strategy)
        kmeans_clusters: Number of clusters for K-means strategy (defaults to sample count)
        selection_name: Name of the selection function used (for density caching)
        force_recompute_density: If True, force recomputation of density even if cached values exist
        catalog_output_file: Path to save the updated catalog with density values
        original_catalog_file: Path to the original catalog file for reading complete dataset
        r_thd: Shape radius threshold for filtering samples
    """
    # Grid configuration
    n = grid_size  # Grid size per class
    NUM_SAMPLES_PER_CLASS = n * n
    
    # Get classes (limited to max_classes)
    class_names = list(classifications.keys())
    if len(class_names) > max_classes:
        print(f"Warning: Only showing the first {max_classes} classes (found {len(class_names)}).")
        class_names = class_names[:max_classes]
    
    n_classes = len(class_names)
    
    # Grid configuration for rows and columns of classes (not samples)
    classes_per_row = min(n_classes, 4)  # Up to 4 classes per row
    class_rows = (n_classes + classes_per_row - 1) // classes_per_row  # Ceiling division
    
    # Image and spacing configuration - adjust padding based on grid size
    sample_size = 200  # Base size of each sample image
    class_padding = max(40, 80 // grid_size)  # Reduce padding for larger grids
    image_padding = max(5, 15 // grid_size)   # Reduce padding for larger grids
    title_height = max(30, 50 // grid_size)   # Reduce title height for larger grids
    
    # Calculate total dimensions
    grid_width = classes_per_row * (n * sample_size + (n-1) * image_padding) + (classes_per_row + 1) * class_padding
    grid_height = class_rows * (n * sample_size + (n-1) * image_padding + title_height) + (class_rows + 1) * class_padding
    
    # Create background
    background = Image.new('RGB', (grid_width, grid_height), 'white')
    draw = ImageDraw.Draw(background)
    
    # Process each class
    for class_idx, class_name in enumerate(class_names):
        if class_idx >= max_classes:
            break
            
        # Calculate position in the grid
        grid_row = class_idx // classes_per_row
        grid_col = class_idx % classes_per_row
        
        # Get sample images for this class
        class_indices = classifications[class_name]
        
        # 根据选择的策略获取样本
        strategy_suffix = ""
        if sample_strategy == 'centroid':
            selected_indices = get_centroid_samples(catalog, class_indices, NUM_SAMPLES_PER_CLASS)
            strategy_suffix = " (centroid samples)"
        elif sample_strategy == 'density':
            # 先为该类别计算密度
            density_values = compute_class_density(
                catalog, class_indices, class_name, 
                umap_cols=['umap_x', 'umap_y'], 
                bandwidth=kde_bandwidth,
                selection_name=selection_name,
                force_recompute=force_recompute_density,
                catalog_output_file=catalog_output_file,
                original_catalog_file=original_catalog_file
            )
            
            # 使用类别内部密度来选择样本
            selected_indices = get_density_samples(
                catalog, class_indices, NUM_SAMPLES_PER_CLASS, 
                density_values=density_values,
                selection_name=selection_name,
                force_recompute=force_recompute_density,
                r_thd=r_thd
            )
            strategy_suffix = " (density peaks)"
        elif sample_strategy == 'kmeans':
            selected_indices = get_kmeans_samples(catalog, class_indices, NUM_SAMPLES_PER_CLASS, 
                                                n_clusters=kmeans_clusters)
            strategy_suffix = " (k-means representatives)"
        elif sample_strategy == 'diverse':
            selected_indices = get_diverse_samples(catalog, class_indices, NUM_SAMPLES_PER_CLASS)
            strategy_suffix = " (diverse samples)"
        else:  # 默认为随机样本
            selected_indices = class_indices  # 直接传递所有索引，由sample_images_from_data随机选择
            strategy_suffix = " (random samples)"
        
        # 获取图像文件和实际使用的索引
        image_files, actual_indices = sample_images_from_data(
            selected_indices, 
            image_dir, 
            NUM_SAMPLES_PER_CLASS,
            debug,
            catalog,
            class_name
        )
        
        # Calculate starting position for this class grid
        start_x = grid_col * (n * sample_size + (n-1) * image_padding + class_padding) + class_padding
        start_y = grid_row * (n * sample_size + (n-1) * image_padding + title_height + class_padding) + class_padding
        
        # Calculate optimal font size based on class name length
        display_name = class_name + strategy_suffix
        font_size = get_optimal_font_size(display_name, n * sample_size)
        #font_size = 40
        font = load_font(font_size)
        
        # Draw class title
        draw.text(
            (start_x + (n * sample_size + (n-1) * image_padding) // 2, start_y),
            display_name, 
            fill='black', 
            anchor='mm', 
            font=font
        )
        
        # Place images in n×n grid
        for img_idx, img_path in enumerate(image_files):
            if img_idx >= NUM_SAMPLES_PER_CLASS:
                break
                
            # Calculate position in the n×n grid
            row = img_idx // n
            col = img_idx % n
            
            # Calculate position for this image
            x = start_x + col * (sample_size + image_padding)
            y = start_y + title_height + row * (sample_size + image_padding)
            
            # Open, resize and paste image
            try:
                with Image.open(img_path) as img:
                    img = img.resize((sample_size, sample_size), Image.Resampling.LANCZOS)
                    background.paste(img, (x, y))
            except Exception as e:
                print(f"Error processing image {img_path}: {e}")
                # Create a placeholder for missing image
                placeholder = Image.new('RGB', (sample_size, sample_size), 'lightgray')
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((sample_size//2, sample_size//2), "Missing", fill='black', anchor='mm')
                background.paste(placeholder, (x, y))
    
    # 如果是密度策略，保存完整目录并清理临时列
    if sample_strategy == 'density':
        save_full_catalog(catalog_output_file)
        catalog = cleanup_temp_columns(catalog)
    
    # Save both PNG and PDF versions
    background.save(f"{output_base}.png", "PNG")
    background.save(f"{output_base}.pdf", "PDF")
    print(f"Grid layout saved to {output_base}.png and {output_base}.pdf")

def create_sequential_layout(classifications, catalog, image_dir, output_base="main_label_samples_sequential", 
                     max_classes=7, rows_per_class=2, sample_strategy='random', debug=False,
                     kde_bandwidth=0.1, kmeans_clusters=None, selection_name=None, force_recompute_density=False,
                     catalog_output_file=None, original_catalog_file=None, r_thd=None):
    """Create a sequential layout where each class has m rows of 10 samples each.
    
    Args:
        rows_per_class: Number of rows per class (m in the context)
        sample_strategy: Strategy for selecting samples ('random', 'centroid', 'density', 'kmeans', 'diverse')
        debug: If True, print detailed sample information
        kde_bandwidth: Bandwidth for kernel density estimation (used with density strategy)
        kmeans_clusters: Number of clusters for K-means strategy (defaults to sample count)
        selection_name: Name of the selection function used (for density caching)
        force_recompute_density: If True, force recomputation of density even if cached values exist
        catalog_output_file: Path to save the updated catalog with density values
        original_catalog_file: Path to the original catalog file for reading complete dataset
        r_thd: Shape radius threshold for filtering samples
    """
    # Sequential layout configuration
    m = rows_per_class  # Number of rows per class
    samples_per_row = 10  # Fixed at 10 samples per row
    NUM_SAMPLES_PER_CLASS = m * samples_per_row
    
    # Get classes (limited to max_classes)
    class_names = list(classifications.keys())
    if len(class_names) > max_classes:
        print(f"Warning: Only showing the first {max_classes} classes (found {len(class_names)}).")
        class_names = class_names[:max_classes]
    
    n_classes = len(class_names)
    
    # Image and spacing configuration
    sample_size = 200  # Base size of each sample image
    image_padding = 5  # Padding between images
    class_padding = 30  # Padding between classes
    title_height = 40   # Height for class names
    
    # Calculate dimensions
    grid_width = samples_per_row * sample_size + (samples_per_row-1) * image_padding + 2 * class_padding
    grid_height = (n_classes * (m * (sample_size + image_padding) + title_height) + 
                  (n_classes - 1) * class_padding + 2 * class_padding)
    
    # Create background
    background = Image.new('RGB', (grid_width, grid_height), 'white')
    draw = ImageDraw.Draw(background)
    
    # Process each class
    current_y = class_padding
    for class_idx, class_name in enumerate(class_names):
        if class_idx >= max_classes:
            break
            
        # Get sample images for this class
        class_indices = classifications[class_name]
        
        # 确保使用Python列表而非NumPy数组，以避免布尔歧义
        class_indices_list = list(class_indices)
        
        # 根据选择的策略获取样本
        strategy_suffix = ""
        if sample_strategy == 'centroid':
            selected_indices = get_centroid_samples(catalog, class_indices_list, NUM_SAMPLES_PER_CLASS)
            strategy_suffix = " (centroid samples)"
        elif sample_strategy == 'density':
            # 先为该类别计算密度
            density_values = compute_class_density(
                catalog, class_indices_list, class_name, 
                umap_cols=['umap_x', 'umap_y'], 
                bandwidth=kde_bandwidth,
                selection_name=selection_name,
                force_recompute=force_recompute_density,
                catalog_output_file=catalog_output_file,
                original_catalog_file=original_catalog_file
            )
            
            # 使用类别内部密度来选择样本
            selected_indices = get_density_samples(
                catalog, class_indices_list, NUM_SAMPLES_PER_CLASS, 
                density_values=density_values,
                selection_name=selection_name,
                force_recompute=force_recompute_density,
                r_thd=r_thd
            )
            strategy_suffix = " (density peaks)"
        elif sample_strategy == 'kmeans':
            selected_indices = get_kmeans_samples(catalog, class_indices_list, NUM_SAMPLES_PER_CLASS, 
                                                n_clusters=kmeans_clusters)
            strategy_suffix = " (k-means representatives)"
        elif sample_strategy == 'diverse':
            selected_indices = get_diverse_samples(catalog, class_indices_list, NUM_SAMPLES_PER_CLASS)
            strategy_suffix = " (diverse samples)"
        else:  # 默认为随机样本
            selected_indices = class_indices_list  # 直接传递所有索引，由sample_images_from_data随机选择
            strategy_suffix = " (random samples)"
        
        # 获取图像文件和实际使用的索引
        image_files, actual_indices = sample_images_from_data(
            selected_indices,
            image_dir, 
            NUM_SAMPLES_PER_CLASS,
            debug,
            catalog,
            class_name
        )
        
        # Calculate optimal font size based on class name length
        display_name = class_name + strategy_suffix
        font_size = min(36, (grid_width // 2) // max(len(display_name), 1))
        #font_size = 48
        font = load_font(font_size)
        
        # Place images in m rows of 10
        for img_idx, img_path in enumerate(image_files):
            if img_idx >= NUM_SAMPLES_PER_CLASS:
                break
            
            # Calculate position
            row = img_idx // samples_per_row
            col = img_idx % samples_per_row
            
            x = class_padding + col * (sample_size + image_padding)
            y = current_y + row * (sample_size + image_padding)
            
            # Open, resize and paste image
            try:
                with Image.open(img_path) as img:
                    img = img.resize((sample_size, sample_size), Image.Resampling.LANCZOS)
                    background.paste(img, (x, y))
            except Exception as e:
                print(f"Error processing image {img_path}: {e}")
                # Create a placeholder for missing image
                placeholder = Image.new('RGB', (sample_size, sample_size), 'lightgray')
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((sample_size//2, sample_size//2), "Missing", fill='black', anchor='mm')
                background.paste(placeholder, (x, y))
        
        # Draw class name horizontally below the images
        text_y = current_y + m * (sample_size + image_padding) + title_height // 2
        draw.text((grid_width // 2, text_y), display_name, 
                 fill='black', anchor='mm', font=font)
        
        # Update y position for next class
        current_y += m * (sample_size + image_padding) + title_height + class_padding
    
    # 如果是密度策略，保存完整目录并清理临时列
    if sample_strategy == 'density':
        save_full_catalog(catalog_output_file)
        catalog = cleanup_temp_columns(catalog)
    
    # Save both PNG and PDF versions
    background.save(f"{output_base}.png", "PNG")
    background.save(f"{output_base}.pdf", "PDF")
    print(f"Sequential layout saved to {output_base}.png and {output_base}.pdf")

def safe_selection(catalog, selection_function):
    """Apply a selection function to catalog with proper error handling."""
    try:
        # First try direct application
        result = selection_function(catalog)
        if not isinstance(result, pd.DataFrame):
            print(f"Warning: Selection function did not return a DataFrame")
            return pd.DataFrame()
        return result
    except Exception as e:
        print(f"Error in selection function: {e}")
        # Fallback approach if direct application fails due to boolean ambiguity
        try:
            # Try with a more explicit filtering approach
            # Get the original function's source code to determine filter condition
            import inspect
            source = inspect.getsource(selection_function)
            
            # Parse out the main query conditions (this is a simplified approach)
            # For pure_sample, we know it calls main_sample and then applies main_label == secondary_label
            if selection_function.__name__ == 'pure_sample':
                # First apply main_sample
                from scripts.utils.target_selection import main_sample
                selection = main_sample(catalog)
                # Then filter for main_label == secondary_label
                selection = selection[selection['main_label'] == selection['secondary_label']]
                return selection
            else:
                # For other functions, return empty DataFrame if direct application fails
                print(f"Could not apply fallback for {selection_function.__name__}")
                return pd.DataFrame()
        except Exception as e2:
            print(f"Error in fallback selection approach: {e2}")
            return pd.DataFrame()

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

def save_yaml_config(config, config_file):
    """Save configuration to a YAML file."""
    try:
        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Configuration saved to {config_file}")
    except Exception as e:
        print(f"Error saving config file: {e}")

def create_combined_layout(
    classifications,
    catalog,
    image_dir,
    output_base="combined_samples",
    sample_strategies=None,
    strategy_titles=None,
    n_per_strategy=5,
    debug=False,
    kde_bandwidth=0.1,
    selection_name=None,
    force_recompute_density=False,
    catalog_output_file=None,
    original_catalog_file=None,
    r_thd=None,
    display_name_map=None,
    selection_secondary_name=None,
    inter_strategy_gap=20,
):
    """Create a layout where each class occupies a single row consisting of
    samples selected by several strategies (random / density / diverse).

    The first *n_per_strategy* images are from the first strategy, the next
    *n_per_strategy* from the second, and so on.
    """

    if not sample_strategies:
        print("No sampling strategies specified – aborting layout generation.")
        return

    sample_strategies = [s.lower() for s in sample_strategies]

    # Handle strategy titles
    if strategy_titles is None or len(strategy_titles) != len(sample_strategies):
        if strategy_titles is not None and len(strategy_titles) != len(sample_strategies):
            print("Warning: --strategy_titles length does not match --sample_strategies; falling back to strategy names")
        strategy_titles = sample_strategies

    # Hyper-parameters for drawing
    sample_size = 200  # Thumbnail size (square)
    image_padding = 0  # Remove gaps between images within a strategy group
    class_padding = 10  # Vertical space between class rows
    title_height = 0  # No per-class title row (handled by label block on the left)

    # Height reserved for the strategy titles at the very top
    strategy_title_height = 40

    total_samples_per_class = n_per_strategy * len(sample_strategies)

    # Font for computing label width
    # base_font = load_font(36)
    # edit this for title font
    base_font = load_font(48)
    title_font = base_font  # Reuse for strategy titles
    dummy_draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))

    # Helper to convert literal "\n" to actual newline
    def _nl(txt):
        return txt.replace("\\n", "\n")

    # Font for computing label width
    def _nl(txt):
        return txt.replace("\\n", "\n")

    # Compute label block width
    label_block_width = 0
    for cls in classifications.keys():
        disp_key = cls
        if display_name_map:
            if cls in display_name_map:
                disp_key = cls
            elif cls.startswith('secondary_') and cls[len('secondary_'):] in display_name_map:
                disp_key = cls[len('secondary_'):]
        disp_raw = display_name_map.get(disp_key, cls) if display_name_map else cls
        disp = _nl(disp_raw)
        bbox = dummy_draw.multiline_textbbox((0, 0), disp, font=base_font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        label_block_width = max(label_block_width, w)
    label_block_width += 20  # small padding around label area

    # Width of one strategy block (including intra-image paddings)
    per_strategy_width = n_per_strategy * sample_size + (n_per_strategy - 1) * image_padding

    canvas_width = (
        label_block_width
        + len(sample_strategies) * per_strategy_width
        + (len(sample_strategies) - 1) * inter_strategy_gap
    )

    row_height = sample_size  # each class occupies one image height
    canvas_height = (
        strategy_title_height
        + len(classifications) * row_height
        + (len(classifications) + 1) * class_padding
    )

    background = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(background)

    # -------------------------------------------------------------
    # Draw strategy titles (single row across the top)
    # -------------------------------------------------------------
    for idx_s, title in enumerate(strategy_titles):
        center_x = (
            label_block_width
            + idx_s * (per_strategy_width + inter_strategy_gap)
            + per_strategy_width / 2
        )
        draw.text(
            (center_x, strategy_title_height / 2),
            title,
            fill="black",
            anchor="mm",
            font=title_font,
        )

    current_y = strategy_title_height + class_padding

    for class_name, class_indices in classifications.items():
        class_indices_list = list(class_indices)

        # Draw title
        disp_raw = display_name_map.get(class_name, class_name) if display_name_map else class_name
        disp = _nl(disp_raw)
        bbox = dummy_draw.multiline_textbbox((0, 0), disp, font=base_font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        display_name = disp

        # Center vertically beside images
        name_y_center = current_y + sample_size // 2
        draw.multiline_text((label_block_width // 2, name_y_center), display_name, fill="black", anchor="mm", font=base_font, align='center')

        y_images = current_y
        x_cursor = label_block_width  # start right after label block

        for idx_strategy, strategy in enumerate(sample_strategies):
            if strategy == "random":
                selected_indices = class_indices_list
            elif strategy == "density":
                # Determine proper selection name for density column
                if class_name.startswith("secondary_"):
                    sel_name_for_density = selection_secondary_name
                    secondary_flag = True
                else:
                    sel_name_for_density = selection_name
                    secondary_flag = False

                density_vals = compute_class_density(
                    catalog,
                    class_indices_list,
                    class_name,
                    umap_cols=["umap_x", "umap_y"],
                    bandwidth=kde_bandwidth,
                    selection_name=sel_name_for_density,
                    force_recompute=force_recompute_density,
                    catalog_output_file=catalog_output_file,
                    original_catalog_file=original_catalog_file,
                    is_secondary=secondary_flag
                )
                selected_indices = get_density_samples(
                    catalog,
                    class_indices_list,
                    n_per_strategy,
                    density_values=density_vals,
                    selection_name=sel_name_for_density,
                    force_recompute=force_recompute_density,
                    r_thd=r_thd,
                    is_secondary=secondary_flag
                )
            elif strategy == "diverse":
                selected_indices = get_diverse_samples(catalog, class_indices_list, n_per_strategy)
            else:
                print(f"Unknown strategy '{strategy}'; falling back to random.")
                selected_indices = class_indices_list

            # Retrieve images
            img_paths, img_indices_found = sample_images_from_data(
                selected_indices,
                image_dir,
                n_per_strategy,
                debug,
                catalog,
                class_name
            )

            # ensure indices list matches paths length
            while len(img_paths) < n_per_strategy:
                img_paths.append(None)
                img_indices_found.append(None)

            # Draw images for this strategy
            for idx_img, img_path in enumerate(img_paths):
                idx_val = img_indices_found[idx_img] if idx_img < len(img_indices_found) else None
                if img_path and os.path.exists(img_path):
                    try:
                        with Image.open(img_path) as img:
                            img = img.resize((sample_size, sample_size), Image.Resampling.LANCZOS)
                            # Overlay index label if available
                            if idx_val is not None:
                                overlay = ImageDraw.Draw(img)
                                # edit this for index label font
                                #label_font = load_font(24)
                                label_font = load_font(40)
                                txt = str(idx_val)
                                bbox_txt = overlay.textbbox((0, 0), txt, font=label_font)
                                tw = bbox_txt[2] - bbox_txt[0]
                                th = bbox_txt[3] - bbox_txt[1]
                                pad = 4
                                overlay.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill='black')
                                overlay.text((pad, pad), txt, font=label_font, fill='white')
                            background.paste(img, (x_cursor, y_images))
                    except Exception as e:
                        print(f"Error processing image {img_path}: {e}")
                        placeholder = Image.new("RGB", (sample_size, sample_size), "lightgray")
                        if idx_val is not None:
                            ph_draw = ImageDraw.Draw(placeholder)
                            ph_draw.text((5,5), str(idx_val), fill='black')
                        background.paste(placeholder, (x_cursor, y_images))
                else:
                    placeholder = Image.new("RGB", (sample_size, sample_size), "lightgray")
                    if idx_val is not None:
                        ph_draw = ImageDraw.Draw(placeholder)
                        ph_draw.text((5,5), str(idx_val), fill='black')
                    background.paste(placeholder, (x_cursor, y_images))

                x_cursor += sample_size + image_padding

            # Add extra gap between strategy groups (except after last group)
            if idx_strategy < len(sample_strategies) - 1:
                x_cursor += inter_strategy_gap

        # Move to next class row
        current_y += sample_size + class_padding

    # Save
    background.save(f"{output_base}.png", "PNG")
    background.save(f"{output_base}.pdf", "PDF")
    print(f"Combined layout saved to {output_base}.png and {output_base}.pdf")

def main():
    parser = argparse.ArgumentParser(description='Visualize galaxy samples by main_label and UMAP distributions')
    parser.add_argument('--catalog_file', help='Path to the catalog file with UMAP coordinates', default='data/merged_main_classifications_with_umap.csv')
    parser.add_argument('--selection_module', help='Path to selection module', default='scripts/utils/target_selection.py')
    parser.add_argument('--selection', help='Selection function to use for main-label categories', required=False)
    parser.add_argument('--selection_secondary', help='Selection function to use for secondary-label categories', default='main_sample')
    parser.add_argument('--image_dir', help='Directory containing image files', default='data/BGS_ALL_jpg_128')
    parser.add_argument('--output_prefix', default='main_label', help='Prefix for output files')
    parser.add_argument('--max_classes', type=int, default=7, help='Maximum number of classes to visualize')
    parser.add_argument('--catalog_output_file', help='Path to the output catalog file with density values', default='data/main_catalog.csv')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed for reproducibility')
    # UMAP可视化控制参数
    parser.add_argument('--figure_width', type=float, default=None, help='Figure width in inches for UMAP plot')
    parser.add_argument('--figure_height', type=float, default=None, help='Figure height in inches for UMAP plot')
    parser.add_argument('--umap_layout_cols', type=int, default=2, help='Number of columns in the UMAP plot grid')
    parser.add_argument('--umap_spacing_w', type=float, default=0.3, help='Width spacing between UMAP subplots')
    parser.add_argument('--umap_spacing_h', type=float, default=0.4, help='Height spacing between UMAP subplots')
    parser.add_argument('--umap_dpi', type=int, default=300, help='DPI for UMAP figure output')
    parser.add_argument('--umap_alpha', type=float, default=0.5, help='Alpha (transparency) value for UMAP data points (0.0-1.0)')
    
    # 采样策略控制（可指定多个）
    parser.add_argument('--sample_strategies', nargs='+', default=['random', 'density', 'diverse'],
                        help='List of sampling strategies to combine per class (e.g. random density diverse)')

    # 每组采样策略列顶部显示的标题（与 sample_strategies 顺序一致，缺省时使用采样策略名称）
    parser.add_argument('--strategy_titles', nargs='+', default=None,
                        help='Titles to display above each sampling-strategy column; order must match --sample_strategies')

    # 每种策略的样本数量
    parser.add_argument('--samples_per_strategy', type=int, default=5,
                        help='Number of samples per strategy per class (n)')

    # 保留旧参数以保持兼容但已废弃
    parser.add_argument('--layout', choices=['combined'], default='combined',
                        help='(Deprecated) Only "combined" layout is supported in this version')

    # 保持参数但功能迁移
    parser.add_argument('--grid_size', type=int, default=3, help='(Deprecated) Alias for --samples_per_strategy')
    parser.add_argument('--rows_per_class', type=int, default=2, help='(Deprecated) No longer used')

    parser.add_argument('--kde_bandwidth', type=float, default=0.1,
                        help='Bandwidth for kernel density estimation (used with density strategy)')
    parser.add_argument('--kmeans_clusters', type=int, default=None,
                        help='(Deprecated) Not used in combined layout')

    # r_thd 参数：仅针对 density 采样时生效
    parser.add_argument('--r_thd', type=float, default=None,
                        help='When set, keep only samples with shape_r greater than this threshold in density sampling')

    parser.add_argument('--force_recompute_density', action='store_true',
                        help='Force recomputation of density values even if cached values exist')

    parser.add_argument('--debug', action='store_true', help='Enable debug mode to print detailed sample information')

    # 类别顺序控制
    parser.add_argument('--class_order', nargs='+', default=None,
                        help='Specify the order of classes to display (e.g., "smooth barred_spirals ...")')

    # YAML 配置
    parser.add_argument('--config', help='YAML config file to load settings from')
    parser.add_argument('--save_config', help='Save current settings to YAML config file')

    # 类别显示名称映射文件（YAML/JSON）；如未指定可在 --config 中直接提供 display_name_map 字典
    parser.add_argument('--display_name_map_file', help='YAML/JSON file that maps original class names to display names')

    args = parser.parse_args()
    
    # 如果指定了配置文件，从中加载设置
    if args.config:
        loaded_cfg = load_yaml_config(args.config)
        if 'n_per_strategy' in loaded_cfg and loaded_cfg['n_per_strategy'] is not None:
            args.samples_per_strategy = loaded_cfg['n_per_strategy']
        # 更新参数（只更新配置文件中指定的参数）
        for key, value in loaded_cfg.items():
            if hasattr(args, key) and value is not None:
                setattr(args, key, value)
        if isinstance(loaded_cfg.get('display_name_map'), dict):
            args.display_name_map = loaded_cfg['display_name_map']
        else:
            args.display_name_map = None
    
    # 若提供了 display_name_map_file，加载到 args.display_name_map
    if args.display_name_map_file and os.path.exists(args.display_name_map_file):
        try:
            with open(args.display_name_map_file, 'r') as f:
                import json, yaml as _yaml
                if args.display_name_map_file.endswith('.json'):
                    args.display_name_map = json.load(f)
                else:
                    args.display_name_map = _yaml.safe_load(f)
        except Exception as e:
            print(f"Error loading display_name_map_file: {e}")
            args.display_name_map = None
    
    # 将当前设置保存到配置文件（如果指定）
    if args.save_config:
        # 创建设置字典
        config = {
            'catalog_file': args.catalog_file,
            'selection_module': args.selection_module,
            'selection': args.selection,
            'selection_secondary': args.selection_secondary,
            'image_dir': args.image_dir,
            'output_prefix': args.output_prefix,
            'max_classes': args.max_classes,
            'figure_width': args.figure_width,
            'figure_height': args.figure_height,
            'umap_layout_cols': args.umap_layout_cols,
            'umap_spacing_w': args.umap_spacing_w,
            'umap_spacing_h': args.umap_spacing_h,
            'umap_dpi': args.umap_dpi,
            'umap_alpha': args.umap_alpha,
            'random_seed': args.random_seed,
            'layout': args.layout,
            'grid_size': args.grid_size,
            'rows_per_class': args.rows_per_class,
            'sample_strategies': args.sample_strategies,
            'strategy_titles': args.strategy_titles,
            'kde_bandwidth': args.kde_bandwidth,
            'kmeans_clusters': args.kmeans_clusters,
            'force_recompute_density': args.force_recompute_density,
            'class_order': args.class_order,
            'debug': args.debug,
            'r_thd': args.r_thd,
            'display_name_map': getattr(args, 'display_name_map', None),
            'selection_secondary': args.selection_secondary
        }
        save_yaml_config(config, args.save_config)
        if not args.selection:  # 如果只是保存配置，无需继续执行
            return
    
    # 检查是否提供了必要的selection参数
    if not args.selection:
        print("Error: No selection function specified. Use --selection or provide it in the config file.")
        return
    
    # 设置随机种子
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # 检查目录和文件是否存在
    if not os.path.exists(args.catalog_file):
        print(f"Error: Catalog file not found: {args.catalog_file}")
        return
    
    if not os.path.exists(args.image_dir):
        print(f"Error: Image directory not found: {args.image_dir}")
        return
    
    if not os.path.exists(args.selection_module):
        print(f"Error: Selection module not found: {args.selection_module}")
        return
    
    # Load catalog
    try:
        print(f"Loading catalog from {args.catalog_file}")
        catalog = load_catalog_with_umap(args.catalog_file)
    except Exception as e:
        print(f"Error loading catalog: {e}")
        return
    
    # Load selection functions
    try:
        print(f"Loading selection functions from {args.selection_module}")
        selection_functions = load_functions_from_module(args.selection_module)
    except Exception as e:
        print(f"Error loading selection functions: {e}")
        return
    
    # Check if requested selection function is available
    if args.selection not in selection_functions:
        print(f"Error: Selection function '{args.selection}' not found")
        print("Available selection functions:", get_available_functions(selection_functions))
        return
    
    # 检查 secondary 选择函数是否可用
    if args.selection_secondary not in selection_functions:
        print(f"Error: Secondary selection function '{args.selection_secondary}' not found")
        print("Available selection functions:", get_available_functions(selection_functions))
        return

    # Apply selections separately
    try:
        print(f"\nApplying MAIN selection: {args.selection}")
        selected_df_main = safe_selection(catalog, selection_functions[args.selection])
        if selected_df_main.empty:
            print("No points selected with main selection function")
            return
        print(f"Main selection picked {len(selected_df_main)} points")

        print(f"Applying SECONDARY selection: {args.selection_secondary}")
        selected_df_sec = safe_selection(catalog, selection_functions[args.selection_secondary])
        if selected_df_sec.empty:
            print("No points selected with secondary selection function (will skip secondary categories)")

        # Build catalogs
        selected_catalog_main = catalog[catalog['index'].isin(selected_df_main['index'].values)].copy()
        selected_catalog_sec = catalog[catalog['index'].isin(selected_df_sec['index'].values)].copy() if not selected_df_sec.empty else pd.DataFrame(columns=catalog.columns)

        # Combined catalog for downstream density / debug uses
        combined_catalog = pd.concat([selected_catalog_main, selected_catalog_sec], ignore_index=True).drop_duplicates(subset='index')
    except Exception as e:
        print(f"Error applying selections: {e}")
        return
    
    # Get unique main_labels in the selected subset
    try:
        unique_main_labels = get_unique_main_labels(selected_catalog_main)
        if not unique_main_labels:
            print("No main_labels found in selected subset")
            return
            
        print(f"Found {len(unique_main_labels)} unique main_labels in selected subset: {unique_main_labels}")
    except Exception as e:
        print(f"Error getting main_labels: {e}")
        return
    
    # Get classification functions for main_labels
    try:
        main_label_classifications = get_main_label_classifications()
    except Exception as e:
        print(f"Error loading classification functions: {e}")
        return
    
    # Apply classifications to selected subset
    classifications = {}
    for class_name, class_func in main_label_classifications.items():
        if class_name in unique_main_labels:
            try:
                result = class_func(selected_catalog_main)
                if isinstance(result, pd.DataFrame) and not result.empty:
                    indices = result['index'].values
                    if len(indices) > 0:
                        classifications[class_name] = indices
                        print(f"Class '{class_name}': {len(indices)} samples")
                    else:
                        print(f"Class '{class_name}': No samples found")
                else:
                    print(f"Class '{class_name}': No valid results")
            except Exception as e:
                print(f"Error processing class '{class_name}': {e}")
    
    # 对类别进行排序
    if args.class_order:
        # 使用用户指定的顺序
        ordered_classifications = {}
        for class_name in args.class_order:
            if class_name in classifications:
                ordered_classifications[class_name] = classifications[class_name]
            else:
                print(f"Warning: Specified class '{class_name}' not found in selected data")
        
        # 添加任何未在 class_order 中指定但存在于数据中的类别
        for class_name, indices in classifications.items():
            if class_name not in ordered_classifications:
                ordered_classifications[class_name] = indices
        
        classifications = ordered_classifications
    else:
        # 如果没有指定顺序，按样本数量从多到少排序（默认行为）
        classifications = dict(sorted(
            classifications.items(),
            key=lambda item: len(item[1]),
            reverse=True
        ))
    
    # Limit to max_classes
    if len(classifications) > args.max_classes:
        # Keep only the first max_classes classes
        classifications = dict(list(classifications.items())[:args.max_classes])
    
    if not classifications:
        print("No valid classifications found in the selected subset")
        return
    
    # Trim to max_classes for main label categories only
    main_class_items = list(classifications.items())
    if len(main_class_items) > args.max_classes:
        main_class_items = main_class_items[:args.max_classes]
    classifications_main = dict(main_class_items)

    # ------------------------------------------------------------------
    # Append secondary label categories 'mergers' and 'pair_group'
    # ------------------------------------------------------------------
    sec_mergers = selected_catalog_sec[selected_catalog_sec['secondary_label'] == 'mergers']['index'].values if not selected_catalog_sec.empty else []
    if len(sec_mergers) > 0:
        classifications_main['secondary_mergers'] = sec_mergers

    sec_pair = selected_catalog_sec[selected_catalog_sec['secondary_label'] == 'pair_group']['index'].values if not selected_catalog_sec.empty else []
    if len(sec_pair) > 0:
        classifications_main['secondary_pair_group'] = sec_pair

    if not classifications_main:
        print("No valid classifications found in the selected subset")
        return

    # Determine samples_per_strategy (priority: explicit flag, else grid_size)
    n_per_strategy = args.samples_per_strategy if args.samples_per_strategy else args.grid_size

    # Create combined layout
    try:
        print("\nCreating combined layout with strategies:", args.sample_strategies)
        create_combined_layout(
            classifications_main,
            combined_catalog,
            args.image_dir,
            f"{args.output_prefix}_combined_samples",
            sample_strategies=args.sample_strategies,
            strategy_titles=args.strategy_titles,
            n_per_strategy=n_per_strategy,
            debug=args.debug,
            kde_bandwidth=args.kde_bandwidth,
            selection_name=args.selection,
            force_recompute_density=args.force_recompute_density,
            catalog_output_file=args.catalog_output_file,
            original_catalog_file=args.catalog_file,
            r_thd=args.r_thd,
            display_name_map=getattr(args, 'display_name_map', None),
            selection_secondary_name=args.selection_secondary
        )
    except Exception as e:
        print(f"Error creating combined layout: {e}")

    # If density strategy used, ensure full catalog saved and temp columns cleaned
    if 'density' in [s.lower() for s in args.sample_strategies]:
        save_full_catalog(args.catalog_output_file)
        cleanup_temp_columns(selected_catalog_main)

if __name__ == "__main__":
    main() 