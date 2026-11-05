import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import argparse
from pathlib import Path
import matplotlib.gridspec as gridspec
import io
import random

def read_h5_file(h5_path):
    """Read indices and scores from H5 file"""
    with h5py.File(h5_path, "r") as data:
        # Print available keys in the file for debugging
        print("Available keys in H5 file:")
        for key in data.keys():
            print(f"  {key}: {data[key].shape}")
        
        # Check if 'indices' and 'scores' exist
        if 'indices' not in data or 'scores' not in data:
            raise ValueError("H5 file must contain 'indices' and 'scores' datasets")
        
        indices = data['indices'][:]
        scores = data['scores'][:]
        
    return indices, scores

def sort_by_scores(indices, scores):
    """Sort indices by scores in descending order"""
    # Sort indices by scores in descending order (high to low)
    sorted_idx = np.argsort(-scores)
    sorted_indices = indices[sorted_idx]
    sorted_scores = scores[sorted_idx]
    
    return sorted_indices, sorted_scores

def get_quantile_points(sorted_scores):
    """Get sample indices at score and sample count quantiles"""
    total_samples = len(sorted_scores)
    
    # Sample quantile points (25%, 50%, 75%)
    sample_quantile_indices = [
        int(total_samples * 0.25),
        int(total_samples * 0.5),
        int(total_samples * 0.75)
    ]
    
    # Score quantile points (fixed at 0.25, 0.5, 0.75)
    score_thresholds = [0.25, 0.5, 0.75]
    score_quantile_indices = []
    
    for threshold in score_thresholds:
        # Find index where score is closest to threshold
        closest_idx = np.argmin(np.abs(sorted_scores - threshold))
        score_quantile_indices.append(closest_idx)
    
    # Also add indices for highest and lowest scores
    extremes_indices = [0, total_samples-1]
    
    # Combine all points of interest
    poi_indices = sample_quantile_indices + score_quantile_indices + extremes_indices
    
    # Remove duplicates and sort
    poi_indices = sorted(list(set(poi_indices)))
    
    return poi_indices

def get_sample_around_point(sorted_indices, point_idx, num_samples=5):
    """Get N samples around a specific index point"""
    total_samples = len(sorted_indices)
    
    # Calculate start index, ensuring we don't go out of bounds
    start_idx = max(0, point_idx - num_samples // 2)
    
    # Adjust if we're near the end
    if start_idx + num_samples > total_samples:
        start_idx = max(0, total_samples - num_samples)
    
    # Get the indices
    sample_indices = sorted_indices[start_idx:start_idx + num_samples]
    
    return sample_indices

# Add a compatibility function for text measurements
def get_text_width(draw, text, font):
    """
    Get text width in a way that's compatible with different PIL versions
    """
    # Try different methods depending on PIL version
    try:
        # For newer PIL versions (9.2.0+)
        return draw.textlength(text, font=font)
    except AttributeError:
        try:
            # For medium-age PIL versions
            return draw.textsize(text, font=font)[0]
        except AttributeError:
            # For newest PIL versions (10.0.0+)
            return font.getlength(text)

# Add a compatibility function for image resizing
def resize_image(img, size):
    """
    Resize image in a way that's compatible with different PIL versions
    """
    try:
        # Try with LANCZOS (newer versions)
        return img.resize(size, Image.LANCZOS)
    except AttributeError:
        try:
            # Try with ANTIALIAS (older versions)
            return img.resize(size, Image.ANTIALIAS)
        except AttributeError:
            # Fallback to BILINEAR (should work on all versions)
            return img.resize(size, Image.BILINEAR)

def create_images_grid(sample_points, sorted_indices, sorted_scores, img_path):
    """Create a grid of images from the sample points"""
    # Constants for image layout
    img_width = 128  # Smaller images to fit 5 per group
    img_height = 128
    grid_cols = 10  # 10 images per row: 2 groups of 5 images
    grid_rows = 4   # 4 rows
    text_height = 25
    text_opacity = 150
    group_samples = 5  # 5 images per group
    
    # We need 8 points of interest (2 groups per row × 4 rows)
    # Select 8 points of interest if we have more or pad if we have less
    if len(sample_points) != 8:
        # Prioritize extremes (highest/lowest) and middle quantiles
        priorities = []
        total_samples = len(sorted_indices)
        
        for i, point in enumerate(sample_points):
            # Highest priority for extremes
            if point == 0 or point == total_samples - 1:
                priorities.append((i, 0))  # 0 is highest priority
            # Second priority for sample quantiles
            elif point in [int(total_samples * 0.25), int(total_samples * 0.5), int(total_samples * 0.75)]:
                priorities.append((i, 1))
            # Third priority for score quantiles
            elif any(np.abs(sorted_scores[point] - threshold) < 0.01 for threshold in [0.25, 0.5, 0.75]):
                priorities.append((i, 2))
            # Lowest priority for other points
            else:
                priorities.append((i, 3))
        
        # Sort by priority (lower number = higher priority)
        priorities.sort(key=lambda x: x[1])
        
        if len(sample_points) > 8:
            # Take the 8 highest priority indices
            selected_indices = [sample_points[p[0]] for p in priorities[:8]]
            sample_points = sorted(selected_indices)
        else:
            # Pad with additional points if we have fewer than 8
            # Start with the existing points
            selected_indices = [sample_points[p[0]] for p in priorities]
            
            # Add additional points from the score distribution
            # (evenly spaced between min and max)
            needed_points = 8 - len(selected_indices)
            if needed_points > 0:
                step = (total_samples - 1) / (needed_points + 1)
                for i in range(1, needed_points + 1):
                    new_idx = int(i * step)
                    if new_idx not in selected_indices:
                        selected_indices.append(new_idx)
            
            sample_points = sorted(selected_indices)
    
    # Calculate total size for the image grid
    total_width = grid_cols * img_width  # 10 columns total (2 groups of 5)
    total_height = grid_rows * img_height
    
    # Create a blank canvas
    grid_img = Image.new('RGB', (total_width, total_height), color='white')
    
    # Try to load a font (fallback to default if not available)
    try:
        #font = ImageFont.truetype("Arial Bold", 14)
        font = ImageFont.truetype("Arial Bold", 18)
        print("Font loaded successfully")
    except IOError:
        try:
            #font = ImageFont.truetype("Arial", 14)
            font = ImageFont.truetype("Arial", 18)
        except IOError:
            print("Error loading font")
            font = ImageFont.load_default()
    
    # Storage for labels to be drawn later
    labels_to_draw = []
    
    # First pass: place all images in the grid (8 groups of 5 images each)
    for group_idx, point_idx in enumerate(sample_points):
        # Calculate row and column positions
        # Groups 0-3 go in the left column, 4-7 in the right column
        row_idx = group_idx % 4
        col_group = group_idx // 4  # 0 for left column, 1 for right column
        
        # Get 5 samples around this point
        samples = get_sample_around_point(sorted_indices, point_idx, group_samples)
        
        # Generate category name based on point type
        sample_percent = (point_idx / len(sorted_indices)) * 100
        score_value = sorted_scores[point_idx]
        
        if point_idx == 0:
            category = f"Top Score: {score_value:.3f}"
        elif point_idx == len(sorted_indices) - 1:
            category = f"Bottom Score: {score_value:.3f}"
        else:
            # Determine if this is a sample quantile or score quantile point
            is_sample_quantile = any(abs(sq - sample_percent) < 1 for sq in [25, 50, 75])
            is_score_quantile = any(abs(sq - score_value) < 0.01 for sq in [0.25, 0.5, 0.75])
            
            if is_sample_quantile:
                category = f"Sample {sample_percent:.1f}%: Score {score_value:.3f}"
            elif is_score_quantile:
                category = f"Score {score_value:.3f}: Sample {sample_percent:.1f}%"
            else:
                category = f"Index {point_idx}: Score {score_value:.3f}"
        
        # Calculate the base x position for this group
        base_x = col_group * (group_samples * img_width)
        base_y = row_idx * img_height
        
        # Add label information
        labels_to_draw.append({
            'category': category,
            'x': base_x,
            'y': base_y,
            'width': img_width
        })
        
        # Place images in the group
        for img_idx, sample_idx in enumerate(samples):
            x = base_x + img_idx * img_width
            y = base_y
            
            # Image filename
            img_filename = os.path.join(img_path, f"{sample_idx}.jpg")
            
            if os.path.exists(img_filename):
                try:
                    img = Image.open(img_filename)
                    img = resize_image(img, (img_width, img_height))
                    grid_img.paste(img, (x, y))
                except Exception as e:
                    print(f"Error loading image {img_filename}: {e}")
                    placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                    draw_placeholder = ImageDraw.Draw(placeholder)
                    draw_placeholder.text((img_width//2-15, img_height//2), "Error", fill="red", font=font)
                    grid_img.paste(placeholder, (x, y))
            else:
                # Create placeholder for missing image
                placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((img_width//2-15, img_height//2), "No Image", fill="red", font=font)
                grid_img.paste(placeholder, (x, y))
    
    # Second pass: draw all labels on top of images
    draw = ImageDraw.Draw(grid_img)
    
    for label_info in labels_to_draw:
        category = label_info['category']
        x = label_info['x']
        y = label_info['y']
        base_width = label_info['width'] * group_samples  # Span across all images in the group
        
        # Calculate text width to make label adaptive
        text_width = get_text_width(draw, category, font)
        # Add padding
        text_width += 10  # 5px padding on each side
        
        # Make sure text_width is at least 60px and at most group width
        text_width = max(60, min(base_width, text_width))
        
        # Create semi-transparent background for text
        overlay = Image.new('RGBA', (int(text_width), text_height), (0, 0, 0, text_opacity))
        
        # Create a temporary draw object for the overlay
        overlay_draw = ImageDraw.Draw(overlay)
        # Draw the text on the overlay
        overlay_draw.text((5, 2), category, fill="white", font=font)
        
        # Paste the overlay onto the main image
        grid_img.paste(overlay, (x, y), overlay)
    
    return grid_img

def create_evenly_spaced_grid(sorted_indices, sorted_scores, img_path):
    """Create a 10x10 grid of images evenly spaced throughout the score distribution"""
    # Constants for image layout
    img_width = 128
    img_height = 128
    grid_rows = 10
    grid_cols = 10
    total_samples = len(sorted_indices)
    
    # Calculate total size for the image grid
    total_width = grid_cols * img_width
    total_height = grid_rows * img_height
    
    # Create a blank canvas
    grid_img = Image.new('RGB', (total_width, total_height), color='white')
    
    # Try to load a font
    try:
        #font = ImageFont.truetype("Arial Bold", 14)
        font = ImageFont.truetype("Arial Bold", 18)
        print("Font loaded successfully")
    except IOError:
        try:
            #font = ImageFont.truetype("Arial", 14)
            font = ImageFont.truetype("Arial", 18)
            print("Font loaded successfully")
        except IOError:
            font = ImageFont.load_default()
    
    # Select 100 evenly spaced indices
    if total_samples >= 100:
        # If we have enough samples, select evenly spaced indices
        step = total_samples / 100
        selected_indices = [sorted_indices[min(int(i * step), total_samples - 1)] for i in range(100)]
        selected_scores = [sorted_scores[min(int(i * step), total_samples - 1)] for i in range(100)]
    else:
        # If we don't have enough samples, use all of them and duplicate as needed
        selected_indices = np.tile(sorted_indices, (100 // total_samples + 1))[:100]
        selected_scores = np.tile(sorted_scores, (100 // total_samples + 1))[:100]
    
    # Place images in the grid
    for i in range(100):
        row = i // grid_cols
        col = i % grid_cols
        
        x = col * img_width
        y = row * img_height
        
        # Get sample index and score
        sample_idx = selected_indices[i]
        score = selected_scores[i]
        
        # Image filename
        img_filename = os.path.join(img_path, f"{sample_idx}.jpg")
        
        if os.path.exists(img_filename):
            try:
                img = Image.open(img_filename)
                img = resize_image(img, (img_width, img_height))
                
                # Draw score on the image
                draw = ImageDraw.Draw(img)
                score_text = f"{score:.3f}"
                
                # Create semi-transparent background for text
                text_width = get_text_width(draw, score_text, font) + 10
                text_height = 20
                text_overlay = Image.new('RGBA', (int(text_width), text_height), (0, 0, 0, 150))
                
                # Draw text on overlay
                overlay_draw = ImageDraw.Draw(text_overlay)
                overlay_draw.text((5, 2), score_text, fill="white", font=font)
                
                # Paste the image and overlay
                grid_img.paste(img, (x, y))
                grid_img.paste(text_overlay, (x, y), text_overlay)
                
            except Exception as e:
                print(f"Error loading image {img_filename}: {e}")
                placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((img_width//2-15, img_height//2), "Error", fill="red", font=font)
                draw_placeholder.text((img_width//2-30, img_height//2+20), f"{score:.3f}", fill="red", font=font)
                grid_img.paste(placeholder, (x, y))
        else:
            # Create placeholder for missing image
            placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
            draw_placeholder = ImageDraw.Draw(placeholder)
            draw_placeholder.text((img_width//2-15, img_height//2), "No Image", fill="red", font=font)
            draw_placeholder.text((img_width//2-30, img_height//2+20), f"{score:.3f}", fill="red", font=font)
            grid_img.paste(placeholder, (x, y))
    
    # Add title at the top
    draw = ImageDraw.Draw(grid_img)
    title = "10x10 Grid of Evenly Spaced Samples by Score (High to Low)"
    title_width = get_text_width(draw, title, font)
    
    # Create semi-transparent background for title
    title_bg_width = title_width + 20
    title_bg_height = 30
    title_overlay = Image.new('RGBA', (int(title_bg_width), title_bg_height), (0, 0, 0, 150))
    
    # Draw title on overlay
    title_draw = ImageDraw.Draw(title_overlay)
    title_draw.text((10, 5), title, fill="white", font=font)
    
    # Paste title overlay centered at the top - ensure integer coordinates
    title_x = int((total_width - title_bg_width) // 2)
    grid_img.paste(title_overlay, (title_x, 10), title_overlay)
    
    return grid_img

def create_score_curve_plot(sorted_scores, title=None, threshold=None, auto_precision=None, auto_recall=None, auto_f1=None):
    """Create a matplotlib plot of the score curve and return as PIL Image"""
    # Create figure
    fig, ax = plt.figure(figsize=(10, 5)), plt.gca()
    fontsize = 18
    # Plot the curve
    x = np.arange(len(sorted_scores))
    ax.plot(x, sorted_scores, 'b-', linewidth=2)
    
    # Set labels and title
    ax.set_xlabel('Sample Index', fontsize=fontsize)
    ax.set_ylabel('Score', fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize)
    
    # Use custom title if provided, otherwise use default
    if title:
        ax.set_title(title, fontsize=fontsize)
    else:
        ax.set_title('Sorted Scores Distribution with Quantile Markers', fontsize=fontsize)
    
    # Calculate quantiles
    total_samples = len(sorted_scores)
    
    # Sample quantiles (25%, 50%, 75%)
    sample_quantiles = [int(total_samples * q) for q in [0.25, 0.5, 0.75]]
    sample_quantile_scores = [sorted_scores[idx] for idx in sample_quantiles]
    
    # Score quantiles (0.25, 0.5, 0.75)
    score_thresholds = [0.25, 0.5, 0.75]
    score_quantile_indices = []
    
    for threshold_val in score_thresholds:
        closest_idx = np.argmin(np.abs(sorted_scores - threshold_val))
        score_quantile_indices.append(closest_idx)
    
    # Draw sample quantile lines (vertical)
    for i, (idx, score) in enumerate(zip(sample_quantiles, sample_quantile_scores)):
        ax.axvline(x=idx, color='r', linestyle='--', alpha=0.7)
        
    #     # Position label at BOTTOM LEFT of intersection point
    #     ax.text(idx-20, score-0.05, f"{(i+1)*25}%: {score:.3f}", color='r', 
    #              ha='right', va='top', fontweight='bold', fontsize=fontsize,
    #              bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
        
    #     ax.scatter(idx, score, color='r', s=50, zorder=5)
    
    # Draw score quantile lines (horizontal)
    for i, (threshold_val, idx) in enumerate(zip(score_thresholds, score_quantile_indices)):
        ax.axhline(y=threshold_val, color='g', linestyle='--', alpha=0.7)
        
        # Position label at TOP RIGHT of intersection point
        ax.text(idx+20, threshold_val+0.02, f"{threshold_val}: {idx}", color='g', 
                 ha='left', va='bottom', fontweight='bold', fontsize=fontsize,
                 bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
        
        ax.scatter(idx, threshold_val, color='g', s=50, zorder=5)
    
    # Highlight highest and lowest scores
    # ax.scatter(0, sorted_scores[0], color='purple', s=80, zorder=5, marker='*')
    # ax.text(5, sorted_scores[0], f"Max: {sorted_scores[0]:.3f}", color='purple', fontweight='bold', fontsize=fontsize,
    #          bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
    
    # ax.scatter(total_samples-1, sorted_scores[-1], color='purple', s=80, zorder=5, marker='*')
    # ax.text(total_samples-60, sorted_scores[-1], f"Min: {sorted_scores[-1]:.3f}", color='purple', fontweight='bold', fontsize=fontsize,
    #          bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
    
    # Draw custom threshold line if provided
    if threshold is not None:
        # Find the index where scores cross this threshold
        threshold_idx = np.searchsorted(sorted_scores[::-1], threshold)
        threshold_idx = total_samples - threshold_idx
        
        # Count samples above and below threshold
        samples_above = threshold_idx
        samples_below = total_samples - threshold_idx
        
        # Draw blue horizontal line with custom dash style (different from other dashed lines)
        # Use a dash-dot-dash pattern that's distinctive
        ax.axhline(y=threshold, color='blue', linestyle=(0, (5, 2, 1, 2)), linewidth=2, alpha=0.9, zorder=4)
        
        # Mark intersection point
        ax.scatter(threshold_idx, threshold, color='blue', s=60, zorder=5)
        
        # Add labels showing counts and percentages
        annotation_text = f"Above: {samples_above} ({samples_above/total_samples*100:.1f}%)\nBelow: {samples_below} ({samples_below/total_samples*100:.1f}%)"
        
        # If auto threshold metrics are provided, add them to annotation
        if auto_precision is not None and auto_recall is not None:
            if auto_f1 is not None:
                annotation_text += f"\nPrecision: {auto_precision:.3f}\nRecall: {auto_recall:.3f}\nF1: {auto_f1:.3f}"
            else:
                annotation_text += f"\nPrecision: {auto_precision:.3f}\nRecall: {auto_recall:.3f}"
        
        # Add annotation in top-right corner
        # ax.text(0.98, 0.98, annotation_text, 
        #          transform=ax.transAxes,
        #          color='blue', fontweight='bold',
        #          ha='right', va='top',
        #          bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))
        ax.text(0.98, 0.98, annotation_text, 
                 transform=ax.transAxes,
                 color='blue', fontweight='bold',
                 ha='right', va='top', fontsize=fontsize,
                 bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3'))
        
        # Add threshold value near the line
        threshold_label = f"Threshold: {threshold:.3f}"
        if auto_precision is not None and auto_recall is not None:
            threshold_label += " (Auto)"
            
        # ax.text(threshold_idx+20, threshold-0.02, threshold_label, 
        #          color='blue', fontweight='bold',
        #          ha='left', va='top',
        #          bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
        ax.text(threshold_idx+20, threshold-0.02, threshold_label, 
                 color='blue', fontweight='bold',
                 ha='left', va='top', fontsize=fontsize,
                 bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.2'))
    
    # Adjust layout
    plt.tight_layout()
    
    # Convert matplotlib figure to PIL Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    plt_image = Image.open(buf)
    plt.close(fig)
    
    return plt_image

def create_threshold_samples_grid(sorted_indices, sorted_scores, img_path, threshold, random_seed=None):
    """Create a grid of random samples from above and below the threshold"""
    # Set random seed if provided for reproducibility
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        print(f"Using random seed: {random_seed}")
    
    # Constants for image layout (use the same dimensions as the main grid)
    img_width = 128
    img_height = 128
    grid_cols = 10  # 10 images per row: 2 groups of 5 images
    grid_rows = 4   # 4 rows
    #text_height = 25
    text_height = 50
    text_opacity = 150
    samples_per_group = 5
    
    # Calculate the index where scores cross the threshold
    total_samples = len(sorted_scores)
    threshold_idx = np.searchsorted(sorted_scores[::-1], threshold)
    threshold_idx = total_samples - threshold_idx
    
    # Separate indices for samples above and below threshold
    above_indices = sorted_indices[:threshold_idx]
    below_indices = sorted_indices[threshold_idx:]
    
    # Check if we have enough samples
    min_samples_needed = samples_per_group * grid_rows
    if len(above_indices) < min_samples_needed or len(below_indices) < min_samples_needed:
        print(f"Warning: Not enough samples {'above' if len(above_indices) < min_samples_needed else 'below'} threshold for random selection")
        print(f"Above threshold: {len(above_indices)} samples, Below threshold: {len(below_indices)} samples")
        # If not enough samples, use all available with potential duplicates
        if len(above_indices) < min_samples_needed:
            above_indices = np.tile(above_indices, (min_samples_needed // len(above_indices) + 1))[:min_samples_needed]
        if len(below_indices) < min_samples_needed:
            below_indices = np.tile(below_indices, (min_samples_needed // len(below_indices) + 1))[:min_samples_needed]
    
    # Randomly select samples
    above_samples = random.sample(above_indices.tolist(), min_samples_needed)
    below_samples = random.sample(below_indices.tolist(), min_samples_needed)
    
    # Reset the random seed after use to avoid affecting other processes
    if random_seed is not None:
        random.seed()
        np.random.seed()
    
    # Calculate total size for the image grid
    total_width = grid_cols * img_width
    total_height = grid_rows * img_height
    
    # Create a blank canvas
    grid_img = Image.new('RGB', (total_width, total_height), color='white')
    
    # Try to load a font (fallback to default if not available)
    try:
        #font = ImageFont.truetype("Arial Bold", 14)
        font = ImageFont.truetype("Arial Bold", 36)
        print("Font loaded successfully")
    except IOError:
        try:
            #font = ImageFont.truetype("Arial", 14)
            font = ImageFont.truetype("Arial", 36)
            print("Font loaded successfully")
        except IOError:
            font = ImageFont.load_default()
    
    # Storage for labels to be drawn later
    labels_to_draw = []
    
    # Organize samples into groups
    for row_idx in range(grid_rows):
        # Calculate indices for above threshold (left half)
        above_group_samples = above_samples[row_idx * samples_per_group:(row_idx + 1) * samples_per_group]
        
        # Calculate indices for below threshold (right half)
        below_group_samples = below_samples[row_idx * samples_per_group:(row_idx + 1) * samples_per_group]
        
        # Add label for above threshold group
        labels_to_draw.append({
            'category': f"Above Threshold (Random)" if row_idx == 0 else "",
            'x': 0,
            'y': row_idx * img_height,
            'width': img_width
        })
        
        # Add label for below threshold group
        labels_to_draw.append({
            'category': f"Below Threshold (Random)" if row_idx == 0 else "",
            'x': samples_per_group * img_width,
            'y': row_idx * img_height,
            'width': img_width
        })
        
        # Place images for above threshold (left half)
        for col_idx, sample_idx in enumerate(above_group_samples):
            x = col_idx * img_width
            y = row_idx * img_height
            
            # Image filename
            img_filename = os.path.join(img_path, f"{sample_idx}.jpg")
            
            if os.path.exists(img_filename):
                try:
                    img = Image.open(img_filename)
                    img = resize_image(img, (img_width, img_height))
                    grid_img.paste(img, (x, y))
                except Exception as e:
                    print(f"Error loading image {img_filename}: {e}")
                    placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                    draw_placeholder = ImageDraw.Draw(placeholder)
                    draw_placeholder.text((img_width//2-15, img_height//2), "Error", fill="red", font=font)
                    grid_img.paste(placeholder, (x, y))
            else:
                # Create placeholder for missing image
                placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((img_width//2-15, img_height//2), "No Image", fill="red", font=font)
                grid_img.paste(placeholder, (x, y))
        
        # Place images for below threshold (right half)
        for col_idx, sample_idx in enumerate(below_group_samples):
            x = (col_idx + samples_per_group) * img_width
            y = row_idx * img_height
            
            # Image filename
            img_filename = os.path.join(img_path, f"{sample_idx}.jpg")
            
            if os.path.exists(img_filename):
                try:
                    img = Image.open(img_filename)
                    img = resize_image(img, (img_width, img_height))
                    grid_img.paste(img, (x, y))
                except Exception as e:
                    print(f"Error loading image {img_filename}: {e}")
                    placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                    draw_placeholder = ImageDraw.Draw(placeholder)
                    draw_placeholder.text((img_width//2-15, img_height//2), "Error", fill="red", font=font)
                    grid_img.paste(placeholder, (x, y))
            else:
                # Create placeholder for missing image
                placeholder = Image.new('RGB', (img_width, img_height), (200, 200, 200))
                draw_placeholder = ImageDraw.Draw(placeholder)
                draw_placeholder.text((img_width//2-15, img_height//2), "No Image", fill="red", font=font)
                grid_img.paste(placeholder, (x, y))
    
    # Draw visual separator between above and below sections
    draw = ImageDraw.Draw(grid_img)
    separator_x = samples_per_group * img_width
    draw.line([(separator_x-2, 0), (separator_x-2, total_height)], fill=(100, 100, 220), width=4)
    
    # Second pass: draw all labels on top of images
    for label_info in labels_to_draw:
        category = label_info['category']
        if not category:  # Skip empty labels
            continue
        
        x = label_info['x']
        y = label_info['y']
        base_width = label_info['width'] * samples_per_group
        
        # Calculate text width to make label adaptive
        text_width = get_text_width(draw, category, font)
        # Add padding
        text_width += 10
        
        # Make sure text_width is at least 60px and at most group width
        text_width = max(120, min(base_width, text_width))
        
        # Create semi-transparent background for text
        overlay = Image.new('RGBA', (int(text_width), text_height), (0, 0, 0, text_opacity))
        
        # Create a temporary draw object for the overlay
        overlay_draw = ImageDraw.Draw(overlay)
        # Draw the text on the overlay
        overlay_draw.text((5, 2), category, fill="white", font=font)
        
        # Paste the overlay onto the main image
        grid_img.paste(overlay, (x, y), overlay)
    
    return grid_img

def combine_images_with_threshold_samples(curve_plot, img_grid, threshold_grid=None, scale_factor=1.0, spacing=0.1):
    """Combine the curve plot, image grid, and optional threshold samples into a single image"""
    # Get original dimensions
    grid_width, grid_height = img_grid.size
    plot_width, plot_height = curve_plot.size
    
    # Scale the curve plot to match the width of the image grid
    scaled_plot_width = int(grid_width * scale_factor)
    scaled_plot_height = int(plot_height * (scaled_plot_width / plot_width))
    curve_plot_scaled = resize_image(curve_plot, (scaled_plot_width, scaled_plot_height))
    
    # Calculate spacing between images
    space_height = int(grid_height * spacing)
    
    # Calculate total height based on whether threshold samples are included
    if threshold_grid is not None:
        threshold_grid_height = threshold_grid.size[1]
        combined_height = grid_height + space_height + scaled_plot_height + space_height + threshold_grid_height
    else:
        combined_height = grid_height + space_height + scaled_plot_height
    
    # Create a new blank image with combined dimensions
    combined_width = max(grid_width, scaled_plot_width)
    combined_img = Image.new('RGB', (combined_width, combined_height), color='white')
    
    # Calculate positions for centering images
    grid_x = (combined_width - grid_width) // 2
    plot_x = (combined_width - scaled_plot_width) // 2
    
    # Paste the image grid at the top
    combined_img.paste(img_grid, (grid_x, 0))
    
    # Paste the curve plot in the middle with spacing
    combined_img.paste(curve_plot_scaled, (plot_x, grid_height + space_height))
    
    # Paste threshold samples grid at the bottom if provided
    if threshold_grid is not None:
        threshold_x = (combined_width - threshold_grid.size[0]) // 2
        threshold_y = grid_height + space_height + scaled_plot_height + space_height
        combined_img.paste(threshold_grid, (threshold_x, threshold_y))
    
    return combined_img

def combine_images_with_evenly_spaced_grid(curve_plot, img_grid, evenly_spaced_grid, threshold_grid=None, scale_factor=1.0, spacing=0.1):
    """Combine all visualization components into a single image"""
    # Get original dimensions
    grid_width, grid_height = img_grid.size
    plot_width, plot_height = curve_plot.size
    evenly_spaced_width, evenly_spaced_height = evenly_spaced_grid.size
    
    # Scale the curve plot to match the width of the image grid
    scaled_plot_width = int(grid_width * scale_factor)
    scaled_plot_height = int(plot_height * (scaled_plot_width / plot_width))
    curve_plot_scaled = resize_image(curve_plot, (scaled_plot_width, scaled_plot_height))
    
    # Calculate spacing between images
    space_height = int(grid_height * spacing)
    
    # Calculate total height based on components
    if threshold_grid is not None:
        threshold_grid_height = threshold_grid.size[1]
        combined_height = (grid_height + space_height + 
                          scaled_plot_height + space_height + 
                          evenly_spaced_height + 
                          (space_height + threshold_grid_height if threshold_grid is not None else 0))
    else:
        combined_height = grid_height + space_height + scaled_plot_height + space_height + evenly_spaced_height
    
    # Create a new blank image with combined dimensions
    combined_width = max(grid_width, scaled_plot_width, evenly_spaced_width)
    combined_img = Image.new('RGB', (combined_width, combined_height), color='white')
    
    # Calculate positions for centering images
    grid_x = (combined_width - grid_width) // 2
    plot_x = (combined_width - scaled_plot_width) // 2
    evenly_spaced_x = (combined_width - evenly_spaced_width) // 2
    
    # Current y position
    current_y = 0
    
    # Paste the image grid at the top
    combined_img.paste(img_grid, (grid_x, current_y))
    current_y += grid_height + space_height
    
    # Paste the curve plot in the middle with spacing
    combined_img.paste(curve_plot_scaled, (plot_x, current_y))
    current_y += scaled_plot_height + space_height
    
    # Add a separator line
    draw = ImageDraw.Draw(combined_img)
    draw.line([(0, current_y - space_height//2), (combined_width, current_y - space_height//2)], 
              fill=(150, 150, 150), width=2)
    
    # Paste evenly spaced grid
    combined_img.paste(evenly_spaced_grid, (evenly_spaced_x, current_y))
    current_y += evenly_spaced_height
    
    # Paste threshold samples grid at the bottom if provided
    if threshold_grid is not None:
        threshold_x = (combined_width - threshold_grid.size[0]) // 2
        
        # Add spacing
        current_y += space_height
        
        # Add a separator line
        draw.line([(0, current_y - space_height//2), (combined_width, current_y - space_height//2)], 
                  fill=(150, 150, 150), width=2)
        
        # Paste threshold grid
        combined_img.paste(threshold_grid, (threshold_x, current_y))
    
    return combined_img

def save_visualization(sorted_scores, sorted_indices, img_grid, output_dir, h5_filename, img_path, 
                       title=None, spacing=0.1, threshold=None, scale_factor=1.0, show_threshold_samples=False, 
                       random_seed=None, output_mode='combined'):
    """Create and save the visualization combining score curve and image grid"""
    # Create the score curve plot
    curve_plot = create_score_curve_plot(sorted_scores, title, threshold)
    
    # Create threshold samples grid if requested and threshold is provided
    threshold_grid = None
    if show_threshold_samples and threshold is not None:
        print("Creating threshold samples grid...")
        threshold_grid = create_threshold_samples_grid(sorted_indices, sorted_scores, img_path, threshold, random_seed)
    
    # Determine save behaviour based on output_mode
    base_filename = os.path.splitext(os.path.basename(h5_filename))[0]
    threshold_str = f"_thresh_{threshold:.2f}" if threshold is not None else ""
    samples_str = "_with_samples" if show_threshold_samples else ""
    seed_str = f"_seed_{random_seed}" if random_seed is not None and show_threshold_samples else ""

    if output_mode == 'combined':
        # Combine images into one
        combined_img = combine_images_with_threshold_samples(
            curve_plot, img_grid, threshold_grid, scale_factor, spacing)

        output_path = os.path.join(output_dir, f"score_visualization_{base_filename}{threshold_str}{samples_str}{seed_str}")

        combined_img.save(f"{output_path}.png")
        combined_img.save(f"{output_path}.pdf")

        print(f"Visualization saved to {output_path}.png and {output_path}.pdf")
    else:
        # Save each component separately inside a dedicated folder
        component_dir = os.path.join(output_dir, f"Fig4bc_{base_filename}_components{threshold_str}{samples_str}{seed_str}")
        os.makedirs(component_dir, exist_ok=True)

        # Save main image grid
        img_grid.save(os.path.join(component_dir, f"{base_filename}_grid.png"))

        # Save score curve
        curve_plot.save(os.path.join(component_dir, f"Fig4b_{base_filename}_curve.png"))

        # Save threshold samples grid if it exists
        if threshold_grid is not None:
            threshold_grid.save(os.path.join(component_dir, f"Fig4c_{base_filename}_threshold_samples.png"))

        print(f"Individual components saved to directory: {component_dir}")

def save_visualization_extended(sorted_scores, sorted_indices, img_grid, evenly_spaced_grid, output_dir, 
                               h5_filename, img_path, title=None, spacing=0.1, threshold=None, 
                               scale_factor=1.0, show_threshold_samples=False, random_seed=None, 
                               auto_precision=None, auto_recall=None, auto_f1=None, output_mode='combined'):
    """Create and save the extended visualization including evenly spaced grid and auto threshold metrics"""
    # Create the score curve plot with optional auto threshold metrics
    curve_plot = create_score_curve_plot(sorted_scores, title, threshold, auto_precision, auto_recall, auto_f1)
    
    # Create threshold samples grid if requested and threshold is provided
    threshold_grid = None
    if show_threshold_samples and threshold is not None:
        print("Creating threshold samples grid...")
        threshold_grid = create_threshold_samples_grid(sorted_indices, sorted_scores, img_path, threshold, random_seed)
    
    # Use h5 filename parts for naming
    base_filename = os.path.splitext(os.path.basename(h5_filename))[0]
    threshold_str = f"_thresh_{threshold:.2f}" if threshold is not None else ""
    samples_str = "_with_samples" if show_threshold_samples else ""
    seed_str = f"_seed_{random_seed}" if random_seed is not None and show_threshold_samples else ""
    extended_str = "_extended"

    if output_mode == 'combined':
        # Combine images with the evenly spaced grid
        combined_img = combine_images_with_evenly_spaced_grid(
            curve_plot, img_grid, evenly_spaced_grid, threshold_grid, scale_factor, spacing)

        output_path = os.path.join(output_dir, f"score_visualization_{base_filename}{threshold_str}{samples_str}{seed_str}{extended_str}")

        combined_img.save(f"{output_path}.png")
        combined_img.save(f"{output_path}.pdf")

        print(f"Extended visualization saved to {output_path}.png and {output_path}.pdf")

        # Also save the original visualization format for backwards compatibility
        original_combined_img = combine_images_with_threshold_samples(
            curve_plot, img_grid, threshold_grid, scale_factor, spacing)

        original_output_path = os.path.join(output_dir, f"score_visualization_{base_filename}{threshold_str}{samples_str}{seed_str}")
        original_combined_img.save(f"{original_output_path}.png")
        original_combined_img.save(f"{original_output_path}.pdf")

        print(f"Original visualization saved to {original_output_path}.png and {original_output_path}.pdf")
    else:
        # Save components individually
        component_dir = os.path.join(output_dir, f"Fig4bc_{base_filename}_components{threshold_str}{samples_str}{seed_str}{extended_str}")
        os.makedirs(component_dir, exist_ok=True)

        # Save image grids and curves
        img_grid.save(os.path.join(component_dir, f"{base_filename}_grid.png"))
        evenly_spaced_grid.save(os.path.join(component_dir, f"{base_filename}_evenly_spaced_grid.png"))
        curve_plot.save(os.path.join(component_dir, f"Fig4b_{base_filename}_curve.png"))

        if threshold_grid is not None:
            threshold_grid.save(os.path.join(component_dir, f"Fig4c_{base_filename}_threshold_samples.png"))

        print(f"Individual extended components saved to directory: {component_dir}")

def main():
    parser = argparse.ArgumentParser(description='Create score distribution visualization with image samples')
    parser.add_argument('--h5_path', type=str, default='data/Fig4bc_defective_shuffled.h5', help='Path to the H5 file with indices and scores')
    parser.add_argument('--img_path', type=str, default='data/BGS_ALL_jpg_128', help='Path to the directory containing images')
    parser.add_argument('--output_dir', type=str, default='output', help='Output directory for visualizations')
    parser.add_argument('--title', type=str, help='Custom title for the plot')
    parser.add_argument('--spacing', type=float, default=0.05, help='Spacing between image grid and curve (as a fraction of image grid height)')
    parser.add_argument('--scale_factor', type=float, default=1.11, help='Scale factor for the curve plot width relative to image grid width')
    parser.add_argument('--threshold', type=float, default=0.1, help='Optional custom score threshold to display on the plot')
    parser.add_argument('--show_threshold_samples', action='store_true', help='Show additional random samples from above and below the threshold')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed for reproducible sample selection')
    parser.add_argument('--output_mode', type=str, choices=['combined', 'separate'], default='separate',
                        help="Output mode: 'combined' merges all visuals into one image (default); 'separate' saves each component image individually inside a folder named after the H5 file")
    
    args = parser.parse_args()
    
    # Ensure threshold is provided if threshold samples are requested
    if args.show_threshold_samples and args.threshold is None:
        parser.error("--show_threshold_samples requires --threshold to be specified")
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Read H5 file
    print(f"Reading H5 file: {args.h5_path}")
    indices, scores = read_h5_file(args.h5_path)
    
    # Sort by scores (high to low)
    print("Sorting scores...")
    sorted_indices, sorted_scores = sort_by_scores(indices, scores)
    
    # Get quantile points and other points of interest
    print("Identifying points of interest...")
    poi_indices = get_quantile_points(sorted_scores)
    
    # Create image grid
    print(f"Creating image grid from {args.img_path}...")
    img_grid = create_images_grid(poi_indices, sorted_indices, sorted_scores, args.img_path)
    
    # Create and save visualization
    print("Creating final visualization...")
    save_visualization(
        sorted_scores, sorted_indices, img_grid, args.output_dir, args.h5_path, args.img_path,
        args.title, args.spacing, args.threshold, args.scale_factor, args.show_threshold_samples,
        args.random_seed, args.output_mode
    )
    
    print("Done!")

if __name__ == "__main__":
    main() 