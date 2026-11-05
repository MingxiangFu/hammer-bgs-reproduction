import numpy as np
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Read the train_quality_filter.txt file
def read_filter_file(file_path):
    positive_indices = []
    negative_indices = []
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    mode = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.lower() == 'positive':
            mode = 'positive'
            continue
        elif line.lower() == 'negative':
            mode = 'negative'
            continue
        
        if mode == 'positive':
            positive_indices.append(line)
        elif mode == 'negative':
            negative_indices.append(line)
    
    return positive_indices, negative_indices

# Function to load images
def load_image(image_index, image_dir=None):
    """Load an image based on its index."""
    if image_dir is None:
        image_dir = './data/BGS_ALL_jpg_128'
    
    # Look for the image file
    image_path = Path(image_dir) / f"{image_index}.jpg"
    
    try:
        if image_path.exists():
            return Image.open(image_path)
        else:
            print(f"Warning: Image {image_index} not found at {image_path}. Using placeholder.")
            return create_placeholder_image(image_index)
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return create_placeholder_image(image_index)

def create_placeholder_image(image_index):
    """Create a placeholder image with the index displayed"""
    img = Image.new('RGB', (128, 128), (204, 204, 204))  # Light gray background
    draw = ImageDraw.Draw(img)
    draw.text((40, 55), f"ID: {image_index}", fill=(0, 0, 0))
    return img

# Main function to display images
def display_classified_images(filter_file_path, image_dir=None, output_path="output/Fig4a_quality_startup_images"):
    positive_indices, negative_indices = read_filter_file(filter_file_path)
    
    # Image dimensions
    img_width = 128
    img_height = 128
    
    # Grid dimensions (2 rows x 5 columns)
    grid_width = 5 * img_width
    grid_height = 2 * img_height
    
    # Create a new blank image for the grid
    grid_img = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    draw = ImageDraw.Draw(grid_img)
    
    # Load and paste positive images in the first row (first 3 positions)
    for i, idx in enumerate(positive_indices):
        if i < len(positive_indices):
            img = load_image(idx, image_dir)
            # Resize if needed
            if img.size != (img_width, img_height):
                img = img.resize((img_width, img_height))
            # Calculate position
            x = i * img_width
            y = 0
            # Paste the image
            grid_img.paste(img, (x, y))
    
    # Load and paste first 2 negative images in the first row (last 2 positions)
    for i, idx in enumerate(negative_indices[:2]):
        if i < 2:
            img = load_image(idx, image_dir)
            # Resize if needed
            if img.size != (img_width, img_height):
                img = img.resize((img_width, img_height))
            # Calculate position
            x = (i + 3) * img_width  # Start after the positive examples (positions 3 and 4)
            y = 0
            # Paste the image
            grid_img.paste(img, (x, y))
    
    # Load and paste remaining negative images in the second row
    for i, idx in enumerate(negative_indices[2:]):
        if i < 5:  # Limit to 5 images in the second row
            img = load_image(idx, image_dir)
            # Resize if needed
            if img.size != (img_width, img_height):
                img = img.resize((img_width, img_height))
            # Calculate position
            x = i * img_width
            y = img_height
            # Paste the image
            grid_img.paste(img, (x, y))
    
    # Draw green border around positive images (first 3 positions in first row)
    # Top and bottom horizontal lines
    draw.line([(0, 0), (3 * img_width - 1, 0)], fill="red", width=3)  # Top
    draw.line([(0, img_height - 1), (3 * img_width - 1, img_height - 1)], fill="red", width=3)  # Bottom
    
    # Left and right vertical lines
    draw.line([(0, 0), (0, img_height - 1)], fill="red", width=3)  # Left
    draw.line([(3 * img_width - 1, 0), (3 * img_width - 1, img_height - 1)], fill="red", width=3)  # Right
    
    # Draw red border around negative images
    # For the 2 negative images in the first row
    # Top and bottom horizontal lines
    draw.line([(3 * img_width, 0), (5 * img_width - 1, 0)], fill="green", width=3)  # Top
    #draw.line([(3 * img_width, img_height - 1), (5 * img_width - 1, img_height - 1)], fill="red", width=3)  # Bottom
    
    # Left and right vertical lines
    draw.line([(3 * img_width, 0), (3 * img_width, img_height - 1)], fill="green", width=3)  # Left
    draw.line([(5 * img_width - 1, 0), (5 * img_width - 1, img_height - 1)], fill="green", width=3)  # Right
    
    # For all negative images in the second row
    # Top and bottom horizontal lines
    draw.line([(0, img_height), (3 * img_width, img_height)], fill="green", width=3)  # Top (already drawn by first row)
    draw.line([(0, 2 * img_height - 1), (5 * img_width - 1, 2 * img_height - 1)], fill="green", width=3)  # Bottom
    
    # Left and right vertical lines
    draw.line([(0, img_height), (0, 2 * img_height - 1)], fill="green", width=3)  # Left
    draw.line([(5 * img_width - 1, img_height), (5 * img_width - 1, 2 * img_height - 1)], fill="green", width=3)  # Right
    
    # Try to load a font
    try:
        #font = ImageFont.truetype("Arial Bold", 16)
        font = ImageFont.truetype("Arial Bold", 20)
    except IOError:
        try:
            #font = ImageFont.truetype("Arial", 16)
            font = ImageFont.truetype("Arial", 20)
        except IOError:
            font = ImageFont.load_default()
    
    # Add "POSITIVE" label to the first image
    #label_bg = Image.new('RGBA', (130, 20), (255, 0, 0, 180))  # Semi-transparent red 
    #label_bg = Image.new('RGBA', (160, 24), (255, 0, 0, 180))  # Semi-transparent red 
    label_bg = Image.new('RGBA', (120, 24), (255, 0, 0, 180))  # Semi-transparent red 
    label_draw = ImageDraw.Draw(label_bg)
    label_draw.text((5, 1), "DEFECTIVE", fill=(255, 255, 255), font=font)
    grid_img.paste(label_bg, (5, 5), label_bg)
    
    # Add "NEGATIVE" label to the first negative image in the first row
    #label_bg = Image.new('RGBA', (155, 20), (0, 128, 0, 180))  # Semi-transparent green
    label_bg = Image.new('RGBA', (185, 24), (0, 128, 0, 180))  # Semi-transparent green
    label_draw = ImageDraw.Draw(label_bg)
    label_draw.text((5, 1), "NORMAL GALAXY", fill=(255, 255, 255), font=font)
    grid_img.paste(label_bg, (3 * img_width + 5, 5), label_bg)
    
    # # Add "NEGATIVE" label to the first image in the second row
    # label_bg = Image.new('RGBA', (95, 20), (255, 0, 0, 180))  # Semi-transparent red
    # label_draw = ImageDraw.Draw(label_bg)
    # label_draw.text((5, 2), "NEGATIVE", fill=(255, 255, 255), font=font)
    # grid_img.paste(label_bg, (5, img_height + 5), label_bg)
    
    # Save the image
    grid_img.save(f"{output_path}.png")
    grid_img.save(f"{output_path}.pdf")
    print(f"Image saved to {output_path}")
    
    # Display the image
    #grid_img.show()

if __name__ == "__main__":
    filter_file_path = "data/Fig4a_train_quality_filter.txt"
    
    # You can specify the image directory
    # Example: display_classified_images(filter_file_path, image_dir="path/to/images")
    display_classified_images(filter_file_path) 