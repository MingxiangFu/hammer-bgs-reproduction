import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont

img_dir = "data/BGS_ALL_jpg_128"
catalog_path = "data/labeled_catalog.csv"
sample_path = "data/Fig5_ref_sample.csv"
classes = ['smooth', 'barred_spirals','unbarred_spirals','irregular','edge_on_with_bulge','edge_on_no_bulge','pair_group','mergers', 'defective']
class_display_names = ['smooth', 'barred \nspirals','unbarred \nspirals','irregular','edge-on \nwith bulge','edge-on \nno bulge','pair /\ngroup','mergers', 'defective']
image_size = 192
sample_num_per_class = 10

# 添加标题和标签区域的高度
# title_height = 60
title_height = 100
# label_height = 40
label_height = 120
total_width = image_size * len(classes)
total_height = image_size * sample_num_per_class + title_height + label_height

catalog_df = pd.read_csv(catalog_path)
ra_array = catalog_df['ra'].values
dec_array = catalog_df['dec'].values
sample_df = pd.read_csv(sample_path)
sample_df = sample_df[sample_df['class'].isin(classes)]
#sample_df = sample_df.groupby('class').sample(n=sample_num_per_class, random_state=42)
#sample_df = sample_df.reset_index(drop=True)

def draw_single_image(idx, img_size):
    img_path = f'{img_dir}/{idx}.jpg'
    img = Image.open(img_path)
    img = img.resize((img_size, img_size))
    draw = ImageDraw.Draw(img)
    # ra = ra_array[idx]
    # dec = dec_array[idx]
    # draw.text((10, 10), f'ra: {ra:.4f}\ndec: {dec:.4f}', fill='cyan')
    # label_bg = Image.new('RGBA', (80, 24), (0, 0, 0, 180))  # Semi-transparent black
    label_bg = Image.new('RGBA', (140, 48), (0, 0, 0, 140))  # Semi-transparent black
    label_draw = ImageDraw.Draw(label_bg)
    label_draw.text((5, 0), f'{idx}', fill=(255, 255, 255), font=label_font)
    img.paste(label_bg, (10, 10), label_bg)
    #draw.text((10, 10), f'{idx}', fill='cyan')
    return img

# 创建包含标题和标签区域的完整图像
grid_image = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255  # 白色背景
grid_pil = Image.fromarray(grid_image)
draw = ImageDraw.Draw(grid_pil)

# 尝试加载字体，如果失败则使用默认字体
try:
    # title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 28)
    # label_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 20)
    title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 56)
    label_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 40)
    class_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 36)
except:
    title_font = ImageFont.load_default()
    label_font = ImageFont.load_default()

# 绘制标题
title_text = "Galaxy Classification Reference Sample Grid"
title_bbox = draw.textbbox((0, 0), title_text, font=title_font)
title_width = title_bbox[2] - title_bbox[0]
title_x = (total_width - title_width) // 2
draw.text((title_x, 20), title_text, fill='black', font=title_font)

# 绘制样本图像
for i, class_name in enumerate(classes):
    class_df = sample_df[sample_df['class'] == class_name]
    index_array = class_df['index'].values
    print(index_array)
    for j, idx in enumerate(index_array):
        img = draw_single_image(idx, image_size)
        # 调整位置，为标题留出空间
        y_offset = title_height + j * image_size
        x_offset = i * image_size
        grid_pil.paste(img, (x_offset, y_offset))

 # Top and bottom horizontal lines
    draw.line([(2, title_height), (8 * image_size, title_height)], fill="yellow", width=4)  # Top (already drawn by first row)
    draw.line([(2, title_height + 3 * image_size), (8 * image_size, title_height + 3 * image_size)], fill="yellow", width=4)  # Bottom
    
    # Left and right vertical lines
    draw.line([(0, title_height), (0, title_height + 3 * image_size)], fill="yellow", width=4)  # Left
    draw.line([(8 * image_size, title_height), (8 * image_size, title_height + 3 * image_size)], fill="yellow", width=4)  # Right

# 绘制类别标签
for i, class_name in enumerate(classes):
    # 将下划线替换为空格，首字母大写
    display_name = class_display_names[i].replace('_', ' ').title()
    
    # 计算文本位置（居中对齐）
    label_bbox = draw.textbbox((0, 0), display_name, font=class_font)
    label_width = label_bbox[2] - label_bbox[0]
    label_x = i * image_size + (image_size - label_width) // 2
    label_y = title_height + image_size * sample_num_per_class + 10
    
    draw.text((label_x, label_y), display_name, fill='black', font=class_font)

grid_pil.save('output/Fig5_ref_sample_grids.jpg')
