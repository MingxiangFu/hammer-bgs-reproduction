import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import glob

#img_dir = "../../WebDemo2024/Dataset/BGS_ALL_jpg_fullsize"
types = ['edge_on','star','mergers']
image_size = 192
sample_num_per_class = 4

# 添加标题和标签区域的高度
title_height = 80
label_height = 60
group_offset = 5
total_width = image_size * (sample_num_per_class*2+1) + group_offset * 2
total_height = image_size * len(types) + title_height + label_height
print(total_width, total_height)

# def draw_single_image(idx, img_size):
#     img_path = f'{img_dir}/{idx}.jpg'
#     img = Image.open(img_path)
#     img = img.resize((img_size, img_size))
#     draw = ImageDraw.Draw(img)
#     ra = ra_array[idx]
#     dec = dec_array[idx]
#     draw.text((10, 10), f'ra: {ra:.4f}\ndec: {dec:.4f}', fill='cyan')
#     return img

# 创建包含标题和标签区域的完整图像
grid_image = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255  # 白色背景
grid_pil = Image.fromarray(grid_image)
draw = ImageDraw.Draw(grid_pil)

# 尝试加载字体，如果失败则使用默认字体
try:
    title_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 54)
    label_font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 48)
except:
    print("Failed to load fonts, using default fonts")
    title_font = ImageFont.load_default()
    label_font = ImageFont.load_default()

# 绘制标题
title_text = "Similar Galaxies Before/After Finetuning"
title_bbox = draw.textbbox((0, 0), title_text, font=title_font)
title_width = title_bbox[2] - title_bbox[0]
title_x = (total_width - title_width) // 2
draw.text((title_x, 10), title_text, fill='black', font=title_font)

# 绘制样本图像
for i, type_name in enumerate(types):
    anchor_path =  f'data/Fig3_closest_samples/pre-{type_name}_cosine/0_*.jpg'
    anchor_img = Image.open(glob.glob(anchor_path)[0])
    anchor_img = anchor_img.resize((image_size, image_size))
    x_offset = 0
    y_offset = i * image_size + title_height
    grid_pil.paste(anchor_img, (x_offset, y_offset))

    for j, idx in enumerate(range(sample_num_per_class)):
        img = Image.open(glob.glob(f'data/Fig3_closest_samples/pre-{type_name}_cosine/{idx+1}_*.jpg')[0])
        img = img.resize((image_size, image_size))
        # 调整位置，为标题留出空间
        x_offset = (j+1) * image_size + group_offset
        y_offset = i * image_size + title_height
        grid_pil.paste(img, (x_offset, y_offset))

    for j, idx in enumerate(range(sample_num_per_class)):
        img = Image.open(glob.glob(f'data/Fig3_closest_samples/finetuned-{type_name}_cosine/{idx+1}_*.jpg')[0])
        img = img.resize((image_size, image_size))
        # 调整位置，为标题留出空间
        x_offset = (j + sample_num_per_class + 1) * image_size + group_offset * 2
        y_offset = i * image_size + title_height
        grid_pil.paste(img, (x_offset, y_offset))


i = 0  
label_bbox = draw.textbbox((0, 0), 'Anchor', font=label_font)
label_width = label_bbox[2] - label_bbox[0]
label_x = i * image_size + (image_size - label_width) // 2
label_y = title_height + image_size * len(types) + 3
print(label_x, label_y)
draw.text((label_x, label_y), 'Anchor', fill='black', font=label_font)

i = sample_num_per_class // 2 + 0.5
label_bbox = draw.textbbox((0, 0), 'Pre-trained', font=label_font)
label_width = label_bbox[2] - label_bbox[0]
label_x = i * image_size + (image_size - label_width) // 2 + group_offset
label_y = title_height + image_size * len(types) + 3
print(label_x, label_y)
draw.text((label_x, label_y), 'Pre-trained', fill='black', font=label_font)

i = (sample_num_per_class * 3) // 2 + 0.5
label_bbox = draw.textbbox((0, 0), 'Finetuned', font=label_font)
label_width = label_bbox[2] - label_bbox[0]
label_x = i * image_size + (image_size - label_width) // 2 + group_offset * 2
label_y = title_height + image_size * len(types) + 3
print(label_x, label_y)
draw.text((label_x, label_y), 'Finetuned', fill='black', font=label_font)

#draw.rectangle([(0, title_height), (image_size, total_height - label_height)], outline='white', width=4)
#draw.rectangle([(image_size, title_height), (image_size * 5, total_height - label_height)], outline='white', width=4)
#draw.rectangle([(image_size * 5, title_height), (image_size * 9, total_height - label_height)], outline='white', width=4)

grid_pil.save('output/Fig3_comparison_sample_grids.jpg')
