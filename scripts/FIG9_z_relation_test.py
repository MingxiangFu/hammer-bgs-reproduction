import pandas as pd
import numpy as np
from utils.plot_z_relation import plot_z_relation, plot_multiple_z_relations, plot_z_relation_with_filters
import matplotlib.pyplot as plt
import argparse

df = pd.read_csv('data/labeled_catalog-z-mass_emline.csv')

label_col = 'main_label'
redshift_col = 'DESIDR1_Z'

# ---- 新增配置 ----
# 2) 绘图控制
overlay_filters = True            # 将不同筛选条件绘制在同一张图
shading_mode = 'errorbar'         # 'band' 或 'errorbar'
use_secondary_error = False       # 是否启用基于 secondary_label 的误差计算

# secondary_label 列名
secondary_label_col = 'secondary_label'

# 用户可在此处定义想要的绘制顺序（若设为 None 则自动推断）
custom_label_order = ['disk', 'smooth', 'irregular']  # <- 按需修改
mass_col = 'MassEMLine_MASS_CG'

label_mapping = {
    'barred_spirals': 'disk',
    'unbarred_spirals': 'disk',
    'edge_on_with_bulge': 'disk',
    'edge_on_no_bulge': 'disk',
    'irregular': 'irregular',
    'smooth': 'smooth'
}

# After loading data and before plotting
parser = argparse.ArgumentParser(description='Plot z-relation with optional parameters')
parser.add_argument('--legend_fontsize', type=float, default=20, help='Font size for legend in plots')
parser.add_argument('--title_fontsize', type=float, default=22, help='Font size for subplot titles')
parser.add_argument('--suptitle_fontsize', type=float, default=None,
                    help='Font size for main title (defaults to title_fontsize)')
parser.add_argument('--xlabel_fontsize', type=float, default=20, help='Font size for x-axis label')
parser.add_argument('--ylabel_fontsize', type=float, default=20, help='Font size for y-axis label')
parser.add_argument('--xtick_fontsize', type=float, default=18, help='Font size for x-axis tick labels')
parser.add_argument('--ytick_fontsize', type=float, default=18, help='Font size for y-axis tick labels')
parser.add_argument('--legend_layout', type=str, default='row',
                    choices=['row', 'column', 'row_grouped'],
                    help="Legend layout: 'row' (filter per row), 'column' (category per row), "
                         "'row_grouped' (filter label in first column, category names only after)")
parser.add_argument('--suptitle_y', type=float, default=1, help='Vertical position of suptitle (0-1)')
parser.add_argument('--legend_y', type=float, default=1.3, help='Vertical anchor position of legend (>1 for above axis)')
parser.add_argument('--subplot_top', type=float, default=0.75, help='Top margin for subplots_adjust (0-1)')
args = parser.parse_args()

# 过滤有效数据
label_data = df[label_col]
#valid_idxs = np.where((label_data != 'NA_Value') & (label_data != 'poor_quality') & 
valid_idxs = np.where(label_data.isin(label_mapping.keys())
 & (df[redshift_col] < 0.6) & (df['DESIDR1_ZERR'] < 0.0001) & (df['DESIDR1_ZWARN'] == 0) & (df[mass_col] > 0) & (df[redshift_col] > 0) & (df['DESIDR1_SPECTYPE'] == 'GALAXY')
 )[0]
# valid_idxs = np.where(label_data.isin(label_mapping.keys())
# & (df[redshift_col] < 0.6) & (df['DESIDR1_ZERR'] < 0.0001) & (df['DESIDR1_ZWARN'] == 0) & (df[redshift_col] > 0) & (df['DESIDR1_SPECTYPE'] == 'GALAXY'))[0]
print(f"总有效样本数: {len(valid_idxs)}")

duplicate_idxs = np.where(df['index'].duplicated())[0]
print(f"重复样本数: {len(duplicate_idxs)}")
assert duplicate_idxs.size == 0

df = df.iloc[valid_idxs]
print(df[label_col].unique())


# 在数据框中直接应用映射，生成新的列以避免后续重复处理
df['merged_label'] = df[label_col].replace(label_mapping)
label_col = 'merged_label'

if use_secondary_error:
    df['merged_secondary'] = df[secondary_label_col].replace(label_mapping)
    secondary_label_col = 'merged_secondary'

all_labels = df[label_col].unique()
print(all_labels)

# 如果用户指定了自定义顺序，则使用该顺序；否则按字母排序
if custom_label_order is not None:
    unified_label_order = custom_label_order
else:
    unified_label_order = sorted(all_labels)

print(f"合并后的标签顺序: {unified_label_order}")

# # 原始绘图功能（不分组）
# print("绘制原始数据...")
# data_label_pair = {}
# for label in unified_label_order:
#     if label in all_labels:  # 确保标签存在于数据中
#         data_label_pair[label] = df[df[label_col] == label][redshift_col]

# # 使用统一的标签顺序绘制原始数据
# plot_z_relation(data_label_pair, 'All Galaxies', './output/z_relation_all', label_order=unified_label_order)

# 新的筛选功能示例
print("绘制按形状参数分组的数据...")
'''
#检查是否存在 shape_r 列
shape_col = 'shape_r'  # 假设形状参数列名为 shape_r
if shape_col in df.columns:
    # 定义筛选条件
    filters = [
        {
            'condition': lambda df: df[shape_col] < 10,
            'name': f'{shape_col} < 10 arcsec'
        },
        {
            'condition': lambda df: (df[shape_col] >= 10),
            'name': f'{shape_col} ≥ 10 arcsec'
        }
    ]
    
    # 使用统一的标签顺序绘制筛选后的图像
    plot_z_relation_with_filters(
        df,
        label_col,
        redshift_col,
        filters,
        'Galaxy Evolution by Shape',
        './output/z_relation_shape',
        label_order=unified_label_order,
        overlay_filters=overlay_filters,
        shading_mode=shading_mode,
        label_mapping=label_mapping,
        secondary_label_col=secondary_label_col if use_secondary_error else None
    )
'''
  # 假设形状参数列名为 shape_r
if mass_col in df.columns:
    #plt.hist(np.log10(df[mass_col]), bins=100)
    #plt.savefig('./output/mass_hist.png')
    # 定义筛选条件
    filters = [
        {
            'condition': lambda df: np.log10(df[mass_col]) < 11,
            'name': r'Stellar Mass < $10^{11} M_\odot$'
        },
        {
            'condition': lambda df: (np.log10(df[mass_col]) >= 11),
            'name': r'Stellar Mass ≥ $10^{11} M_\odot$'
        }
    ]
    
    # 使用统一的标签顺序绘制筛选后的图像
    # plot_z_relation_with_filters(df, label_col, redshift_col, filters, 
    #                             'Galaxy Evolution by Flux', './output/z_relation_flux_100', 
    #                             label_order=unified_label_order)
    plot_z_relation_with_filters(
        df,
        label_col,
        redshift_col,
        filters,
        'Label Fraction Evolution by Redshift',
        './output/Fig9_z_relation_3class_mass_11',
        label_order=unified_label_order,
        overlay_filters=overlay_filters,
        shading_mode=shading_mode,
        secondary_label_col=secondary_label_col if use_secondary_error else None,
        legend_fontsize=args.legend_fontsize,
        legend_layout=args.legend_layout,
        suptitle_y=args.suptitle_y,
        legend_y=args.legend_y,
        subplot_top=args.subplot_top,
        title_fontsize=args.title_fontsize,
        suptitle_fontsize=args.suptitle_fontsize,
        xlabel_fontsize=args.xlabel_fontsize,
        ylabel_fontsize=args.ylabel_fontsize,
        xtick_fontsize=args.xtick_fontsize,
        ytick_fontsize=args.ytick_fontsize,
    )

if use_secondary_error:
    # Ensure secondary labels经过同样映射，便于一致性统计
    df['merged_secondary'] = df['secondary_label'].replace(label_mapping)
    secondary_label_col = 'merged_secondary'

print("绘图完成！")







