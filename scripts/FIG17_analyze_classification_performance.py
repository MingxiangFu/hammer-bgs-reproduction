import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc, average_precision_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import seaborn as sns
import os
# ============================  可自定义绘图参数  ============================
# 通过修改下面的字典即可全局调整图片的可视化风格，使得插图更加易读、适合论文排版。
PLOT_PARAMS = {
    # 线条粗细
    'line_width': 4,
    # 坐标轴边框粗细
    'border_width': 2,
    # 文字大小
    'font_size': 16,
    # 坐标轴 tick 标签大小
    'tick_label_size': 12,
    # 图标题大小
    'title_size': 20,
    # 图例字体大小
    'legend_font_size': 20
}

# 将上述参数写入 matplotlib 的全局 rcParams，后续所有绘图都会自动继承这些设置。
import matplotlib as mpl
mpl.rcParams['axes.linewidth'] = PLOT_PARAMS['border_width']
mpl.rcParams['lines.linewidth'] = PLOT_PARAMS['line_width']
mpl.rcParams['font.size'] = PLOT_PARAMS['font_size']
mpl.rcParams['axes.labelsize'] = PLOT_PARAMS['font_size']
mpl.rcParams['axes.titlesize'] = PLOT_PARAMS['title_size']
mpl.rcParams['xtick.labelsize'] = PLOT_PARAMS['tick_label_size']
mpl.rcParams['ytick.labelsize'] = PLOT_PARAMS['tick_label_size']
mpl.rcParams['legend.fontsize'] = PLOT_PARAMS['legend_font_size']
mpl.rcParams['figure.dpi'] = 300  # 提升分辨率，适合论文插图
# ==========================================================================

# 文件路径
catalog_path = "data/labeled_catalog.csv"
probabilities_path = "data/Fig17_classification_probabilities-resnet50-390k-3960-fold0.csv"
truth_column = 'main_label_expert'
#truth_column = 'main_label'
# 类别定义
#classes = ['smooth', 'poor_quality', 'barred_spirals','unbarred_spirals','irregular','edge_on_with_bulge','edge_on_no_bulge']
classes = ['smooth', 'barred_spirals','unbarred_spirals','irregular','edge_on_with_bulge','edge_on_no_bulge','defective']
def load_and_merge_data():
    """加载并合并catalog和probabilities数据"""
    print("Loading data...")
    
    # 读取概率数据
    prob_df = pd.read_csv(probabilities_path)
    print(f"Loaded {len(prob_df)} probability records")
    
    # 从filename中提取index
    prob_df['index'] = prob_df['filename'].str.replace('.jpg', '').astype(int)
    
    # 读取catalog数据
    catalog_df = pd.read_csv(catalog_path)
    print(f"Loaded {len(catalog_df)} catalog records")
    
    # 通过index合并数据
    merged_df = prob_df.merge(catalog_df[['index', truth_column]], on='index', how='inner')
    print(f"Merged dataset contains {len(merged_df)} records")
    
    # 过滤只包含我们感兴趣的类别
    merged_df = merged_df[merged_df[truth_column].isin(classes)]
    print(f"After filtering for target classes: {len(merged_df)} records")
    
    return merged_df

def calculate_top_k_accuracy(y_true, y_pred_proba, k=1):
    """计算Top-K准确率"""
    # 获取预测概率最高的K个类别的索引
    top_k_indices = np.argsort(y_pred_proba, axis=1)[:, -k:]
    
    # 将真实标签转换为索引
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    true_indices = np.array([label_to_idx[label] for label in y_true])
    
    # 检查真实标签是否在Top-K预测中
    correct = 0
    for i, true_idx in enumerate(true_indices):
        if true_idx in top_k_indices[i]:
            correct += 1
    
    return correct / len(y_true)

def plot_pr_curves(y_true_bin, y_pred_proba, classes, save_path):
    """绘制PR曲线"""
    plt.figure(figsize=(10, 8))
    
    ap_scores = {}
    for i, class_name in enumerate(classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
        ap_scores[class_name] = ap
        
        plt.plot(recall, precision, label=f'{class_name.replace("_", " ").title()} (AP={ap:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves for Galaxy Classification')
    plt.legend(loc='lower left', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return ap_scores

def plot_roc_curves(y_true_bin, y_pred_proba, classes, save_path):
    """绘制ROC曲线"""
    plt.figure(figsize=(10, 8))
    
    auc_scores = {}
    for i, class_name in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        auc_scores[class_name] = roc_auc
        
        plt.plot(fpr, tpr, label=f'{class_name.replace("_", " ").title()} (AUC={roc_auc:.3f})')
    
    #plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate',fontsize=20)
    plt.ylabel('True Positive Rate',fontsize=20)
    plt.title('ROC Curves for Galaxy Classification',fontsize=24)
    plt.legend(loc='lower right', fontsize=22,frameon=False)
    plt.tick_params(axis='both', which='major', labelsize=18)
    #plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return auc_scores

def plot_confusion_matrices(y_true, y_pred, classes, save_path_counts, save_path_percent):
    """分别绘制计数版与百分比版混淆矩阵并保存为独立图片。"""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cm_normalized = confusion_matrix(y_true, y_pred, labels=classes, normalize='true')

    # --- 计数版混淆矩阵 ---
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        linewidths=PLOT_PARAMS['border_width'],
        linecolor='white',
        cbar=False,
        xticklabels=[c.replace('_', '\n').title() for c in classes],
        yticklabels=[c.replace('_', '\n').title() for c in classes],
        annot_kws={"size": PLOT_PARAMS['font_size']}
    )
    plt.title('Confusion Matrix (Counts)', fontsize=PLOT_PARAMS['title_size'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path_counts, bbox_inches='tight')
    plt.close()

    # --- 百分比版混淆矩阵 ---
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        linewidths=PLOT_PARAMS['border_width'],
        linecolor='white',
        cbar=False,
        xticklabels=[c.replace('_', '\n').title() for c in classes],
        yticklabels=[c.replace('_', '\n').title() for c in classes],
        annot_kws={"size": PLOT_PARAMS['font_size']}
    )
    plt.title('Confusion Matrix (Normalized by True Label)', fontsize=PLOT_PARAMS['title_size'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path_percent, bbox_inches='tight')
    plt.close()

    return cm

def plot_class_distribution(y_true, y_pred, classes, save_path):
    """绘制类别分布对比"""
    true_counts = pd.Series(y_true).value_counts()
    pred_counts = pd.Series(y_pred).value_counts()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 真实标签分布
    true_counts.reindex(classes, fill_value=0).plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('True Label Distribution')
    ax1.set_xlabel('Classes')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=45)
    
    # 预测标签分布
    pred_counts.reindex(classes, fill_value=0).plot(kind='bar', ax=ax2, color='lightcoral')
    ax2.set_title('Predicted Label Distribution')
    ax2.set_xlabel('Classes')
    ax2.set_ylabel('Count')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # 创建输出目录
    output_dir = "output/Fig17_performance_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载和合并数据
    merged_df = load_and_merge_data()
    
    # 准备数据
    y_true = merged_df[truth_column].values
    y_pred_proba = merged_df[classes].values
    
    # 计算预测标签（概率最高的类别）
    y_pred = [classes[i] for i in np.argmax(y_pred_proba, axis=1)]
    
    # 二值化真实标签（用于PR和ROC曲线）
    y_true_bin = label_binarize(y_true, classes=classes)
    
    print("\n" + "="*60)
    print("GALAXY CLASSIFICATION PERFORMANCE ANALYSIS")
    print("="*60)
    
    # 计算Top-1和Top-2准确率
    top1_acc = calculate_top_k_accuracy(y_true, y_pred_proba, k=1)
    top2_acc = calculate_top_k_accuracy(y_true, y_pred_proba, k=2)
    
    print(f"\nAccuracy Metrics:")
    print(f"Top-1 Accuracy: {top1_acc:.4f} ({top1_acc*100:.2f}%)")
    print(f"Top-2 Accuracy: {top2_acc:.4f} ({top2_acc*100:.2f}%)")
    
    # 绘制PR曲线并计算AP
    print(f"\nGenerating Precision-Recall curves...")
    ap_scores = plot_pr_curves(y_true_bin, y_pred_proba, classes, 
                              f"{output_dir}/pr_curves.png")
    
    # 绘制ROC曲线并计算AUC
    print(f"Generating ROC curves...")
    auc_scores = plot_roc_curves(y_true_bin, y_pred_proba, classes, 
                                f"{output_dir}/roc_curves.png")
    
    # 绘制混淆矩阵（计数 & 百分比）
    print(f"Generating confusion matrices...")
    cm = plot_confusion_matrices(
        y_true,
        y_pred,
        classes,
        f"{output_dir}/confusion_matrix_counts.png",
        f"{output_dir}/confusion_matrix_normalized.png"
    )
    
    # 绘制类别分布
    print(f"Generating class distribution plots...")
    plot_class_distribution(y_true, y_pred, classes, 
                           f"{output_dir}/class_distribution.png")
    
    # 打印详细指标
    print(f"\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':<20} {'AP':<8} {'AUC':<8} {'Support':<8}")
    print("-" * 60)
    
    class_support = pd.Series(y_true).value_counts()
    mean_ap = 0
    mean_auc = 0
    
    for class_name in classes:
        ap = ap_scores.get(class_name, 0)
        auc_score = auc_scores.get(class_name, 0)
        support = class_support.get(class_name, 0)
        
        mean_ap += ap
        mean_auc += auc_score
        
        print(f"{class_name.replace('_', ' ').title():<20} {ap:<8.3f} {auc_score:<8.3f} {support:<8d}")
    
    mean_ap /= len(classes)
    mean_auc /= len(classes)
    
    print("-" * 60)
    print(f"{'Mean':<20} {mean_ap:<8.3f} {mean_auc:<8.3f} {len(y_true):<8d}")
    
    # 保存详细报告
    report_path = f"{output_dir}/performance_report.txt"
    with open(report_path, 'w') as f:
        f.write("Galaxy Classification Performance Report\n")
        f.write("="*50 + "\n\n")
        f.write(f"Dataset: {probabilities_path}\n")
        f.write(f"Total samples: {len(merged_df)}\n\n")
        
        f.write("Overall Metrics:\n")
        f.write(f"Top-1 Accuracy: {top1_acc:.4f} ({top1_acc*100:.2f}%)\n")
        f.write(f"Top-2 Accuracy: {top2_acc:.4f} ({top2_acc*100:.2f}%)\n")
        f.write(f"Mean AP: {mean_ap:.4f}\n")
        f.write(f"Mean AUC: {mean_auc:.4f}\n\n")
        
        f.write("Per-Class Metrics:\n")
        f.write("-" * 50 + "\n")
        for class_name in classes:
            ap = ap_scores.get(class_name, 0)
            auc_score = auc_scores.get(class_name, 0)
            support = class_support.get(class_name, 0)
            f.write(f"{class_name}: AP={ap:.3f}, AUC={auc_score:.3f}, Support={support}\n")
    
    print(f"\nAnalysis complete!")
    print(f"Results saved to: {output_dir}/")
    print(f"- Precision-Recall curves: pr_curves.png")
    print(f"- ROC curves: roc_curves.png")
    print(f"- Confusion matrix (counts): confusion_matrix_counts.png")
    print(f"- Confusion matrix (normalized): confusion_matrix_normalized.png")
    print(f"- Class distribution: class_distribution.png")
    print(f"- Detailed report: performance_report.txt")

if __name__ == "__main__":
    main() 