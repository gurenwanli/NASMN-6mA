import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix
from rna2vec.data_loader import load_dataset
from starnet import *
# 根据你的实际情况导入其他必要的包

# ==========================================
# 1. 基础设置与数据加载
# ==========================================
train_path = "data/train/m_b_all.fa"
test_path = "data/test/r_l_Test.fa"
base_dim = 64

# 加载数据 (跨物种预测实际上只需要目标数据，复用你的函数)
train_data, test_data, fold_indices, feature_wd = load_dataset(train_path, test_path)

# 提取真实标签 (留在CPU里最后算指标用)
test_labels_np = np.array(test_data['test_labels'])

# 将 Numpy 数据安全转为 PyTorch Tensor
test_tokens_t = torch.tensor(test_data['test_tokens'], dtype=torch.float32)
test_rnafm_t  = torch.tensor(test_data['test_rnafm_tokens'], dtype=torch.float32)
test_kmers_t  = torch.tensor(test_data['test_kmers'], dtype=torch.float32)
test_seqs_t   = test_data['test_seqs']

# 使用 DataLoader 自动分批，避免手动写下标切片的报错风险
test_dataset = TensorDataset(test_tokens_t, test_rnafm_t, test_kmers_t)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. 初始化模型架构 (骨架)
# ==========================================
depth = [8]
p_dict = {0: [20, 13], 1:[13, 9, 23, 17, 5, 0, 0, 2]}

model = StarNet(
    feature_wd,
    base_dim=base_dim,
    depths=depth,
    p_dict=p_dict,
    head_dropout=0.45,
    drop_path_rate=0.2
).to(device)

# ==========================================
# 3. 开始跨物种 5 折集成推理
# ==========================================
save_dir = "./models"  # 你的权重保存路径
num_folds = 5

final_probs = np.zeros(len(test_labels_np))
sum_thresholds = 0.0

print(f"\n🚀 开始跨物种预测 (目标数据量: {len(test_labels_np)})")
print("=" * 50)

with torch.no_grad():
    for i in range(num_folds):
        model_path = os.path.join(save_dir, f"best_model_fold_{i + 1}.pth")

        # 加载参数与本折验证集阈值
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        fold_threshold = checkpoint['best_val_threshold']
        sum_thresholds += fold_threshold

        model.eval() # 开启评估模式
        print(f"✅ 正在使用第 {i + 1} 折源模型进行推理 (源阈值: {fold_threshold:.4f})...")

        fold_probs_list = []
        for batch_tokens, batch_rnafm, batch_kmers in test_loader:
            # 转移到设备 (GPU/CPU)
            batch_tokens = batch_tokens.to(device)
            batch_rnafm = batch_rnafm.to(device)
            batch_kmers = batch_kmers.to(device)
            #batch_seqs = batch_seqs.to(device)

            # 前向传播 (确保这4个参数顺序和你的 forward 函数严格一致)
            outputs = model(batch_tokens,batch_kmers, batch_rnafm)

            # 计算 Sigmoid 概率并展平放入列表
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            fold_probs_list.extend(probs)

            # 把当前这一折的所有概率累加到最终概率中
        fold_probs = np.array(fold_probs_list)
        final_probs += fold_probs
        print(f"   第 {i + 1} 折预测完成\n")

final_probs /= num_folds

# 取 5 折验证集最佳阈值的平均值 (作为方案A的合法判别标准)
avg_threshold = sum_thresholds / num_folds

print("=" * 50)
print("📊 集成预测完成")
print(f"   基于源物种算出的平均验证集阈值: {avg_threshold:.4f}")

# 生成最终的预测二分类标签 (0 或 1)
final_predictions = (final_probs >= avg_threshold).astype(int)

print("\n" + "=" * 50)
print("🎯 跨物种预测性能评估 (Cross-Species Metrics)")
print("=" * 50)

# 计算 ACC 和 MCC
acc = accuracy_score(test_labels_np, final_predictions)
mcc = matthews_corrcoef(test_labels_np, final_predictions)

# 计算 AUC (防爆错处理)
try:
    auc_score = roc_auc_score(test_labels_np, final_probs)
except ValueError:
    auc_score = float('nan')

# 计算混淆矩阵并提取 TN, FP, FN, TP
cm = confusion_matrix(test_labels_np, final_predictions)
if cm.shape == (2, 2):
    tn, fp, fn, tp = cm.ravel()
else:
    tn, fp, fn, tp = 0, 0, 0, 0
    if len(cm) == 1: # 极端情况：只预测出了一种类别
        if test_labels_np[0] == 0: tn = cm[0, 0]
        else: tp = cm[0, 0]

# 计算 Specificity (Sp) 和 Sensitivity (Sn)
sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0

print(f"ACC:  {acc:.4f}")
print(f"MCC:  {mcc:.4f}")
print(f"AUC:  {auc_score:.4f}")
print(f"SP:   {sp:.4f}")
print(f"SN:   {sn:.4f}")

print("\n✨ 跨物种预测流程完整结束!")
print(test_path)