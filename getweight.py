import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
import os
from rna2vec.data_loader import load_dataset
from starnet import *  # 替换为你的模型文件

# 1. 加载测试集数据
train_path = "data/train/h_b_all.fa"
test_path = "data/test/h_b_Test.fa"
_, test_data, _, feature_wd = load_dataset(train_path, test_path)

# 注意：这里我们需要原始的字符串序列 (seqs) 和标签
test_seqs = test_data['test_seqs']
test_labels = np.array(test_data['test_labels'])

test_tokens_t = torch.tensor(test_data['test_tokens'], dtype=torch.float32)
test_rnafm_t = torch.tensor(test_data['test_rnafm_tokens'], dtype=torch.float32)
test_kmers_t = torch.tensor(test_data['test_kmers'], dtype=torch.float32)

# 把不需要进模型的 test_seqs 和 test_labels 放在循环外面按索引对应即可
test_dataset = TensorDataset(test_tokens_t, test_rnafm_t, test_kmers_t)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. 实例化模型并加载第一折的权重
depth = [8]
p_dict = {0: [20, 13], 1: [13, 9, 23, 17, 5, 0, 0, 2]}
model = StarNet(feature_wd, base_dim=64, depths=depth, p_dict=p_dict, head_dropout=0.45, drop_path_rate=0.2).to(device)

# 这里假设你加载 fold 1 的模型来提取注意力
checkpoint = torch.load("./models/best_model_fold_5.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 3. 收集数据的容器
all_probs = []
all_weights = []

print("🔍 开始提取所有测试集样本的 Attention 权重...")
with torch.no_grad():
    for batch_tokens, batch_rnafm, batch_kmers in test_loader:
        batch_tokens = batch_tokens.to(device)
        batch_rnafm = batch_rnafm.to(device)
        batch_kmers = batch_kmers.to(device)

        # 调用 forward 并要求返回 weights (确保你的 forward 已经加了 return_attn 开关)
        logits, weights = model(batch_tokens, batch_kmers, batch_rnafm)

        probs = torch.sigmoid(logits).cpu().numpy().flatten()
        weights = weights.cpu().numpy()  # 形状应该是 [Batch_size, 41]

        all_probs.extend(probs)
        all_weights.extend(weights)  # 这是一个包含了所有一维数组的列表

# 4. 把所有信息打包进 Pandas DataFrame 保存，方便后续筛选！
df = pd.DataFrame({
    'Sequence': test_seqs,
    'True_Label': test_labels,
    'Predict_Prob': all_probs,
    'Attention_Weights': all_weights  # 这一列存的是 numpy 数组
})

# 保存为 pickle 文件（因为 csv 不好直接存 numpy 数组）
df.to_pickle("test_attention_weights.pkl")
print("✅ 提取完成！已保存至 test_attention_weights.pkl")