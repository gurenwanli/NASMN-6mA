'''
[4, 1, 6, 5]
{1: [3, 3, 5, 8], 2: [9], 3: [1, 4, 0, 1, 15, 8], 4: [18, 0, 16, 13, 9]}
'''
from rna2vec.data_loader import load_dataset
from pathlib import Path
import numpy as np
from datetime import datetime
from particle import *
from pso import *
from evaluate import evaluate_model
from weight import *
from SE04 import spherical_pso_update
from starnet import *
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import matthews_corrcoef


base_dim = 32
root = "/root/autodl-tmp/weight202512101617"
train_path = "data/train/h_b_all.fa"
test_path = "data/test/h_b_Test.fa"
depth = [4, 1, 6, 5]
p_dict ={1: [3, 3, 5, 8], 2: [9], 3: [1, 4, 0, 1, 15, 8], 4: [18, 0, 16, 13, 9]}

block_fitness = [ [1 for j in range(20)] for i in range(4)]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = StarNet(base_dim, depth, p_dict).to(device)
evaluate_epoch = 30

p = Particle(0,p_dict,depth,0,0,0)

flag = load_weights(root, model, p, block_fitness)
if not flag:
    print('load all weight')

train_data,test_data,fold_indices = load_dataset(train_path, test_path)
test_input = test_data['test_tokens']
test_labels = test_data['test_labels']

print('train pos ratio', train_data['train_labels'].mean())
print('test  pos ratio', test_data['test_labels'].mean())


fitness,model = evaluate_model(root,p,base_dim,depth,p_dict, 15, train_data,fold_indices,block_fitness,True,
                   batch_size=64)


print("\n===== 测试集最终评估 =====")

test_x = torch.tensor(test_input, dtype=torch.float32)
test_y = torch.tensor(test_labels, dtype=torch.float32).unsqueeze(1)
test_pred, test_true = [], []

model.eval()
with torch.no_grad():
    for xb, yb in DataLoader(TensorDataset(test_x, test_y), batch_size=64):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        prob = torch.sigmoid(logits)
        test_pred.append(prob.cpu())
        test_true.append(yb.cpu())

test_pred = torch.cat(test_pred).numpy().flatten()
test_true = torch.cat(test_true).numpy().flatten()
test_pred_label = (test_pred > 0.5).astype(int)
# ------ 测试集 MCC / sN / SP ------
TP_test = ((test_true == 1) & (test_pred_label == 1)).sum()
TN_test = ((test_true == 0) & (test_pred_label == 0)).sum()
FP_test = ((test_true == 0) & (test_pred_label == 1)).sum()
FN_test = ((test_true == 1) & (test_pred_label == 0)).sum()

mcc_test = (TP_test * TN_test - FP_test * FN_test) / np.sqrt(
    (TP_test + FP_test) * (TP_test + FN_test) * (TN_test + FP_test) * (TN_test + FN_test) + 1e-12)
sn_test = TP_test / (TP_test + FN_test + 1e-12)  # 敏感性
sp_test = TN_test / (TN_test + FP_test + 1e-12)  # 特异性

test_metrics = {
    "test_acc": accuracy_score(test_true, test_pred_label),
    "test_precision":
        precision_recall_fscore_support(test_true, test_pred_label, average="binary", zero_division=0)[0],
    "test_recall":
        precision_recall_fscore_support(test_true, test_pred_label, average="binary", zero_division=0)[1],
    "test_f1": precision_recall_fscore_support(test_true, test_pred_label, average="binary", zero_division=0)[
        2],
    "test_auc": roc_auc_score(test_true, test_pred),
    "test_sn": sn_test,
    "test_sp": sp_test,
    "test_mcc": mcc_test,

}

for k, v in test_metrics.items():
    print(f"{k}: {v:.4f}")