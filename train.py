import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from starnet_old import *
from tqdm import tqdm  # 确保导入tqdm
from sklearn.metrics import recall_score, accuracy_score, matthews_corrcoef  # 新增指标计算库

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------- 3. 数据集封装 ----------
class SeqData(TensorDataset):
    def __init__(self, x, y):
        super().__init__(x, y)
    def __getitem__(self, idx):
        return self.tensors[0][idx], self.tensors[1][idx]

def train_one_fold(x_tr, y_tr, x_val, y_val, x_te, y_te, fold,base_dim, depth, p_dict):
    #扩展维度

    #封装数据
    train_loader = DataLoader(SeqData(x_tr, y_tr), batch_size=64, shuffle=True)
    val_loader   = DataLoader(SeqData(x_val, y_val), batch_size=128)
    test_loader  = DataLoader(SeqData(x_te, y_te), batch_size=128)
    #生成模型
    model = StarNet(base_dim, depth, p_dict).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_auroc = 0.0
    patience = 5
    counter = 0

    for epoch in tqdm(range(1, 101), desc=f"Fold {fold} Training", unit="epoch"):
        # ---- train ----
        model.train()
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch} Train", leave=False, unit="batch")
        for xb, yb in train_pbar:
            xb, yb = xb.to(device), yb.to(device).view(-1, 1).float()
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            # 在进度条上显示当前batch的损失
            train_pbar.set_postfix({"train_loss": f"{loss.item():.4f}"})

        # ---- val ----
        model.eval()
        with torch.no_grad():
            #得到验证集的输出
            y_pred_val = torch.cat([model(xv.to(device)) for xv, _ in val_loader])
            y_true_val = torch.cat([yv for _, yv in val_loader]).view(-1, 1).float()
            val_loss = criterion(y_pred_val, y_true_val.to(device)).item()
            # val_acc = ((torch.sigmoid(y_pred_val) > 0.5) == y_true_val.to(device)).float().mean().item()

            # 计算验证集预测概率和二值化结果
            y_pred_proba_val = torch.sigmoid(y_pred_val).cpu().numpy()
            y_pred_val_bin = (y_pred_proba_val > 0.5).astype(int).flatten()
            y_true_val_np = y_true_val.cpu().numpy().flatten()

            # 计算验证集指标
            val_acc = accuracy_score(y_true_val_np, y_pred_val_bin)
            val_sens = recall_score(y_true_val_np, y_pred_val_bin)  # 灵敏度=召回率
            val_spec = recall_score(y_true_val_np, y_pred_val_bin, pos_label=0)
            val_mcc = matthews_corrcoef(y_true_val_np, y_pred_val_bin)

            # 打印验证集指标
        tqdm.write(
            f"Epoch {epoch} Val | "
            f"valAcc: {val_acc:.4f} | "
            f"valSens: {val_sens:.4f} | "
            f"valSpec: {val_spec:.4f} | "
            f"valMCC: {val_mcc:.4f}"
        )

        # ---- early stopping ----
        if val_acc > best_val_auroc:
            best_val_auroc = val_acc
            counter = 0
            torch.save(model.state_dict(), f'fold{fold}_best.pt')
        else:
            counter += 1
            if counter >= patience:
                tqdm.write(f"Early stopping at epoch {epoch}")
                break

    # ---- test ----
    model.load_state_dict(torch.load(f'fold{fold}_best.pt'))
    model.eval()
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc=f"Fold {fold} Testing", unit="batch")
        y_pred_te = torch.cat([model(xt.to(device)) for xt, _ in test_pbar])
        y_true_te = torch.cat([yt for _, yt in test_loader]).view(-1, 1).float()
       # test_acc = ((torch.sigmoid(y_pred_te) > 0.5) == y_true_te.to(device)).float().mean().item()
        # 计算测试集预测概率和二值化结果


        y_pred_proba_te = torch.sigmoid(y_pred_te).cpu().numpy()
        y_pred_te_bin = (y_pred_proba_te > 0.5).astype(int).flatten()
        y_true_te_np = y_true_te.cpu().numpy().flatten()
        # 计算测试集四个指标
        test_acc = accuracy_score(y_true_te_np, y_pred_te_bin)
        test_sens = recall_score(y_true_te_np, y_pred_te_bin)  # 灵敏度
        test_spec = recall_score(y_true_te_np, y_pred_te_bin, pos_label=0)  # 特异性
        test_mcc = matthews_corrcoef(y_true_te_np, y_pred_te_bin)  # 马修斯相关系数

    # 输出测试集四个指标
    print(f'\nFold {fold} Test Results:')
    print(f'Accuracy: {test_acc:.4f}')
    print(f'Sensitivity (Recall): {test_sens:.4f}')
    print(f'Specificity: {test_spec:.4f}')
    print(f'Matthews Correlation Coefficient: {test_mcc:.4f}\n')
    return test_acc, test_sens, test_spec, test_mcc