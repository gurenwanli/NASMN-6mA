# evaluate.py  |  2025-06-25 强制 3 epoch 对齐版
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, matthews_corrcoef
from tqdm import tqdm
import warnings, os, copy
from starnet import StarNet
from weight import load_weights

warnings.filterwarnings("ignore", category=UserWarning)
os.environ['CUDNN_LOGLEVEL'] = '0'


class LabelSmoothingLoss(nn.Module):
    def __init__(self, smoothing=0.2):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        with torch.no_grad():
            target = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(pred, target)


def check_block(p_dict,block_fitness):
    particle_dict = p_dict[1]
    for i in particle_dict:
        if block_fitness[0][i] <= 0:
            print("发现未出现过的block")
            return False
    return True

def train_one_fold(fold_idx, train_idx, val_idx,
                   train_input, train_kmers, train_labels,
                   base_dim, depth, p_dict, feature_wd,
                   batch_size, device, isLoad, root, particle, block_fitness,evaluate_epoch):
    # ---------- 数据 ----------
    train_x = torch.tensor(train_input[train_idx], dtype=torch.float32)
    train_kmer = torch.tensor(train_kmers[train_idx], dtype=torch.float32)
    train_y = torch.tensor(train_labels[train_idx], dtype=torch.float32).unsqueeze(1)

    val_x = torch.tensor(train_input[val_idx], dtype=torch.float32)
    val_kmer = torch.tensor(train_kmers[val_idx], dtype=torch.float32)
    val_y = torch.tensor(train_labels[val_idx], dtype=torch.float32).unsqueeze(1)

    train_set = TensorDataset(train_x, train_kmer, train_y)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_set = TensorDataset(val_x, val_kmer, val_y)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # ---------- 模型 ----------
    model = StarNet(
        rnafm_dim=feature_wd,
        base_dim=base_dim,
        depths=depth,
        p_dict=p_dict,
        head_dropout=0.2,
        drop_path_rate=0.1
    ).to(device)

    best_val_mcc = -1.0
    best_val_acc = -1.0
    best_fold_model = None  # 用于存储最佳时刻的权重


    #检查一下是否全部都有
    if isLoad:
        isLoad = check_block(p_dict,block_fitness)

    if isLoad:
        print("load All weights")
        evaluate_epoch = 3
        load_weights(root, model, particle, block_fitness)   # 有就加载，没有就算

        start_lr = 1e-4
        optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr, weight_decay=1e-5)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=start_lr,
            epochs=evaluate_epoch,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
            div_factor=25.0,
            final_div_factor=100.0
        )
        scheduler_type = "step"

    else:
        print("can not load all weights")
        evaluate_epoch = 6
        start_lr = 1e-3  # 较高的学习率
        optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr, weight_decay=1e-4)  # 弱正则化

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=start_lr,
            epochs=evaluate_epoch,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,  # 前 30% 热身
            div_factor=10.0,
            final_div_factor=100.0
        )
        scheduler_type = "step"

    # ---------- 优化 ----------
    pos_weight = torch.tensor([0.8]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # 早停逻辑 (NAS 搜索时 patience 可以设小一点，或者跟随主程序)
    patience = 5
    counter = 0



    # ---------- 训练 ----------
    for epoch in range(1, evaluate_epoch + 1):
        model.train()
        train_loss, train_correct, train_total = 0., 0, 0

        pbar = tqdm(train_loader, desc=f'Fold-{fold_idx} Epoch-{epoch:02d}', ncols=100, leave=False)

        for step, (xb, kmer, yb) in enumerate(pbar):
            xb, kmer, yb = xb.to(device), kmer.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb, kmer)
            smooth_target = yb * 0.9 + 0.05
            loss = criterion(logits, smooth_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            if scheduler_type == "step":
                scheduler.step()


            train_loss += loss.item() * yb.size(0)
            train_correct += ((torch.sigmoid(logits) > 0.5).int() == yb.int()).sum().item()
            train_total += yb.size(0)
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        if scheduler_type == "epoch":
            scheduler.step()
        # ---------- 验证 ----------
        model.eval()
        val_probs, val_true = [], []
        with torch.no_grad():
            for xb, kmer, yb in val_loader:
                xb, kmer = xb.to(device), kmer.to(device)
                prob = torch.sigmoid(model(xb, kmer))
                val_probs.append(prob.cpu().numpy())
                val_true.append(yb.cpu().numpy())

        val_pred_all = np.concatenate(val_probs).flatten()
        val_true_all = np.concatenate(val_true).flatten()

        epoch_best_mcc = -1.0

        # 粗搜步长 0.05 即可
        for t in np.arange(0.45, 0.81, 0.02):
            preds = (val_pred_all > t).astype(int)
            tp = ((val_true_all == 1) & (preds == 1)).sum()
            tn = ((val_true_all == 0) & (preds == 0)).sum()
            fp = ((val_true_all == 0) & (preds == 1)).sum()
            fn = ((val_true_all == 1) & (preds == 0)).sum()

            denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            if denom == 0: denom = 1e-12
            mcc = (tp * tn - fp * fn) / denom

            if mcc > epoch_best_mcc:
                epoch_best_mcc = mcc
                epoch_best_acc = (tp+tn)/(tp+tn+fp+fn)

        # 更新最佳记录
        if epoch_best_mcc > best_val_mcc:
            print(f'update val MCC:{epoch_best_mcc:.4f} val_acc:{epoch_best_acc:.4f}')
            best_val_mcc = epoch_best_mcc
            best_val_acc = epoch_best_acc
            counter = 0
            # 保存当前最佳状态，用于返回
            best_fold_model = copy.deepcopy(model.state_dict())
        else:
            counter += 1
            print("patience + 1")
            if counter >= patience:
                break

        # [关键] 恢复本折最佳权重
    if best_fold_model is not None:
            model.load_state_dict(best_fold_model)
        # 释放显存
    del optimizer, scheduler
    torch.cuda.empty_cache()
    print(f"😊  第{fold_idx}折的最佳情况 ：val_mcc:{best_val_mcc:.4f}, val_acc:{best_val_acc:.4f}")
    return best_val_mcc, model




# ========== 对外接口：强制 3 轮 ==========
def evaluate_model(root, particle, base_dim, depth, p_dict, evaluate_epoch,
                   train_data, fold_indices, block_fitness, feature_wd,
                   isLoad=False, batch_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_input = train_data['train_tokens']
    train_kmers = train_data['train_kmers']
    train_labels = train_data['train_labels']

    fold_mcc = []
    best_model = None
    best_mcc = -1

    for fold_idx, fold in enumerate(fold_indices, 1):
        mcc, model = train_one_fold(
            fold_idx, fold["train_idx"], fold["val_idx"],
            train_input, train_kmers, train_labels,
            base_dim, depth, p_dict, feature_wd,
            batch_size, device, isLoad, root, particle, block_fitness,evaluate_epoch=5)
        fold_mcc.append(mcc)
        if mcc > best_mcc:
            best_mcc = mcc
            best_model = copy.deepcopy(model)
        if fold_idx <=1 :
            break

    avg_mcc = np.mean(fold_mcc)
    print(f'\n===== ✅  avg MCC: {avg_mcc:.4f} =====')
    return avg_mcc, best_model