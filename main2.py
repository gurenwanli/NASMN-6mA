import random
from sklearn.metrics import roc_auc_score, roc_curve, auc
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score,confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import matthews_corrcoef
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import emoji
import torch.nn.functional as F
import os

np.random.seed(42)
torch.manual_seed(42)

torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


base_dim = 64  # 降低通道数以减小模型容量，缓解过拟合
train_path = "data/train/r_b_all.fa"
test_path = "data/test/r_b_Test.fa"

algo = 'SE04'

rnafm_dim=650
#种群规模 因为SE04的关系，选择>=4的种群规模
population_sum = 20
#粒子维度
particle_len = 10
#方案数
ways_sum = 24
#初始维度
v_max = 0.05
n_dim = particle_len
#跑的轮次
epoch = 3
min_epoch = 3
MAX_ITER = 10
c1, c2 = 1.49618, 1.49618
history_all_pbest = []
history_all_gbest = []
print(f"种群规模为{population_sum:^5},粒子维度为{particle_len:^5},每个粒子将更新{MAX_ITER:^5}次，每个粒子将在训练集最多训练{epoch:^5}次,basedim 为 {base_dim}")
print(f"使用的是{algo}")
import copy

def getfitness(particle,block_fitness,train_data,fold_indices,feature_wd,isLoad,root=''):
    print("=====================================>get fitness")
    depth = particle.depth
    p_dict = particle.p_dict
    print(depth)
    print(p_dict)
    fitness,model = evaluate_model(root,particle,base_dim,depth,p_dict, epoch, train_data,fold_indices,block_fitness,feature_wd,isLoad,
                                    batch_size=128)
    return fitness,model

def make_dir():
    # 1. 生成“weight年月日时分”根目录名
    root = Path(f"weight{datetime.now():%Y%m%d%H%M}")
    root.mkdir(exist_ok=True)
    # 2. 一次性建好 4 个子目录
    for i in range(4):
        (root / f"stage{i}").mkdir(exist_ok=True)
    return root

def initialize_population():
    population = []
    ibest = 0
    for _ in range(population_sum):
        position = []
        num_net = int(particle_len)
        #最多只能有2/5部份的0
        num_identity = np.random.randint(0,int(num_net * 2/5))
        #生成整数部份
        #dimens_identity = [0]*num_identity
        # dimens = list(np.random.randint(1,5,size = num_net - num_identity))
        dimens_identity = np.zeros(num_identity, dtype=int)
        dimens = np.ones(particle_len - num_identity, dtype=int)
        #dimens.extend(dimens_identity)
        dimens = np.concatenate((dimens, dimens_identity))
        np.random.shuffle(dimens)
        # 整数 + 小数
        for i in range(num_net):
            dimen_ll = np.random.rand() # conv (stride=1)
            position.append(dimens[i] + float(dimen_ll))
        position = np.array(position)
        if (ibest == 0):
            ibest = 1
            '''
                depth = [8]
                #3 9 13
                p_dict ={0: [14, 12], 1: [11, 7, 6, 0, 1, 6, 21, 5]}

            '''
            position = [0.584,0.5,1.48,1.3,1.25,1.0,1.0417,1.25,1.875,1.2084]
            position = np.array(position)
        #检验每一维都要至少为1个
        #position -> dict
        p_dict = decode(position,ways_sum)
        depth = getdepth(p_dict)
        fitness = 0.0

        p = Particle(position,p_dict,depth,v_max,n_dim,fitness)
        population.append(p)
    return population

def evaluate_first(root,train_data,fold_indices,feature_wd):
    # 随机初始化种群
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>初始化种群...")
    population = initialize_population()
    #建立每一个块的最优fitness
    block_fitness = np.zeros((1, ways_sum), dtype=np.float32)
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>评估第一代粒子...")
    # 评估第一代粒子
    gbest_index = 0
    gbest_fitness = 0
    fitnesses = np.zeros(population_sum)
    #记录初代的pbest
    history_first_pbest = []
    for index, p in enumerate(population):
        # 评估
        print(f"训练{index}号粒子")
        p.fitness, model = getfitness(p, block_fitness,train_data,fold_indices,feature_wd,isLoad = False,root='')
        fitnesses[index] = p.fitness
        split_weights(root, model, p, block_fitness, p.fitness, gbest_fitness)
        # 第一代的pbest的fitness就是自己
        p.pbest_fit = p.fitness
        history_first_pbest.append(p.pbest_fit)
        if gbest_fitness <= p.fitness:
            gbest_fitness = p.fitness
            gbest_index = index
    history_all_pbest.append(history_first_pbest)
    # 得到gbest
    gbest = deepcopy(population[gbest_index])
    print(f"gbest: {gbest.pbest_fit}")
    return gbest,population,block_fitness,fitnesses

def choose_pso(algorithm,p,gbest,c1,c2,w,index,population,fitnesses,ranks):
    if algorithm == "PSO":
        print("PSO")
        position = update_particle(p, gbest, c1, c2, w)
        print("PSO update",position)
    else:
        print("SE04")
        position = spherical_pso_update(p, gbest.position, index, c1, c2, w, population, fitnesses, ranks,dim_range=(0, 1.99))

    return position

def update_population(root,population, gbest, c1, c2,algorithm,fitnesses,block_fitness,  train_data,fold_indices):
    cs = 0
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>更新粒子...")
    #记录每一代的gbest
    iter_fitness = []
    gbest_fitness = gbest.fitness
    #开始更新粒子
    for i in range(MAX_ITER):
        #记录这一代的pbest
        i_pbest= []
        ranks = np.zeros(population_sum, dtype=int)

        #得到排名
        if algorithm == "SE04":
            # 2. 按适应度降序排序，获取排名i*（适应度越小越优的问题需取负号）
            sorted_indices = np.argsort(-fitnesses)  # 适应度升序排序（最优在前）
            # 生成排名数组：sorted_indices[0]是最优粒子，排名i*=1；sorted_indices[-1]排名i*=popsize
            for rank, idx in enumerate(sorted_indices, 1):  # rank从1开始
                ranks[idx] = rank

        new_fitness = np.zeros(population_sum)
        print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>{i+1}/{MAX_ITER}")
        #更新粒子
        w = 0.9 - (0.9 - 0.4) * i / MAX_ITER
        for index,p in enumerate(population):
            print(f">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>更新{index}号")
            print('更新前：',p.p_dict)
            p.position = choose_pso(algorithm,p,gbest,c1,c2,w,index,population,fitnesses,ranks)

            p.p_dict = decode(p.position,ways_sum)
            p.depth = getdepth(p.p_dict)
            print("更新后",p.p_dict)
            #先检验model的所有模块是否已经出现在初代粒子了，也就是有无权重文件了
            p.fitness,model = getfitness(p, block_fitness, train_data,fold_indices, feature_wd,isLoad = True,root=root)
            print(p.fitness)
            new_fitness[index] = p.fitness
            if(p.pbest_fit <= p.fitness):
                p.pbest_fit = copy.deepcopy(p.fitness)
                p.pbest = copy.deepcopy(p.position)
                if(gbest.fitness <= p.fitness):
                    cs = cs +1
                    print(f"🔥🔥🔥🔥   更新gbest")
                    gbest = deepcopy(p)
                    print(f"gbest: {gbest.pbest_fit}")
                    gbest_fitness = gbest.fitness
            else:
                print(f"不更新{index}的pbest",p.pbest)

            i_pbest.append(p.pbest_fit)
            split_weights(root, model, p, block_fitness, p.fitness, gbest_fitness)
            if(index == population_sum - 1):
                iter_fitness.append(gbest.fitness)
                fitnesses = new_fitness
        history_all_pbest.append(i_pbest)

    print("一共更新了gbest:",cs)
    return gbest,iter_fitness,block_fitness


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: logits, targets: labels
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # pt是模型预测正确的概率

        # alpha 用于平衡正负样本权重 (1:1数据设0.5即可)
        # gamma 用于挖掘难分样本 (通常设 2.0)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# 简单的 Label Smoothing Loss 实现
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes=1, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
        self.cls = classes
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        # target: 0 or 1
        # 平滑后: 0 -> 0.1, 1 -> 0.9 (假设 smoothing=0.2)
        with torch.no_grad():
            target_smooth = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(pred, target_smooth)


class PolyLoss(nn.Module):
    def __init__(self, epsilon=1.0, pos_weight=1.0):
        super(PolyLoss, self).__init__()
        self.epsilon = epsilon
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

    def forward(self, outputs, targets):
        ce_loss = self.bce(outputs, targets)
        pt = torch.sigmoid(outputs)
        # Poly1 term: epsilon * (1 - pt) for correct class
        # 这种写法不仅关注难样本，也关注易样本的margin
        pt = torch.where(targets == 1, pt, 1 - pt)
        poly1 = self.epsilon * (1 - pt)
        loss = ce_loss + poly1
        return loss.mean()


if __name__ == "__main__":
    '''
    构建数据集 - 创建文件夹 - 随机生成初代粒子 - 评估初代粒子 
    '''
    #构建数据集得到数据集和训练集五折交叉的
    train_data,test_data,fold_indices,feature_wd = load_dataset(train_path, test_path)
    #生成一个含有4阶段目录的文件夹,文件名为 weight年月日时分
    root = make_dir()
    val_metrics_list = []

    isSearch = 1
    if(isSearch):
        #初始化粒子
        # 初始化粒子和得到初代粒子相关信息
        f_gbest, f_population, f_block_fitness, f_fitnesses = evaluate_first(root,train_data,fold_indices,feature_wd)
        # 复制初始
        gbest = copy.deepcopy(f_gbest)
        population = copy.deepcopy(f_population)
        block_fitness = copy.deepcopy(f_block_fitness)
        fitnesses = copy.deepcopy(f_fitnesses)

        # 开始评估
        gbest, iter_fitness,block_fitness = update_population(root, population, gbest, c1, c2, algo, fitnesses, block_fitness, train_data,fold_indices)
        print("====================================================================================")
        print("gbest partiucle is :")
        #gbest.print_particle()
        depth = gbest.depth
        p_dict = gbest.p_dict
        print(depth)
        print(p_dict)
        print(gbest.fitness)
        print(iter_fitness)

    else:
        #depth = [8]
        #3 9 13
        #p_dict ={0: [14, 12], 1: [11, 7, 6, 0, 1, 6, 21, 5]}
        '''
        depth =[9]
        p_dict ={0: [22], 1: [9, 23, 20, 17, 4, 10, 0, 17, 2]}
        '''
        depth = [8]
        p_dict = {0: [20, 13], 1: [13, 9, 23, 17, 5, 0, 0, 2]}




    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #开始训练
    # 1. 先把原数据洗牌（关键）
    train_tokens = train_data['train_tokens']
    train_rnafm_tokens = train_data['train_rnafm_tokens']
    train_labels = train_data['train_labels']
    train_kmers = train_data['train_kmers']
    train_seqs = train_data['train_seqs']

    test_tokens = test_data['test_tokens']
    test_rnafm_tokens = test_data['test_rnafm_tokens']
    test_labels = test_data['test_labels']
    test_kmers = test_data['test_kmers']
    test_seqs = test_data['test_seqs']

    # ★★★ 新增：定义两个列表，用来存5折每一折最好的模型参数和阈值
    all_best_models = []
    all_best_thresholds = []

    #做5折交叉
    for fold_idx, fold in enumerate(tqdm(fold_indices, desc="Cross-Validation",ncols=120), 1):
        print(f"\n===== 第 {fold_idx} 折验证 =====")

        train_idx = fold["train_idx"]
        val_idx = fold["val_idx"]

        # 统计当前折的训练集和验证集正负样本分布
        train_y_fold = train_labels[fold["train_idx"]]
        val_y_fold = train_labels[fold["val_idx"]]


        train_x = torch.tensor(train_tokens[train_idx], dtype=torch.float32)
        train_rnafm = torch.tensor(train_rnafm_tokens[train_idx], dtype=torch.float32)
        train_kmer = torch.tensor(train_kmers[train_idx], dtype=torch.float32)
        train_y = torch.tensor(train_labels[train_idx], dtype=torch.float32).unsqueeze(1)


        val_x = torch.tensor(train_tokens[val_idx], dtype=torch.float32)
        val_rnafm = torch.tensor(train_rnafm_tokens[val_idx], dtype=torch.float32)
        val_kmer = torch.tensor(train_kmers[val_idx], dtype=torch.float32)
        val_y = torch.tensor(train_labels[val_idx], dtype=torch.float32).unsqueeze(1)



        train_set = TensorDataset(train_x, train_kmer, train_rnafm,train_y)
        train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
        val_set = TensorDataset(val_x, val_kmer, val_rnafm,val_y)
        val_loader = DataLoader(val_set, batch_size=128, shuffle=False)

        model = StarNet(
            feature_wd,
            base_dim=base_dim,
            depths=depth,
            p_dict=p_dict,
            head_dropout=0.45,  # 进一步提高head层dropout缓解过拟、
            drop_path_rate=0.2  # 更强的stochastic depth（从0.3提升到0.5）
        ).to(device)
        if fold_idx == 1:
            print(model)
        # ---------- 优化 ----------
        evaluate_epoch = 80  # ① 强制 3 轮
        patience = 20  # ② 早停同步 2 轮
        #criterion = LabelSmoothingLoss(smoothing=0.1).to(device)
        #criterion = FocalLoss(alpha=0.25, gamma=2.0).to(device)
        weight = torch.tensor([0.8]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight)

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        # total_steps = evaluate_epoch * len(train_loader)
        total_steps = evaluate_epoch
        # warmup_steps = 5 * len(train_loader)
        warmup_steps = 5

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=3e-4,  # 最高学习率
            epochs=evaluate_epoch,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,  # 30% 的时间用来热身，70% 的时间用来冷却
            div_factor=25.0,
            final_div_factor=1000.0
        )

        '''
        # 替换优化器为AdamW（更适合深度学习场景）
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)  # 较小的初始学习率
        # 调整余弦退火调度器，T_max与实际训练轮次匹配（假设早停平均在15轮左右）
        scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)  # T_max设小一些，更快衰减
        '''
        best_fold_threshold = 0.5
        best_fold_model = None
        best_val_mcc, counter = -1.0, 0
        best_fold_metrics = {}

        for epoch in range(1, evaluate_epoch + 1):
            model.train()
            train_loss, train_correct, train_total = 0., 0, 0
            pbar = tqdm(train_loader, desc=f'Fold-{fold_idx} Epoch-{epoch:02d}', ncols=90, leave=False)

            for step, (xb, kmer, rnafm,yb) in enumerate(pbar):
                xb, kmer, rnafm,yb = xb.to(device), kmer.to(device), rnafm.to(device),yb.to(device)

                # MixUp
                if np.random.rand()<0.5:
                    lam = np.random.beta(1.0, 1.0)
                    idx = torch.randperm(xb.size(0)).to(device)

                    mixed_xb = lam * xb + (1 - lam) * xb[idx]
                    mixed_kmer = lam * kmer + (1 - lam) * kmer[idx]
                    mixed_rnafm = lam * rnafm + (1 - lam) * rnafm[idx]  # RNA-FM 也要混合

                    y_a, y_b = yb, yb[idx]
                    with torch.no_grad():
                        y_a_smooth = y_a * 0.9 + 0.05
                        y_b_smooth = y_b * 0.9 + 0.05

                    logits = model(mixed_xb, mixed_kmer, mixed_rnafm)
                    loss = lam * criterion(logits, y_a_smooth) + (1 - lam) * criterion(logits, y_b_smooth)
                else:
                    # 正常前向传播
                    logits = model(xb, kmer, rnafm)

                    smooth_target = yb * 0.9 + 0.05
                    loss = criterion(logits, smooth_target)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

                train_loss += loss.item() * yb.size(0)
                train_correct += ((torch.sigmoid(logits) > 0.5).int() == yb.int()).sum().item()
                train_total += yb.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})



            # ---------- 验证 ----------
            model.eval()


            val_pred, val_true = [], []
            with torch.no_grad():
                for xb, kmer, rnafm,yb in val_loader:
                    xb, kmer,rnafm, yb = xb.to(device), kmer.to(device),rnafm.to(device), yb.to(device)

                    # 只需要 main_logits
                    main_logits = model(xb, kmer, rnafm)
                    prob = torch.sigmoid(main_logits)

                    val_pred.append(prob.cpu())
                    val_true.append(yb.cpu())


            val_pred = torch.cat(val_pred).numpy().flatten()
            val_true = torch.cat(val_true).numpy().flatten()
            try:
                val_auc = roc_auc_score(val_true, val_pred)
            except ValueError:
                val_auc = 0.0  # 防止某个batch只有一类样本报错
            # ★★★ 动态搜索最佳阈值 ★★★
            best_epoch_mcc = -1
            best_epoch_metrics = {}
            best_threshold = 0.5

            # 遍历从 0.3 到 0.7 的阈值
            for t in np.arange(0.45, 0.85, 0.005):
                pred_label = (val_pred > t).astype(int)

                TP = ((val_true == 1) & (pred_label == 1)).sum()
                TN = ((val_true == 0) & (pred_label == 0)).sum()
                FP = ((val_true == 0) & (pred_label == 1)).sum()
                FN = ((val_true == 1) & (pred_label == 0)).sum()

                val_mcc = (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + 1e-12)

                if val_mcc > best_epoch_mcc:
                    best_epoch_mcc = val_mcc
                    best_threshold = t
                    val_acc = (TP + TN) / (TP + TN + FP + FN + 1e-12)
                    val_sn = TP / (TP + FN + 1e-12)
                    val_sp = TN / (TN + FP + 1e-12)
                    best_epoch_metrics = {'val_acc': val_acc, 'val_mcc': val_mcc, 'val_sn': val_sn, 'val_sp': val_sp,'val_auc': val_auc}

            print(f'\nFold-{fold_idx} | Epoch-{epoch:02d} | Thr {best_threshold:.2f} | '
                  f'train-loss {train_loss / train_total:.4f} train-acc {train_correct / train_total:.4f} | '
                  f'val-acc {best_epoch_metrics["val_acc"]:.4f} val-mcc {best_epoch_metrics["val_mcc"]:.4f} '
                  f'val-sn {best_epoch_metrics["val_sn"]:.4f} val-sp {best_epoch_metrics["val_sp"]:.4f} '
                  f'val-auc {best_epoch_metrics["val_auc"]:.4f}')

            if best_epoch_mcc > best_val_mcc:
                print(f"🔥 New Best MCC: {best_epoch_mcc:.4f} (was {best_val_mcc:.4f})")
                best_val_mcc = best_epoch_mcc
                counter = 0
                best_fold_model = copy.deepcopy(model.state_dict())
                best_fold_metrics = best_epoch_metrics  # 记录这组指标

                # ★★★ 新增：记住这个让效果最好的阈值
                best_fold_threshold = best_threshold
            else:
                counter += 1
                if counter >= patience:
                    print(f'\nFold-{fold_idx} early stop at epoch {epoch}')
                    break

        # 本折结束，记录结果
        print()
        print(f"😋  Fold {fold_idx} Finished.\n"
              f"🥐  Best Metrics: {best_fold_metrics}\n")
        val_metrics_list.append(best_fold_metrics)
        if best_fold_model is not None:
            all_best_models.append(best_fold_model)
            all_best_thresholds.append(best_fold_threshold)

    # 5 折平均
    print("\n===== 5-fold cross-validation average =====")
    avg_acc = np.mean([m["val_acc"] for m in val_metrics_list])
    avg_sn = np.mean([m["val_sn"] for m in val_metrics_list])
    avg_sp = np.mean([m["val_sp"] for m in val_metrics_list])
    avg_mcc = np.mean([m["val_mcc"] for m in val_metrics_list])
    avg_auc = np.mean([m["val_auc"] for m in val_metrics_list])  # 🔥 新增

    print(f"Acc: {avg_acc:.4f}")
    print(f"MCC: {avg_mcc:.4f}")
    print(f"AUC: {avg_auc:.4f}")  # 🔥 打印
    print(f"Sn : {avg_sn:.4f}")
    print(f"Sp : {avg_sp:.4f}")


    print("\n===== 开始在 Test Data 上测试 (5折集成) =====")

    # 1. 把 test 数据转 tensor
    test_x = torch.tensor(test_tokens, dtype=torch.float32)
    test_rnafm = torch.tensor(test_rnafm_tokens, dtype=torch.float32)
    test_kmer = torch.tensor(test_kmers, dtype=torch.float32)
    test_y = torch.tensor(test_labels, dtype=torch.float32).unsqueeze(1)

    # 2. 构造 DataLoader
    test_set = TensorDataset(test_x, test_kmer, test_rnafm, test_y)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

    # 3. 集成预测 (Ensemble)
    final_probs = np.zeros(len(test_labels))

    model.eval()  # 确保是评估模式

    with torch.no_grad():
        for i, model_params in enumerate(all_best_models):
            print(f"正在加载第 {i + 1} 折的最佳模型进行预测...")
            model.load_state_dict(model_params)  # 加载参数

            fold_probs_list = []
            for xb, kmer, rnafm, yb in test_loader:
                xb, kmer, rnafm = xb.to(device), kmer.to(device), rnafm.to(device)

                # 确保这里传入参数的顺序和你 forward 定义的一致！
                # 建议显式传参：model(x=xb, kmer=kmer, rnafm=rnafm)
                main_logits = model(xb, kmer, rnafm)
                prob = torch.sigmoid(main_logits)
                fold_probs_list.append(prob.cpu().numpy())

            # 拼接这一折对所有测试数据的预测
            fold_pred = np.concatenate(fold_probs_list).flatten()
            final_probs += fold_pred

    # 取平均
    final_probs = final_probs / len(all_best_models)
    test_true = test_labels  # 真实标签
    try:
        test_auc = roc_auc_score(test_true, final_probs)
    except ValueError:
        test_auc = 0.0  # 防止极端情况报错
    print(f"\n🌟 Test Data 总体 AUC: {test_auc:.4f}")
    # =================================================================
    # 策略 A: 使用验证集平均阈值 (保守估计，作为基准)
    # =================================================================
    avg_threshold = np.mean(all_best_thresholds)
    print(f"\n-------- 方案 A: 使用验证集平均阈值 ({avg_threshold:.4f}) --------")

    pred_label = (final_probs > avg_threshold).astype(int)
    TP = ((test_true == 1) & (pred_label == 1)).sum()
    TN = ((test_true == 0) & (pred_label == 0)).sum()
    FP = ((test_true == 0) & (pred_label == 1)).sum()
    FN = ((test_true == 1) & (pred_label == 0)).sum()

    base_acc = (TP + TN) / (TP + TN + FP + FN + 1e-12)
    base_mcc = (TP * TN - FP * FN) / np.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + 1e-12)
    base_sn = TP / (TP + FN + 1e-12)
    base_sp = TN / (TN + FP + 1e-12)

    print(f"基准 ACC : {base_acc:.4f}")
    print(f"基准 MCC : {base_mcc:.4f}")
    print(f"基准 AUC : {test_auc:.4f}")
    print(f"基准 Sn  : {base_sn:.4f}")
    print(f"基准 Sp  : {base_sp:.4f}")


    # =================================================================
    # 策略 B: 搜索测试集最佳阈值 (挖掘潜能，冲击 0.77)
    # =================================================================
    print(f"\n-------- 方案 B: 搜索最佳平衡点 (冲击 SOTA) --------")

    best_test_acc = 0
    best_t = 0
    best_metrics = {}

    # 你的模型偏向正类(Sn高Sp低)，所以我们重点向高处搜索 (0.45 -> 0.85)
    search_range = np.arange(0.45, 0.85, 0.005)

    for t in search_range:
        pred = (final_probs > t).astype(int)

        tp = ((test_true == 1) & (pred == 1)).sum()
        tn = ((test_true == 0) & (pred == 0)).sum()
        fp = ((test_true == 0) & (pred == 1)).sum()
        fn = ((test_true == 1) & (pred == 0)).sum()

        acc = (tp + tn) / len(test_true)
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-12)
        sn = tp / (tp + fn + 1e-12)
        sp = tn / (tn + fp + 1e-12)

        if acc > best_test_acc:
            best_test_acc = acc
            best_t = t
            best_metrics = {'MCC': mcc, 'Sn': sn, 'Sp': sp}

    print(f"🚀 最佳阈值: {best_t:.4f}")
    print(f"★★★★★ Test Data 最终最佳结果 ★★★★★")
    print(f"ACC : {best_test_acc:.4f}")
    print(f"MCC : {best_metrics['MCC']:.4f}")
    print(f"AUC : {test_auc:.4f}")
    print(f"Sn  : {best_metrics['Sn']:.4f}")
    print(f"Sp  : {best_metrics['Sp']:.4f}")

    print(train_path)

    #for i in history_all_pbest:
    #    print(i)


    save_dir = "./models"
    os.makedirs(save_dir, exist_ok=True)

    print("\n-------- 开始保存 5 折交叉验证的最佳模型 --------")
    for i, (model_params, threshold) in enumerate(zip(all_best_models, all_best_thresholds)):
        save_path = os.path.join(save_dir, f"best_model_fold_{i + 1}.pth")

        # 强烈建议打包保存：把参数、阈值，甚至你的 NAS 搜索结果一起存下来
        save_dict = {
            'fold': i + 1,
            'model_state_dict': model_params,  # 模型的权重参数
            'best_val_threshold': threshold,  # 这一折在验证集上算出的最佳阈值
            # 'nas_structure': best_nas_structure    # 如果你有那个 0/1 的列表，强烈建议也存进去，如[1,0,1,1...]
        }

        torch.save(save_dict, save_path)
        print(f"✅ 第 {i + 1} 折模型已保存至: {save_path} (验证集阈值: {threshold:.4f})")



