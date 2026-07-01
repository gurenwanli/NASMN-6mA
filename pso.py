import numpy as np
from copy import deepcopy
import random

def check_position(position):
    #统计每个整数的数量
    zhengshu_sum = [0,0,0,0]
    index_0 = []
    index_1 = []
    index_2 = []
    index_3 = []
    for index,num in enumerate(position):
        if num <1:
            zhengshu_sum[0]+=1
            index_0.append(index)
        elif 1<= num <2:
            zhengshu_sum[1]+=1
            index_1.append(index)
        elif 2<= num <3:
            zhengshu_sum[2]+=1
            index_2.append(index)
        elif 3<= num <4:
            zhengshu_sum[3]+=1
            index_3.append(index)

    random.shuffle(index_0)
    random.shuffle(index_1)
    random.shuffle(index_2)
    random.shuffle(index_3)

    missing = []
    for index,i in enumerate(zhengshu_sum):
        if index==0:
            continue
        if i==0:
            missing.append(index)

    if len(missing)>0:
        for i in missing:
            if zhengshu_sum[0]>0:
                index = index_0.pop(0)
                position[index] += i
                zhengshu_sum[0]-=1
            elif zhengshu_sum[1]>1:
                index = index_1.pop(0)
                position[index] = position[index] - 1.0 +float(i)
                zhengshu_sum[1] -= 1
            elif zhengshu_sum[2]>1:
                index = index_2.pop(0)
                position[index] = position[index] - 2.0 +float(i)
                zhengshu_sum[2] -= 1
            elif zhengshu_sum[3]>1:
                index = index_3.pop(0)
                position[index] = position[index] - 3.0 +float(i)
                zhengshu_sum[3] -= 1

            zhengshu_sum[i]+=1

    return position

def repair_position(p):
    small = np.where(p.position < 1.0)[0]  # <1 的下标
    max_small = len(p.position) * 0.75 # 最多 24 维个0
    if small.size <= max_small:
        return
    rng = np.random.default_rng()
    # 拉回个数：超标数 - 24
    pull = rng.choice(small, size=small.size - max_small, replace=False)
    # 拉回 [1, 5) 区间
    p.position[pull] = rng.uniform(1.0, 3.99, size=pull.size)

def boundary_check(p):        # 注意现在传整个粒子
    for i in range(len(p.position)):
        if p.position[i] > 3.99:
            p.position[i] = 2 * 3.99 - p.position[i]
            p.veloc[i] *= -0.5          # 速度反向并衰减
        if p.position[i] < 0:
            p.position[i] = -p.position[i]
            if p.position[i] > 3.99:
                p.position[i] = 2 * 3.99 - p.position[i]
            p.veloc[i] *= -0.5
        # 保险再 clip
        p.position[i] = np.clip(p.position[i], 0, 3.99)

def update_particle(p,gbest,c1,c2,w):
    gbest_position = gbest.position
    cur_len = len(p.position)
    r1 = np.random.random(cur_len)
    r2 = np.random.random(cur_len)
    p.veloc = (w * p.veloc
               + r1 * c1 * (p.pbest - p.position)
               + r2 * c2 * (gbest_position - p.position))
    p.position = p.position+p.veloc
    #保留两位小数
    p.position = [round(i,2) for i in p.position]
    p.position = np.array(p.position)
    #print("检查前",p.position)
    boundary_check(p)
    repair_position(p)
    p.position = check_position(p.position)
    #print("检查后", p.position)
    position = p.position
    return position