import random
import math
import numpy as np
import copy


def spherical_pso_update(p, gbest, index, c1, c2, w, pop, fitnesses, ranks, dim_range=(0, 1.99)):
    """
    使用 SE04 (SE/rand/1) 策略更新粒子位置 (替换标准 PSO 速度更新)

    参数:
    p         : 当前粒子对象 (需包含 p.position 和 p.pbest 属性)
    gbest     : 全局最优 (保留参数以兼容你原有的PSO接口)
    index     : 当前粒子在 pop 中的索引
    c1,c2,w   : PSO参数 (保留参数，SE04内部由适应性SF替代)
    pop       : 种群列表 (包含所有粒子)
    fitnesses : 种群对应的适应度列表 (本函数内不直接使用，依赖ranks)
    ranks     : 种群的排名列表 (ranks[index] 越小代表越优秀)
    dim_range : 维度的取值范围，默认 (0, 1.99)
    """

    # 假设粒子的位置是以列表或 numpy 数组存储的
    dim = len(p.pbest)
    pop_size = len(pop)

    # ---------------------------------------------------------
    # 1. 动态计算缩放因子 SF (Scale Factor)
    # 优秀粒子（rank小）半径小，做局部微调；差粒子（rank大）半径大，做全局探索
    # ---------------------------------------------------------
    i_star = ranks[index]
    sf_mean = i_star / pop_size

    # 引入高斯随机扰动，增加多样性，并限制在[0.1, 1.0] 范围内
    sf = random.gauss(sf_mean, 0.1)
    sf = max(0.1, min(sf, 1.0))

    # ---------------------------------------------------------
    # 2. 维度选择因子 DSF (Dimension Selection Factor)
    # ---------------------------------------------------------
    if dim > 10:
        # 按照论文推荐：高维问题随机选择 6~10 维进行球面变异
        dsf = 5 + random.randint(1, 5)
    else:
        # 低维问题选择 3 维，或者总维度的一半
        dsf = max(1, min(3, dim // 2))
    dsf = min(dsf, dim)

    # 随机挑选出需要进行变异的维度索引
    selected_dims = random.sample(range(dim), dsf)

    # ---------------------------------------------------------
    # 3. 随机选择 3 个用于指引方向的“路人粒子” (r1, r2, r3)
    # ---------------------------------------------------------
    candidates = [i for i in range(pop_size) if i != index]
    r1, r2, r3 = random.sample(candidates, 3)

    pbest_r1 = pop[r1].pbest
    pbest_r2 = pop[r2].pbest
    pbest_r3 = pop[r3].pbest

    # ---------------------------------------------------------
    # 4. 计算球面半径 R
    # 在选中的维度上，计算 r2 和 r3 之间的欧几里得距离
    # ---------------------------------------------------------
    dist_sq = sum((pbest_r2[d] - pbest_r3[d]) ** 2 for d in selected_dims)
    distance = math.sqrt(dist_sq)
    R = sf * distance

    # ---------------------------------------------------------
    # 5. 生成高维球面随机角度，并计算偏移量
    # ---------------------------------------------------------
    m = dsf
    offsets = np.zeros(m)

    if m == 1:
        # 退化为 1 维 (线段上的偏移)
        theta = random.uniform(0, 2 * math.pi)
        offsets[0] = R * math.cos(theta)
    else:
        # 高维球面坐标转换
        angles = []
        for j in range(m - 1):
            if j < m - 2:
                angles.append(random.uniform(0, math.pi))  # [0, π]
            else:
                angles.append(random.uniform(0, 2 * math.pi))  # 最后一个角度[0, 2π]

        # 通过连续的 sin 和 cos 计算每个维度的具体坐标偏移
        for j in range(m):
            val = R
            if j < m - 1:
                val *= math.cos(angles[j])
            for k in range(j):
                val *= math.sin(angles[k])
            offsets[j] = val

    # ---------------------------------------------------------
    # 6. 组装新粒子的位置，并进行【边界检查】
    # 未被选中的维度：直接继承自己历史最好的 pbest
    # ---------------------------------------------------------
    # 必须用深拷贝，防止直接修改了原来的 pbest 列表
    new_position = copy.deepcopy(p.pbest)

    for idx, d in enumerate(selected_dims):
        # 以 r1 的 pbest 为球心，加上算出的球面偏移量
        new_val = pbest_r1[d] + offsets[idx]

        # --- 柔性边界检查 (Soft Boundary Check) ---
        # 你的范围是 (0, 1.99)。如果直接截断为 0 或 1.99，可能导致该网络层开关被“锁死”
        # 所以采用反射/反弹机制：越界后，向回弹一定的随机距离
        if new_val < dim_range[0]:
            # 反弹到 0.01 ~ 0.5 之间，倾向于重新赋予较小的值
            new_val = random.uniform(dim_range[0] + 0.01, dim_range[0] + 0.5)
            new_val = min(new_val, dim_range[1])  # 双保险

        elif new_val > dim_range[1]:
            # 反弹到 1.49 ~ 1.98 之间，倾向于重新赋予较大的值
            new_val = random.uniform(dim_range[1] - 0.5, dim_range[1] - 0.01)
            new_val = max(new_val, dim_range[0])  # 双保险

        new_position[d] = new_val

    # ---------------------------------------------------------
    # 7. 更新当前粒子的试探位置 (Trial Vector)
    # ---------------------------------------------------------
    # 注意：千万不要在这里更新 p.pbest！pbest 交给外面的评估主循环去更新
    p.position = new_position

    return p.position