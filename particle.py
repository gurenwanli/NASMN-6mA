import itertools
import random
import numpy as np
from collections import defaultdict
#k e SE


#解码成整数部份和小数部份
def decode(num,ways_sum):
    plist = []
    qlist = []
    for x in num:
        #整数部份
        p = int(x)
        #小数部份
        q = x - float(p)
        # * 方案数
        q = q * ways_sum
        q = int(q)
        #映射到列表
        plist.append(p)
        qlist.append(q)
    d = defaultdict(list)  # 一键多值，顺序保留
    for k, v in zip(plist, qlist):
            d[k].append(v)
    d = dict(sorted(d.items()))
    return d

def getdepth(p_dict):
    depth = []
    for key, value in p_dict.items():
        if (key != 0):
            depth.append(len(value))
    return depth

def get_block(p_dict):
    block_type = []
    for key, value in p_dict.items():
        if (key != 0):
            block_type.append(value)
    return block_type

class Particle:
    def __init__(self,position,p_dict,depth,v_max,n_dim,fitness):
        self.position = position
        self.p_dict=p_dict
        self.veloc = np.array(np.random.uniform(-v_max, v_max, n_dim))
        self.depth =depth
        self.pbest = position
        self.pbest_fit = 0
        self.fitness = fitness


    def print_particle(self):
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print("现在的位置：",self.position)
        print("现在的结果：",self.fitness)
        print(self.depth)
        print("局部最优：",self.pbest)
        print("局部最优的结果：",self.pbest_fit)
        print("velocity",self.veloc)
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")



