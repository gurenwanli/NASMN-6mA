#传入 model particle 以及 存放每个阶段20个block的变量
import re
import torch
def split_weights(root,model,particle,block_fitness,model_fitness,gbest_fitness):
    #得到粒子的网络架构和各层的深度
    p = particle
    depth = p.depth
    stages_dict = p.p_dict
    #print(f"stages_dict: {stages_dict}")
    stages_state = {}
    flag = False
    for k, v in stages_dict.items():
        state =  []
        if k==0: continue
        for i in v:
            if model_fitness > block_fitness[k-1][i]:
                flag = True
                state.append(1)
            else:
                state.append(0)
        stages_state[k] = state

    if flag == False and model_fitness < gbest_fitness:
        return

    #开始遍历model存储
    block_sds = {}  # (s_idx, b_idx) -> dict
    common_sd = {}
    if flag:
        #遍历model
        for k, v in model.state_dict().items():
            #print(k)
            m = re.match(r'^stages\.(\d+)\.(\d+)\.(.*)$', k)

            is_block_param = False

            if m:
                s_idx, layer_idx = int(m.group(1)), int(m.group(2))
                sub_key = m.group(3)

                if layer_idx > 0:
                    is_block_param = True
                    # 对应 p_dict 的索引要减 1
                    b_list_idx = layer_idx
                    # 放入暂存区
                    block_sds.setdefault((s_idx, b_list_idx), {})[sub_key] = v

            if not is_block_param:
                #print(f"待定保存{k}")
                common_sd[k] = v


        if(gbest_fitness<=model_fitness):
            #print("更换common权重")
            #print("update common.pth")
            torch.save(common_sd, f'{root}/common.pth')
        for (s_idx, b_idx), sd in block_sds.items():
            stage = s_idx
            if stages_state[stage+1][b_idx-1]==1:
                block = stages_dict[stage + 1][b_idx - 1]
                block_fitness[stage][block] = model_fitness
                print(f"update stage{stage}-block{block}")
                file_name = f'{root}/stage{stage}/block{block}.pth'
                torch.save(sd, file_name)

def  load_weights(root,model,particle,block_fitness):
    net = model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.load_state_dict(torch.load(f'{root}/common.pth', map_location=device), strict=False)
    p = particle
    depth = p.depth
    stages_dict = p.p_dict
    flag = False
    for i in range(1):
            stage_len = depth[i]
            for j in range(stage_len+1):
                if j==0:
                    continue
                b_idx = j+1
                block_index = stages_dict[i+1][j-1]
                if block_fitness[i][block_index]>0:
                    file_path =f'{root}/stage{i}/block{block_index}.pth'
                    blk_sd = torch.load(file_path, map_location=device)
                    #print(f"stages.{i}.{j} => {file_path}")
                    mapped = {f'stages.{i}.{j}.{k}': v for k, v in blk_sd.items()}
                    net.load_state_dict(mapped, strict=False)
                    print(f"load stage{i} -  block{block_index}")
                else:
                    #表示有一个block是没有取到的
                    flag = True
    return flag

