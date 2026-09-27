import torch
import torch.nn as nn
import torch.nn.functional as F
import random




class DensityAwareStructuralGenerator(nn.Module):

    def __init__(self, n_h, global_sample_rate=0.1):
        super(DensityAwareStructuralGenerator, self).__init__()
        self.n_h = n_h
        self.hop = 2
        self.global_sample_rate = global_sample_rate
        self.density_mode = 'auto'
        self.disable_global_sampling = False
        
        # 结构注意力网络
        self.struct_att = nn.Sequential(
            nn.Linear(n_h * 3, n_h),
            nn.ReLU(),
            nn.Linear(n_h, 1),
            nn.Sigmoid()
        )
        
        # 属性生成网络
        self.attr_gen = nn.Sequential(
            nn.Linear(n_h * 3, n_h),
            nn.ReLU(),
            nn.Linear(n_h, n_h),
            nn.Tanh()
        )
        
        # 🎯 速度优化核心：缓存静态图结构数据
        self._adj_list = None
        self._neighbor_cache = {}
        self._density_cache = {}
        self._total_edges = None

    def _build_adj_list(self, adj):
        """一次性构建邻接表，彻底干掉 O(N) 的张量查找"""
        if self._adj_list is not None:
            return
            
        num_nodes = adj.shape[0]
        self._adj_list = [[] for _ in range(num_nodes)]
        
        if isinstance(adj, torch.Tensor):
            if adj.is_sparse:
                indices = adj._indices()
                rows = indices[0].tolist()
                cols = indices[1].tolist()
            else:
                rows, cols = torch.nonzero(adj, as_tuple=True)
                rows = rows.tolist()
                cols = cols.tolist()
        else:
            # 处理scipy稀疏矩阵
            if hasattr(adj, 'tocoo'):
                coo = adj.tocoo()
                rows = coo.row.tolist()
                cols = coo.col.tolist()
            else:
                rows, cols = adj.nonzero()
                rows = rows.tolist()
                cols = cols.tolist()
            
        for r, c in zip(rows, cols):
            self._adj_list[r].append(c)
            
        self._total_edges = len(rows)

    def get_multi_hop_neighbors(self, node_idx, adj, hop=2):
        """获取多跳邻居（带缓存）"""
        cache_key = (node_idx, hop)
        if cache_key in self._neighbor_cache:
            return self._neighbor_cache[cache_key]

        self._build_adj_list(adj)
        neighbors = set()
        current_hop_nodes = {node_idx}
        
        for h in range(hop):
            next_hop_nodes = set()
            for node in current_hop_nodes:
                node_neighbors = self._adj_list[node]
                for neighbor in node_neighbors:
                    if neighbor not in neighbors and neighbor != node_idx:
                        neighbors.add(neighbor)
                        next_hop_nodes.add(neighbor)
            
            current_hop_nodes = next_hop_nodes
            if not current_hop_nodes:
                break
        
        res = list(neighbors)
        self._neighbor_cache[cache_key] = res
        return res
    
    def calculate_neighbor_density(self, node_idx, adj):
        """计算节点的邻居密度（带缓存）"""
        if node_idx in self._density_cache:
            return self._density_cache[node_idx]

        self._build_adj_list(adj)
        num_neighbors = len(self._adj_list[node_idx])
        num_nodes = len(self._adj_list)
        
        average_degree = self._total_edges / num_nodes
        density = num_neighbors / (average_degree + 1e-6)
        
        self._density_cache[node_idx] = density
        return density

    def forward(self, all_emb, target_idx, adj, sample_k=10, epoch=0):
        """前向传播"""
        device = all_emb.device
        generated_embs = []
        
        num_nodes = all_emb.shape[0]
        global_sample_size = max(10, int(num_nodes * self.global_sample_rate))
        
        attention_count = 0
        random_count = 0
        
        for idx in target_idx:
            # 判断当前节点是高密度还是低密度邻居节点
            if self.density_mode == 'auto':
                neighbor_density = self.calculate_neighbor_density(idx, adj)
                is_high_density = neighbor_density > 1.0
            elif self.density_mode in ['high', 'all_high']:
                is_high_density = True
            elif self.density_mode in ['low', 'all_low']:
                is_high_density = False
            else:
                neighbor_density = self.calculate_neighbor_density(idx, adj)
                is_high_density = neighbor_density > 1.0
            
            if is_high_density:
                attention_count += 1
                
                # A 分支：高密度节点 → 学习型生成
                multi_hop_neighbors = self.get_multi_hop_neighbors(idx, adj, hop=self.hop)
                all_candidates = multi_hop_neighbors.copy()
                
                if not self.disable_global_sampling:
                    global_sample = torch.randperm(num_nodes)[:global_sample_size].tolist()
                    all_candidates = list(set(all_candidates + global_sample))
                
                if len(all_candidates) > sample_k * 3:
                    all_candidates = random.sample(all_candidates, sample_k * 3)
                
                if len(all_candidates) == 0:
                    candidates = torch.randint(0, num_nodes, (sample_k,), device=device)
                else:
                    candidates = torch.tensor(all_candidates, device=device)
                
                curr_emb = all_emb[idx].unsqueeze(0).repeat(len(candidates), 1)
                cand_embs = all_emb[candidates]
                noise = torch.randn_like(curr_emb)
                
                struct_input = torch.cat([curr_emb, cand_embs, noise], dim=1)
                att_weights = self.struct_att(struct_input)
                
                struct_context = torch.sum(att_weights * cand_embs, dim=0)
                
              
                
                new_emb = struct_context.unsqueeze(0) 

            else:
                random_count += 1
                
                # B 分支：低密度节点 → 随机潜特征混合生成
                multi_hop_neighbors = self.get_multi_hop_neighbors(idx, adj, hop=self.hop)
                random_nodes = torch.randint(0, num_nodes, (sample_k,), device=device).tolist()
                
                if len(multi_hop_neighbors) > 0:
                    all_candidates = list(set(multi_hop_neighbors + random_nodes))
                else:
                    all_candidates = random_nodes
                
                if len(all_candidates) > sample_k * 3:
                    all_candidates = random.sample(all_candidates, sample_k * 3)
                
                all_candidates = torch.tensor(all_candidates, device=device)
                random_weights = torch.rand(len(all_candidates), 1, device=device)
                random_weights = F.softmax(random_weights, dim=0)
                
                struct_context = torch.sum(random_weights * all_emb[all_candidates], dim=0)
                
              
                
                new_emb = struct_context.unsqueeze(0)
                
            generated_embs.append(new_emb)
            
        if epoch == 0:
            total = attention_count + random_count
            print(f"[生成策略统计] 注意力网络: {attention_count} ({attention_count/total*100:.1f}%) | "
                  f"随机潜特征混合: {random_count} ({random_count/total*100:.1f}%)")
        
        return torch.cat(generated_embs, dim=0)

class GCN(nn.Module):
    """图卷积网络层 - 让节点通过邻居关系更新自己的特征"""

    def __init__(self, in_ft, out_ft, act, bias=True):
        """
        初始化GCN层
        Args:
            in_ft: 输入特征维度 - 比如每个节点有100个特征
            out_ft: 输出特征维度 - 经过这层后变成50维特征  
            act: 激活函数 - 给网络添加非线性能力
            bias: 是否使用偏置项 - 相当于y=wx+b中的b
        """
        super(GCN, self).__init__()  # 必须调用父类初始化

        # 🎯 线性变换层：把特征从in_ft维映射到out_ft维
        # 公式：output = input × weight^T
        # 例子：100维输入 → 50维输出
        self.fc = nn.Linear(in_ft, out_ft, bias=False)

        # 🎯 激活函数：让网络能够学习复杂模式
        # PReLU是改进的ReLU，有可学习的参数
        # 激活函数的作用：引入非线性，让网络可以拟合曲线而不是直线
        self.act = nn.PReLU() if act == 'prelu' else act

        # 🎯 偏置项：给每个输出维度加一个可调节的常数
        # 就像线性方程 y = wx + b 中的 b
        if bias:
            # nn.Parameter表示这是可学习的参数，训练过程中会自动更新
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)  # 初始化为0
        else:
            self.register_parameter('bias', None)

        # 🎯 权重初始化：让网络训练更稳定
        # 遍历所有子模块（比如fc层）进行初始化
        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        """权重初始化 - 用Xavier方法让梯度传播更稳定"""
        if isinstance(m, nn.Linear):  # 如果是线性层
            # Xavier初始化：根据输入输出维度自动调整初始化范围
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)  # 偏置初始化为0

    def forward(self, seq, adj, sparse=True):
        """
        前向传播 - 核心的图卷积操作
        Args:
            seq: 节点特征 [batch_size, num_nodes, in_features]
                 比如：[1, 1000个节点, 100维特征]
            adj: 邻接矩阵 [batch_size, num_nodes, num_nodes] 
                 表示节点间的连接关系，1表示连接，0表示不连接
            sparse: 是否为稀疏矩阵

        Returns:
            更新后的节点特征 [batch_size, num_nodes, out_features]
        """
        # 🎯 步骤1：线性变换 - 改变特征维度
        # 比如从100维特征变换到50维特征
        seq_fts = self.fc(seq)

        # 🎯 步骤2：图卷积 - 用邻居信息更新节点特征
        # 物理意义：每个节点的新特征 = 所有邻居节点特征的加权平均
        if sparse:
            # 稀疏矩阵版本
            seq_fts = torch.squeeze(seq_fts, 0)  # 移除batch维度
            adj = torch.squeeze(adj, 0)  # 移除batch维度
            out = torch.spmm(adj, seq_fts)  # 稀疏矩阵乘法
            out = out.unsqueeze(0)  # 添加回batch维度
        else:
            out = torch.bmm(adj, seq_fts)  # 核心的图卷积操作

        # 🎯 步骤3：添加偏置项
        # 给每个输出特征加一个可学习的常数
        if self.bias is not None:
            out += self.bias

        # 🎯 步骤4：应用激活函数 - 引入非线性
        # 让网络能够学习复杂的模式，而不是简单的线性关系
        return self.act(out)


class AvgReadout(nn.Module):
    """平均读出机制 - 把所有节点特征求平均得到图级别表示"""

    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq):
        """
        计算节点特征的平均值
        Args:
            seq: [batch_size, num_nodes, feature_dim]
                 比如：[1, 1000个节点, 64维特征]

        Returns:
            [batch_size, feature_dim] - 图的整体表示
        """
        # 🎯 在节点维度求平均：从1000个节点的特征 → 1个图的特征
        # 物理意义：比如从1000个用户的特征求平均得到整个社区的特征
        return torch.mean(seq, 1)


class MaxReadout(nn.Module):
    """最大读出机制 - 取每个特征维度上的最大值"""

    def __init__(self):
        super(MaxReadout, self).__init__()

    def forward(self, seq):
        """
        取每个特征维度上的最大值
        物理意义：关注最突出的特征，比如社区中最活跃用户的特征
        """
        return torch.max(seq, 1).values  # .values只取最大值，不要索引


class MinReadout(nn.Module):
    """最小读出机制 - 取每个特征维度上的最小值"""

    def __init__(self):
        super(MinReadout, self).__init__()

    def forward(self, seq):
        """
        取每个特征维度上的最小值  
        物理意义：关注最不活跃的特征
        """
        return torch.min(seq, 1).values


class WSReadout(nn.Module):
    """加权求和读出机制 - 根据重要性给不同节点分配不同权重"""

    def __init__(self):
        super(WSReadout, self).__init__()

    def forward(self, seq, query):
        """
        加权求和：重要的节点权重更大
        Args:
            seq: 节点特征 [batch_size, num_nodes, feature_dim]
            query: 查询向量，用于计算注意力权重
        """
        # 🎯 步骤1：调整查询向量维度以便矩阵乘法
        query = query.permute(0, 2, 1)

        # 🎯 步骤2：计算每个节点与查询向量的相似度
        # 相似度越高，说明该节点越重要
        sim = torch.matmul(seq, query)

        # 🎯 步骤3：用softmax把相似度转换成权重（和为1）
        sim = F.softmax(sim, dim=1)

        # 🎯 步骤4：扩展权重维度以匹配特征维度
        sim = sim.repeat(1, 1, 64)

        # 🎯 步骤5：用权重对节点特征进行加权
        out = torch.mul(seq, sim)

        # 🎯 步骤6：求和得到加权的图表示
        out = torch.sum(out, 1)
        return out


class Discriminator(nn.Module):
    """判别器 - 用于对比学习，区分正样本和负样本"""

    def __init__(self, n_h, negsamp_round):
        """
        Args:
            n_h: 隐藏层维度
            negsamp_round: 负采样轮数 - 生成多少个负样本
        """
        super(Discriminator, self).__init__()

        # 🎯 双线性变换：计算两个向量的相似度得分
        # 公式：score = x1^T × weight × x2 + bias
        # 用于判断两个向量是否应该配对
        self.f_k = nn.Bilinear(n_h, n_h, 1)

        # 权重初始化
        for m in self.modules():
            self.weights_init(m)

        self.negsamp_round = negsamp_round

    def weights_init(self, m):
        """权重初始化"""
        if isinstance(m, nn.Bilinear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, c, h_pl):
        """
        计算正样本和负样本的得分
        Args:
            c: 上下文向量 - 正确的上下文
            h_pl: 正样本嵌入 - 需要判断的样本

        Returns:
            所有样本的得分，第一个是正样本，后面都是负样本
        """
        scs = []  # 存储所有得分

        # 🎯 正样本得分：用正确的上下文计算
        # 这应该得到高分，因为配对是正确的
        scs.append(self.f_k(h_pl, c))

        # 🎯 负样本得分：用错误的上下文计算
        # 通过"旋转"上下文向量来制造错误的配对
        c_mi = c
        for _ in range(self.negsamp_round):
            # 🎯 关键技巧：循环移位创建负样本
            # 把最后一个向量移到第一个位置，其他向量后移
            # 这样创建的上下文与样本不匹配，应该得低分
            c_mi = torch.cat((c_mi[-2:-1, :], c_mi[:-1, :]), 0)

            # 计算负样本得分
            scs.append(self.f_k(h_pl, c_mi))

        # 🎯 合并所有得分：第一个是正样本，后面都是负样本
        # 模型的目标是让正样本得分高，负样本得分低
        logits = torch.cat(tuple(scs))
        return logits


class Model(nn.Module):
    """GGAD主模型 - 生成式图异常检测的核心"""

    def __init__(self, n_in, n_h, activation, negsamp_round, readout, global_sample_rate=0.1, density_mode='auto', hop=2, disable_global_sampling=False, num_layers=3):
        """
        Args:
            n_in: 输入特征维度 - 原始节点特征的维度
            n_h: 隐藏层维度 - 编码后的特征维度
            activation: 激活函数类型
            negsamp_round: 负采样轮数
            readout: 读出机制类型
            global_sample_rate: 全局采样率
            density_mode: 密度模式 - auto, all_high, all_low
            hop: 感受野跳数
            disable_global_sampling: 是否禁用全局采样
            num_layers: GCN层数
        """
        super(Model, self).__init__()
        self.read_mode = readout  # 保存读出类型
        self.num_layers = num_layers  # 保存GCN层数

        # 🎯 动态GCN编码器：根据层数创建相应数量的GCN层
        # 层数越多，看到的邻居范围越广（朋友的朋友的朋友...）
        self.gcn_layers = nn.ModuleList()
        # 第一层：原始特征 → 隐藏特征
        self.gcn_layers.append(GCN(n_in, n_h, activation))
        # 中间层：进一步提炼特征
        for _ in range(num_layers - 1):
            self.gcn_layers.append(GCN(n_h, n_h, activation))

        # 🎯 异常分类器：多层感知机，判断节点是否异常
        # 结构：n_h → n_h/2 → n_h/4 → 1
        # 最后一层输出1维，表示异常分数（越大越异常）
        self.fc1 = nn.Linear(n_h, int(n_h / 2), bias=False)    # 降维到一半
        self.fc2 = nn.Linear(int(n_h / 2), int(n_h / 4),
                             bias=False)  # 再降维到四分之一
        self.fc3 = nn.Linear(int(n_h / 4), 1, bias=False)      # 输出异常分数

        # 🎯 使用独立的生成器类（解耦设计）
        self.generator = DensityAwareStructuralGenerator(n_h, global_sample_rate=global_sample_rate)
        self.generator.density_mode = density_mode
        self.generator.hop = hop
        self.generator.disable_global_sampling = disable_global_sampling

        # 🎯 特征重构层（保留用于其他任务）
        self.fc5 = nn.Linear(n_h, n_in, bias=False)  # 特征重构：隐藏特征 → 原始特征维度

        self.act = nn.ReLU()  # ReLU激活函数：让负值变0，正值不变

        # 🎯 选择读出机制：如何从节点特征得到图特征
        if readout == 'max':
            self.read = MaxReadout()      # 取最大值：关注最突出的特征
        elif readout == 'min':
            self.read = MinReadout()      # 取最小值：关注最不活跃的特征
        elif readout == 'avg':
            self.read = AvgReadout()      # 取平均值：整体情况
        elif readout == 'weighted_sum':
            self.read = WSReadout()       # 加权求和：重要节点权重更大

        # 🎯 判别器：用于对比学习
        self.disc = Discriminator(n_h, negsamp_round)

    def forward(self, seq1, adj, sample_abnormal_idx, normal_idx, train_flag, args, sparse=False):
        """
        GGAD核心前向传播
        Args:
            seq1: 节点特征 [1, num_nodes, n_in]
            adj: 邻接矩阵 [1, num_nodes, num_nodes]
            sample_abnormal_idx: 采样的异常节点索引 - 用于生成伪异常
            normal_idx: 正常节点索引 - 已知的正常节点
            train_flag: 训练模式标志 - True为训练，False为推理
            args: 其他参数（如噪声参数）
            sparse: 是否为稀疏矩阵

        Returns:
            emb: 最终节点嵌入
            emb_combine: 合并的正常+异常节点嵌入（仅训练时）
            f_3: 异常分数
            emb_con: 生成的异常节点嵌入
            emb_abnormal: 加噪后的异常节点嵌入
        """

        # ==================== 步骤1：特征编码 ====================
        # 🎯 用GCN提取节点特征，同时考虑节点属性和图结构
        x = seq1
        for i, gcn in enumerate(self.gcn_layers):
            x = gcn(x, adj, sparse)
            if i == self.num_layers - 1:  # 最后一层输出作为最终嵌入
                emb = x

        # 初始化返回变量
        emb_con = None          # 生成的异常节点嵌入
        emb_combine = None      # 合并的正常+异常节点嵌入
        emb_abnormal = emb[:, sample_abnormal_idx, :]  # 原始异常节点嵌入

        # ==================== 步骤2：添加噪声 ====================
        # 🎯 数据增强：给异常节点添加随机噪声，让生成的异常更多样化
        # 没有噪声：生成的异常太"完美"，容易被识别
        # 有噪声：生成的异常更接近真实世界的复杂性
        noise = torch.randn(emb_abnormal.size()).to(emb_abnormal.device) * args.var + args.mean
        # torch.randn: 生成标准正态分布随机数
        # args.var: 控制噪声强度，var越大噪声越大
        # args.mean: 噪声均值，通常设为0
        # to(emb_abnormal.device): 确保噪声在正确的设备上
        emb_abnormal = emb_abnormal + noise

        if train_flag:
            # ==================== 训练阶段：生成伪异常 ====================

            # 🎯 使用生成器类生成异常节点嵌入（解耦设计）
            # 输入：节点嵌入、目标节点索引、邻接矩阵
            # 输出：生成的异常节点嵌入
            if not hasattr(self, 'current_epoch'):
                self.current_epoch = 0
            emb_con = self.generator(emb[0], sample_abnormal_idx, adj[0], epoch=self.current_epoch)

            # 🎯 合并正常节点和生成的异常节点
            emb_combine = torch.cat(
                (emb[:, normal_idx, :], torch.unsqueeze(emb_con, 0)), 1)
            # emb[:, normal_idx, :]: 正常节点嵌入
            # torch.unsqueeze(emb_con, 0): 给生成的异常添加batch维度
            # torch.cat(..., 1): 在节点维度拼接
            # 结果形状: [1, (num_normal + num_abnormal), n_h]

            # 🎯 步骤7：通过分类器计算异常分数
            f_1 = self.fc1(emb_combine)  # 第一层全连接：降维
            f_1 = self.act(f_1)          # ReLU激活
            f_2 = self.fc2(f_1)          # 第二层全连接：进一步降维
            f_2 = self.act(f_2)          # ReLU激活
            f_3 = self.fc3(f_2)          # 输出层：得到异常分数

            # 🎯 步骤8：用生成的异常节点更新原始嵌入
            # 这样在后续计算中使用的就是更新后的"逼真"异常节点
            emb[:, sample_abnormal_idx, :] = emb_con

        else:
            # ==================== 推理阶段：直接检测 ====================
            # 🎯 推理时不需要生成异常节点，直接用训练好的分类器检测所有节点
            f_1 = self.fc1(emb)    # 对所有节点进行分类
            f_1 = self.act(f_1)
            f_2 = self.fc2(f_1)
            f_2 = self.act(f_2)
            f_3 = self.fc3(f_2)    # 输出每个节点的异常分数

        # ==================== 返回结果 ====================
        return emb, emb_combine, f_3, emb_con, emb_abnormal
        # emb: 最终节点嵌入 - 用于后续计算
        # emb_combine: 合并的节点嵌入 - 仅训练时使用
        # f_3: 异常分数 - 主要输出，值越大表示越异常
        # emb_con: 生成的异常节点嵌入 - 用于分析生成质量
        # emb_abnormal: 加噪后的异常节点嵌入 - 用于分析噪声影响