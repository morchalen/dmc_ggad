# DMC-GGAD: 密度感知与拓扑自适应的图异常检测

本目录为论文《DMC-GGAD: 密度感知与拓扑自适应的图异常检测》的官方实现，包含完整训练、评估与结果落盘流程，可复现论文主表、AP 表、消融表与稀疏性分析表的全部数值。

## 目录结构

```
代码/
├── run.py              # 主程序：数据加载、训练、评估、结果落盘、消融调度
├── model.py            # 网络结构与损失（密度感知生成、REC 推拉正则化、TAF-QA）
├── utils.py            # 数据加载与传导式半监督划分
├── requirements.txt    # 依赖清单
├── result_0912.csv     # 早期实验记录
├── result_0913.csv     # 先验融合消融记录
└── result_0914.csv     # 模块消融记录（与论文 tab:ablation 一一对应）
```

> `result_0912/0913/0914.csv` 是论文消融表的原始记录，可直接用于核对，无需重跑。

## 环境要求

- Python 3.8 及以上
- PyTorch（GPU 可选；无 GPU 时加 `--device cpu`，但速度会显著下降）
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 数据准备

实验使用 10 个公开图异常检测基准数据集：

| 文件名 | 类型 | 节点数 | 平均度 |
|---|---|---|---|
| acm.mat | Citation | 16,484 | 9.97 |
| citeseer.mat | Citation | 3,327 | 3.09 |
| cora.mat | Citation | 2,708 | 4.29 |
| dblp.mat | Citation | 5,484 | 6.61 |
| facebook.mat | Social | 1,081 | 50.98 |
| flickr.mat | Social | 7,575 | 63.71 |
| photo.mat | Co-purchase | 7,535 | 31.61 |
| pubmed.mat | Citation | 19,717 | 4.71 |
| weibo.mat | Social | 8,405 | 89.77 |
| tolokers.npz | Social | 11,758 | 88.28 |

数据集按以下三种方式之一提供，`utils.py` 会依次探测：

1. **推荐**：把 `datasets/` 放在本代码目录的父目录下，即 `<项目根>/datasets/{dataset}.mat`；
2. 修改 `utils.py` 第 83 行 `possible_paths[0]` 的绝对路径，指向实际的 `datasets` 目录；
3. 运行时用 `--file_path` 显式指定目录或文件：

```bash
python run.py --dataset cora --file_path /your/path/to/datasets --seed 0 --lr 0.001
```

> `utils.py` 会打印一行 `数据集路径: ...`，那是它按脚本位置推导的候选目录；若该目录不存在，程序会自动回退到 `possible_paths` 中的可用路径。**以实际能否加载成功为准，不必被这行日志误导。**

## 快速开始

单数据集、单随机种子（论文协议：`--seed` 取 0~5）：

```bash
python run.py --dataset cora --seed 0 --num_epoch 200 --lr 0.001 --device cuda
```

六个随机种子（复现论文主表按 6 种子取均值与标准差）：

```bash
for s in 0 1 2 3 4 5; do
  python run.py --dataset cora --seed $s --num_epoch 200 --lr 0.001
done
```

## 消融实验

对应论文 `tab:ablation` 的 7 个变体：

```bash
python run.py --dataset cora --seed 0 --disable_density        # w/o Density
python run.py --dataset cora --seed 0 --disable_rec            # w/o REC
python run.py --dataset cora --seed 0 --disable_taf_qa         # w/o TAF-QA
python run.py --dataset cora --seed 0 --disable_graph_prior    # Model-Only
python run.py --dataset cora --seed 0 --prior_only             # Prior-Only
```

其中 `Model-Only`（仅神经网络通道）与完整模型之差即论文 `tab:sparsity` 定义的**先验增益** $\Delta$。

内置消融组可一次性跑完若干变体：

```bash
python run.py --dataset cora --seed 0 --three_ablation
```

## 主要参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--dataset` | 必填 | 数据集名（不含扩展名） |
| `--seed` | 必填 | 随机种子；论文协议为 0~5 |
| `--lr` | 必填 | 学习率 |
| `--num_epoch` | 200 | 训练轮次 |
| `--train_rate` | 0.25 | 训练集比例（传导式半监督） |
| `--embedding_dim` | 300 | 嵌入维度 |
| `--num_layers` | 3 | GCN 层数 |
| `--k_hops` | 2 | 局部邻域跳数 |
| `--readout` | avg | 读出方式 |
| `--negsamp_ratio` | 1 | 负采样比例 |
| `--device` | cuda | 运行设备（cpu / cuda） |
| `--disable_density` | - | 关闭密度感知伪异常合成 |
| `--disable_rec` | - | 关闭 REC 推拉重构损失 |
| `--disable_taf_qa` | - | 关闭 TAF-QA 自适应融合，改用固定权重 |
| `--disable_graph_prior` | - | 关闭训练集图/属性先验（仅模型通道） |
| `--prior_only` | - | 仅使用先验统计分数，移除神经网络 |
| `--score_fusion_weight` | 0.5 | 固定融合权重（`--disable_taf_qa` 时生效） |
| `--three_ablation` | - | 启用内置消融变体组 |

## 结果输出

每次运行结束后，结果会**即时追加**到脚本同目录下的 `result_MMDD.csv`（按运行日期命名），字段包括：`dataset`、`ablation`、`seed`、`test_auc`、`test_ap` 等。该文件采用追加写入并强制落盘，训练中断也不会丢失已完成的结果。

## 复现说明

- **协议**：传导式半监督，训练/验证/测试按 `train_rate=0.25`、`val_rate=0.1` 划分，验证标签与测试标签不参与训练、调参或分数融合。
- **种子**：论文所有方法统一使用 `{0,1,2,3,4,5}` 六个随机种子，报告均值与标准差。
- **可复现性**：论文 `tab:ablation` 的 50 个数值均可由 `result_0913.csv` 与 `result_0914.csv` 按 6 种子聚合得到；`tab:main_results` 中 DMC-GGAD 在 Citeseer / Cora / DBLP 上的最优值（0.94414 / 0.92374 / 0.91963）已独立复现。
