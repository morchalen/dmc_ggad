import os
import numpy as np
import networkx as nx
import scipy.sparse as sp
import torch
import scipy.io as sio
import random
from collections import Counter
import time
from sklearn.metrics import roc_auc_score, average_precision_score


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """将scipy稀疏矩阵转换为torch稀疏张量"""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


def sparse_to_tuple(sparse_mx, insert_batch=False):
    """把稀疏矩阵转成 tuple 格式（坐标+值+形状）"""
    def to_tuple(mx):
        if not sp.isspmatrix_coo(mx):
            mx = mx.tocoo()
        if insert_batch:
            coords = np.vstack(
                (np.zeros(mx.row.shape[0]), mx.row, mx.col)).transpose()
            values = mx.data
            shape = (1,) + mx.shape
        else:
            coords = np.vstack((mx.row, mx.col)).transpose()
            values = mx.data
            shape = mx.shape
        return coords, values, shape

    if isinstance(sparse_mx, list):
        for i in range(len(sparse_mx)):
            sparse_mx[i] = to_tuple(sparse_mx[i])
    else:
        sparse_mx = to_tuple(sparse_mx)
    return sparse_mx


def preprocess_features(features):
    """把特征矩阵做行归一化，再转成 tuple 格式"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features.todense(), sparse_to_tuple(features)


def normalize_adj(adj):
    """对称归一化邻接矩阵"""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def load_mat(dataset, train_rate=0.25, val_rate=0.1, file_path=None):
    """加载 .mat / .pkl / .npz 数据集并完成训练/验证/测试划分"""
    import pickle

    # 确定文件路径
    if file_path is None:
        if dataset.endswith(('.pkl', '.mat', '.npz')):
            actual_path = dataset
        else:
            utils_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(utils_dir)
            parent_project_root = os.path.dirname(project_root)
            datasets_dir = os.path.join(parent_project_root, 'datasets')
            print(f"数据集路径: {datasets_dir}")

            possible_paths = [
                os.path.normpath(r"D:\Sync_Island\datasets") + os.sep + f"{dataset}.mat",
                os.path.normpath(r"D:\Sync_Island\datasets") + os.sep + f"{dataset}.npz",
                os.path.join(datasets_dir, f"{dataset}.mat"),
                os.path.join(datasets_dir, f"{dataset}.pkl"),
                os.path.join(datasets_dir, f"{dataset}.npz"),
                f"../datasets/{dataset}.mat",
                f"../datasets/{dataset}.pkl",
                f"../datasets/{dataset}.npz",
                f"../../datasets/{dataset}.mat",
                f"../../datasets/{dataset}.pkl",
                f"../../datasets/{dataset}.npz",
                f"../../../datasets/{dataset}.mat",
                f"../../../datasets/{dataset}.pkl",
                f"../../../datasets/{dataset}.npz",
                f"/root/datasets/{dataset}.mat",
                f"/root/datasets/{dataset}.pkl",
                f"/root/datasets/{dataset}.npz",
                f"/root/dmc_-island/datasets/{dataset}.mat",
                f"/root/dmc_-island/datasets/{dataset}.pkl",
                f"/root/dmc_-island/datasets/{dataset}.npz",
                f"/root/dataset/{dataset}.mat",
                f"/root/dataset/{dataset}.pkl",
                f"/root/dataset/{dataset}.npz",
            ]
            actual_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    actual_path = path
                    break
            if actual_path is None:
                actual_path = possible_paths[0]
    else:
        if os.path.isdir(file_path):
            actual_path = os.path.join(file_path, f"{dataset}.mat")
            if not os.path.exists(actual_path):
                actual_path = os.path.join(file_path, f"{dataset}.npz")
        else:
            actual_path = file_path

    # 按扩展名加载
    if actual_path.endswith('.pkl'):
        try:
            import joblib
            with open(actual_path, 'rb') as f:
                data = joblib.load(f)
        except (ImportError, Exception):
            with open(actual_path, 'rb') as f:
                data = pickle.load(f)

        if isinstance(data, tuple) and len(data) >= 3:
            adj_data, attr, label = data
            network = adj_data
        elif isinstance(data, dict):
            label = data.get('Label') or data.get('gnd') or data.get('label')
            attr = data.get('Attributes') or data.get('X') or data.get('feat') or data.get('features') or data.get('feature')
            network = data.get('Network') or data.get('A') or data.get('adj') or data.get('homo')
        else:
            raise ValueError(f"不支持的 pkl 数据格式: {type(data)}")
    elif actual_path.endswith('.mat'):
        data = sio.loadmat(actual_path)

        if 'PAP' in data and 'PLP' in data and 'PTP' in data:
            network = data['PAP']
        elif 'homo' in data:
            network = data['homo']
        elif 'adj_matrix' in data:
            network = data['adj_matrix']
        elif 'net_APTPA' in data or 'net_APCPA' in data or 'net_APA' in data:
            network = data['net_APA']
        elif 'MAM' in data or 'MDM' in data or 'MYM' in data:
            network = data['MAM']
        elif 'Network' in data:
            network = data['Network']
        elif 'A' in data:
            network = data['A']
        elif 'adj' in data:
            network = data['adj']
        else:
            print("警告: 未找到邻接矩阵，生成单位矩阵")
            for key in ['Attributes', 'X', 'features', 'feature', 'node_features']:
                if key in data:
                    network = np.eye(data[key].shape[0])
                    break
            else:
                network = np.eye(100)

        for key in ['Attributes', 'X', 'features', 'feature', 'node_features', 'feat']:
            if key in data:
                attr = data[key]
                break
        else:
            print("警告: 未找到特征数据，生成单位矩阵")
            attr = np.eye(network.shape[0])

        for key in ['Label', 'gnd', 'label', 'labels']:
            if key in data:
                label = data[key]
                break
        else:
            print("警告: 未找到标签数据，生成全0标签")
            label = np.zeros((network.shape[0], 1))

        train_idx = data.get('train_idx', None)
        val_idx = data.get('val_idx', None)
        test_idx = data.get('test_idx', None)
    elif actual_path.endswith('.npz'):
        npz_data = np.load(actual_path)
        data = {key: npz_data[key] for key in npz_data.keys()}

        network = None
        for key in ['edges', 'edge_index', 'adj', 'adjacency', 'A', 'network']:
            if key in data:
                if key in ('edges', 'edge_index'):
                    edge_index = data[key]
                    if isinstance(edge_index, np.ndarray):
                        n = int(np.max(edge_index)) + 1
                        network = np.zeros((n, n))
                        if edge_index.shape[0] == 2:
                            for i in range(edge_index.shape[1]):
                                src, dst = edge_index[0, i], edge_index[1, i]
                                network[src, dst] = 1
                                network[dst, src] = 1
                        else:
                            for i in range(edge_index.shape[0]):
                                src, dst = edge_index[i, 0], edge_index[i, 1]
                                network[src, dst] = 1
                                network[dst, src] = 1
                else:
                    network = data[key]
                break
        if network is None:
            for key in ['node_features', 'features', 'X', 'attr', 'feature']:
                if key in data:
                    network = np.eye(data[key].shape[0])
                    break

        for key in ['node_features', 'features', 'X', 'attr', 'attribute']:
            if key in data:
                attr = data[key]
                break

        for key in ['node_labels', 'label', 'labels', 'Label', 'gnd', 'y']:
            if key in data:
                label = data[key]
                break

        train_idx = data.get('train_idx', None)
        val_idx = data.get('val_idx', None)
        test_idx = data.get('test_idx', None)
    else:
        raise ValueError(f"不支持的文件格式: {actual_path}")

    if network is None or attr is None or label is None:
        raise ValueError("数据加载失败：缺少邻接矩阵、特征或标签")

    adj = sp.csr_matrix(network)
    feat = sp.lil_matrix(attr)
    ano_labels = np.squeeze(np.array(label))
    if len(ano_labels.shape) > 1:
        if ano_labels.shape[0] == 1:
            ano_labels = ano_labels[0]
        else:
            ano_labels = ano_labels[:, 0]

    if isinstance(data, dict):
        str_ano_labels = data.get('str_anomaly_label')
        if str_ano_labels is not None:
            str_ano_labels = np.squeeze(np.array(str_ano_labels))
            if len(str_ano_labels.shape) > 1:
                if str_ano_labels.shape[0] == 1:
                    str_ano_labels = str_ano_labels[0]
                else:
                    str_ano_labels = str_ano_labels[:, 0]
        attr_ano_labels = data.get('attr_anomaly_label')
        if attr_ano_labels is not None:
            attr_ano_labels = np.squeeze(np.array(attr_ano_labels))
            if len(attr_ano_labels.shape) > 1:
                if attr_ano_labels.shape[0] == 1:
                    attr_ano_labels = attr_ano_labels[0]
                else:
                    attr_ano_labels = attr_ano_labels[:, 0]
    else:
        str_ano_labels = None
        attr_ano_labels = None

    num_node = adj.shape[0]
    all_idx = list(range(num_node))

    normal_idx = [i for i in all_idx if ano_labels[i] == 0]
    abnormal_idx = [i for i in all_idx if ano_labels[i] == 1]
    random.shuffle(normal_idx)
    random.shuffle(abnormal_idx)

    num_train_normal = int(len(normal_idx) * train_rate)
    num_train_normal = min(num_train_normal, len(normal_idx))
    if train_rate > 0 and num_train_normal < 1 and len(normal_idx) > 0:
        num_train_normal = 1

    idx_train = normal_idx[:num_train_normal]
    remaining_normal = normal_idx[num_train_normal:]

    num_val_normal = int(len(normal_idx) * val_rate) if val_rate > 0 else 0
    num_val_normal = min(num_val_normal, len(remaining_normal))
    num_val_abnormal = int(len(abnormal_idx) * val_rate) if val_rate > 0 else 0
    num_val_abnormal = min(num_val_abnormal, len(abnormal_idx))
    if val_rate > 0 and num_val_abnormal < 1 and len(abnormal_idx) > 0:
        num_val_abnormal = 1

    idx_val = remaining_normal[:num_val_normal] + abnormal_idx[:num_val_abnormal]
    idx_test = remaining_normal[num_val_normal:] + abnormal_idx[num_val_abnormal:]

    random.shuffle(idx_train)
    if len(idx_val) > 0:
        random.shuffle(idx_val)
    random.shuffle(idx_test)

    print(f"[划分] train_rate={train_rate:.2f} val_rate={val_rate:.2f} | "
          f"训练={len(idx_train)} 验证=正常{num_val_normal}+异常{num_val_abnormal} | "
          f"测试=正常{len(remaining_normal)-num_val_normal}+异常{len(abnormal_idx)-num_val_abnormal}")

    all_normal_label_idx = [i for i in idx_train if ano_labels[i] == 0]
    rate = 0.5
    normal_label_idx = all_normal_label_idx[:int(len(all_normal_label_idx) * rate)]

    random.shuffle(normal_label_idx)
    if dataset in ['Amazon']:
        abnormal_label_idx = normal_label_idx[:int(len(normal_label_idx) * 0.15)]
    else:
        abnormal_label_idx = normal_label_idx[:int(len(normal_label_idx) * 0.15)]

    return adj, feat, ano_labels, all_idx, idx_train, idx_val, idx_test, \
           ano_labels, str_ano_labels, attr_ano_labels, normal_label_idx, abnormal_label_idx


# ==================== 从run.py迁移的工具函数 ====================

def as_numpy_1d(values):
    """将torch tensor或数组转成1维numpy"""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values).reshape(-1)


def normalize_score(score, ref_score=None):
    """将分数映射到 [0,1] 区间"""
    score = as_numpy_1d(score).astype(np.float64)
    ref = score if ref_score is None else as_numpy_1d(ref_score).astype(np.float64)
    finite_ref = ref[np.isfinite(ref)]
    if finite_ref.size == 0:
        return np.zeros_like(score, dtype=np.float64)
    fill_value = float(np.nanmedian(finite_ref))
    score = np.nan_to_num(score, nan=fill_value, posinf=np.nanmax(finite_ref), neginf=np.nanmin(finite_ref))
    ref = np.nan_to_num(ref, nan=fill_value, posinf=np.nanmax(finite_ref), neginf=np.nanmin(finite_ref))
    q25, q75 = np.percentile(ref, [25, 75])
    scale = q75 - q25
    if not np.isfinite(scale) or scale < 1e-12:
        scale = np.std(ref) + 1e-12
    z = (score - np.median(ref)) / scale
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def calculate_precision_at_k(preds, labels, k=None):
    """计算 Precision@K"""
    nan_mask = ~np.isnan(preds)
    if np.any(nan_mask):
        preds = preds[nan_mask]
        labels = labels[nan_mask]
    preds = np.array(preds)
    labels = np.array(labels)
    if k is None:
        k = int(np.sum(labels))
    k = min(k, len(preds))
    top_k_indices = np.argsort(preds)[::-1][:k]
    true_positives = np.sum(labels[top_k_indices] == 1)
    return true_positives / k if k > 0 else 0.0


def evaluate_metrics(preds, labels):
    """计算 AUC, AP, Precision@K"""
    nan_mask = ~np.isnan(preds)
    if np.any(nan_mask):
        preds = preds[nan_mask]
        labels = labels[nan_mask]
    if len(preds) > 0:
        auc = roc_auc_score(labels, preds)
        ap = average_precision_score(labels, preds, pos_label=1)
        precision_at_k = calculate_precision_at_k(preds, labels, k=None)
    else:
        auc = 0.0
        ap = 0.0
        precision_at_k = 0.0
    return auc, ap, precision_at_k


def prediction_from_classifier(clf, features):
    """从sklearn分类器获取预测分数"""
    if hasattr(clf, 'predict_proba'):
        return clf.predict_proba(features)[:, 1]
    if hasattr(clf, 'decision_function'):
        return clf.decision_function(features)
    return clf.predict(features)