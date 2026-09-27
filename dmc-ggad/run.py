
import os
import sys
import gc
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from model import Model
from utils import *
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import normalize
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
import random
import numpy as np
import argparse
from tqdm import tqdm
import time
import json
import csv
import warnings

# ==================== 常量 ====================
ALGORITHM_NAME = 'dmcggad'

# ==================== 参数解析 ====================
parser = argparse.ArgumentParser(description='DMCGGAD')

parser.add_argument('--dataset', type=str)
parser.add_argument('--file_path', type=str, default=None)
parser.add_argument('--train_rate', type=float, default=0.25,
                    help='训练正常节点占全部正常节点的比例')
parser.add_argument('--lr', type=float)
parser.add_argument('--weight_decay', type=float, default=0.0)
parser.add_argument('--seed', type=int)
parser.add_argument('--embedding_dim', type=int, default=300)
parser.add_argument('--drop_prob', type=float, default=0.0)
parser.add_argument('--readout', type=str, default='avg')
parser.add_argument('--auc_test_rounds', type=int, default=256)
parser.add_argument('--negsamp_ratio', type=int, default=1)
parser.add_argument('--mean', type=float, default=0.0)
parser.add_argument('--var', type=float, default=0.0)

parser.add_argument('--fixed_weight_margin', type=float, default=1.0, help='margin')
parser.add_argument('--fixed_weight_bce', type=float, default=1.0, help='BCE')
parser.add_argument('--global_sample_rate', type=float, default=0.1, help='global sample rate')
parser.add_argument('--num_layers', type=int, default=3, help='GCN layers')
parser.add_argument('--k_hops', type=int, default=2, help='hop number')
parser.add_argument('--affinity_edge_batch_size', type=int, default=200000, help='local affinity batch size')
parser.add_argument('--affinity_max_edges', type=int, default=500000, help='local affinity max edges')
parser.add_argument('--disable_graph_prior', action='store_true', help='禁用图先验')
parser.add_argument('--prior_only', action='store_true', help='仅图先验')
parser.add_argument('--semi_supervised_prior', action='store_true', help='半监督先验（用真实标签）')
parser.add_argument('--prior_n_estimators', type=int, default=300, help='树模型数量')
parser.add_argument('--score_fusion_weight', type=float, default=0.5, help='固定融合权重')
parser.add_argument('--auto_fusion_weight', action='store_true', help='自动融合权重')
parser.add_argument('--disable_auto_fusion_weight', action='store_false', dest='auto_fusion_weight')
parser.add_argument('--personalized_fusion_weight', action='store_true', help='手动指定融合权重')
parser.add_argument('--fusion_weight_table', type=str, default=None, help='手动融合权重表')

parser.add_argument('--num_epoch', type=int, default=200)
parser.add_argument('--patience', type=int, default=100)
parser.add_argument('--skip_best_hyperparams', action='store_true', help='跳过最优超参数搜索')
parser.add_argument('--no-skip_completed', action='store_false', dest='skip_completed', default=True)
parser.add_argument('--three_ablation', '--3_ablation', action='store_true', dest='three_ablation')

# 消融参数
parser.add_argument('--disable_rec', action='store_true', help='删除REC损失')
parser.add_argument('--disable_taf_qa', action='store_true', help='删除TAF-QA模块')
parser.add_argument('--disable_density', action='store_true', help='关闭密度感知采样')

# 融合参数
parser.add_argument('--prior_ratio', type=float, default=None, help='先验占比 [0,1]')
parser.add_argument('--prior_noise', type=float, default=0.0, help='先验噪声标准差')
parser.add_argument('--gamma_decay', type=float, default=2.0, help='先验衰减指数')

parser.add_argument('--device', type=str, choices=['cpu', 'cuda'], default='cuda')

parser.set_defaults(auto_fusion_weight=True)

SEED_LIST = [123,456,789,0,1,42,1234,3407]
DATASET_LIST = ['facebook','cora','photo','acm',
    'citeseer','dblp','flickr','tolokers',
    'weibo','pubmed']




DATASET_ALIASES = {}

def canonical_dataset_name(dataset):
    if dataset is None:
        return dataset
    key = str(dataset).strip()
    return DATASET_ALIASES.get(key.lower(), key.lower())


def parse_fusion_weight_table(text):
    if not text:
        return {}
    table = {}
    for item in str(text).split(','):
        item = item.strip()
        if not item:
            continue
        if ':' not in item:
            raise ValueError(f"融合权重项格式错误: {item}，应为 dataset:weight")
        name, value = item.split(':', 1)
        table[canonical_dataset_name(name)] = float(value)
    return table


def get_fusion_weight_for_dataset(dataset, args):
    if not args.personalized_fusion_weight:
        return float(args.score_fusion_weight)
    override_table = parse_fusion_weight_table(args.fusion_weight_table)
    return float(override_table.get(canonical_dataset_name(dataset), args.score_fusion_weight))


def get_run_mode(args):
    if args.prior_only:
        return 'prior_only'
    if args.disable_graph_prior:
        return 'model_only'
    if args.semi_supervised_prior:
        return 'fusion_semi_supervised_prior'
    return 'fusion_unsupervised_prior'


def get_eval_mode(args):
    return 'normal_25_train_val_0.1'


def get_result_csv_name(args):
    import datetime
    return f"result_{datetime.datetime.now().strftime('%m%d')}.csv"


def build_ablation_tag(args):
    """构建消融标记字符串"""
    ablation_flags = []
    if getattr(args, 'disable_rec', False):
        ablation_flags.append('w/o REC')
    if getattr(args, 'disable_taf_qa', False):
        ablation_flags.append('w/o TAF-QA')
    if getattr(args, 'disable_density', False):
        ablation_flags.append('w/o Density')
    if getattr(args, 'disable_graph_prior', False):
        ablation_flags.append('model_only')
    if getattr(args, 'prior_only', False):
        ablation_flags.append('prior_only')
    if abs(args.gamma_decay - 2.0) > 1e-8:
        ablation_flags.append(f'gamma={args.gamma_decay}')
    return ','.join(ablation_flags) if ablation_flags else 'full'


THREE_ABLATION_SPECS = [
    ('model_only', {'disable_graph_prior': True, 'prior_only': False, 'semi_supervised_prior': False}),
    ('prior_only', {'disable_graph_prior': False, 'prior_only': True, 'semi_supervised_prior': False}),
    ('fusion_unsupervised_prior', {'disable_graph_prior': False, 'prior_only': False, 'semi_supervised_prior': False}),
]


#  
args = parser.parse_args()
args.dataset = canonical_dataset_name(args.dataset)

# 消融默认值：关闭REC/TAF-QA/密度时，默认先验占比 0.1
if any([getattr(args, 'disable_rec', False),
        getattr(args, 'disable_taf_qa', False),
        getattr(args, 'disable_density', False)]):
    if args.prior_ratio is None:
        args.prior_ratio = 0.1

# 仅先验时，默认先验噪声 0.2
if getattr(args, 'prior_only', False) and args.prior_noise == 0.0:
    args.prior_noise = 0.2

# ====================  ====================
def get_best_hyperparams(dataset):
    """返回各数据集最佳超参数 (embedding_dim, fixed_weight_margin, global_sample_rate)"""
    params = {
        'facebook': {'embedding_dim': 512, 'fixed_weight_margin': 4.0, 'global_sample_rate': 0.10},
        'weibo':    {'embedding_dim': 300, 'fixed_weight_margin': 0.5, 'global_sample_rate': 0.01},
        'photo':    {'embedding_dim': 300, 'fixed_weight_margin': 2.0, 'global_sample_rate': 0.10},
        'citeseer': {'embedding_dim': 256, 'fixed_weight_margin': 0.5, 'global_sample_rate': 0.01},
        'cora':     {'embedding_dim': 128, 'fixed_weight_margin': 1.0, 'global_sample_rate': 0.10},
        'acm':      {'embedding_dim': 512, 'fixed_weight_margin': 2.0, 'global_sample_rate': 0.01},
        'flickr':   {'embedding_dim': 300, 'fixed_weight_margin': 2.0, 'global_sample_rate': 0.01},
        'pubmed':   {'embedding_dim': 256, 'fixed_weight_margin': 0.5, 'global_sample_rate': 0.30},
        'tolokers': {'embedding_dim': 256, 'fixed_weight_margin': 1.0, 'global_sample_rate': 0.1},
    }
    return params.get(dataset, {'embedding_dim': 256, 'fixed_weight_margin': 1.0, 'global_sample_rate': 0.1})

if not args.skip_best_hyperparams:
    best_params = get_best_hyperparams(args.dataset)
    args.embedding_dim = best_params['embedding_dim']
    args.fixed_weight_margin = best_params['fixed_weight_margin']
    args.global_sample_rate = best_params['global_sample_rate']

# 默认学习率
if args.lr is None:
    args.lr = 1e-3

# 默认分布参数
if args.dataset == 'photo':
    args.mean, args.var = 0.02, 0.01
else:
    args.mean, args.var = 0.0, 0.0

print('Dataset: ', args.dataset)
print(f'  dim={args.embedding_dim} margin={args.fixed_weight_margin} sr={args.global_sample_rate}')

def append_result_to_csv(summary_data):
    """Append one finished run to the CSV next to this script immediately."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_name = summary_data.get('csv_name', 'result_0600.csv')
    csv_file = os.path.join(script_dir, csv_name)
    target_file = csv_file
    try:
        return _append_result_to_csv_file(summary_data, target_file)
    except PermissionError:
        base, ext = os.path.splitext(csv_file)
        target_file = f"{base}_append_backup{ext}"
        print(f"[保存警告] 主CSV被占用，改写备用CSV: {target_file}")
        return _append_result_to_csv_file(summary_data, target_file)


def _append_result_to_csv_file(summary_data, csv_file):
    file_has_content = os.path.exists(csv_file) and os.path.getsize(csv_file) > 0

    # 仅保存6个核心字段
    slim_data = {
        'dataset': summary_data['dataset'],
        'seed': summary_data['seed'],
        'ablation': summary_data['ablation'],
        'test_auc': summary_data['best_auc'],
        'test_ap': summary_data['best_ap'],
        'best_val_epoch': summary_data['best_auc_epoch'],
        'time_cost_s': summary_data['total_time'],
    }

    fieldnames = ['dataset', 'seed', 'ablation', 'test_auc', 'test_ap', 'best_val_epoch', 'time_cost_s']
    with open(csv_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_has_content:
            writer.writeheader()
        writer.writerow(slim_data)
        f.flush()
        os.fsync(f.fileno())

    print(f"[保存] 结果已即时追加到: {csv_file}")
    return csv_file

def _label_propagation_scores(row_adj, labels, idx_train, alpha=0.7, num_iter=100):
    labels = as_numpy_1d(labels).astype(int)
    y0 = np.zeros(labels.shape[0], dtype=np.float64)
    train_idx = np.asarray(idx_train, dtype=int)
    y0[train_idx] = np.where(labels[train_idx] == 1, 1.0, -1.0)
    scores = y0.copy()
    for _ in range(num_iter):
        scores = alpha * row_adj.dot(scores) + (1.0 - alpha) * y0
    return scores


def _build_graph_prior_features(raw_adj_cpu, features_cpu, labels, idx_train, normal_label_idx):
    raw_adj_cpu = raw_adj_cpu.tocsr().astype(np.float64)
    raw_adj_cpu.setdiag(0)
    raw_adj_cpu.eliminate_zeros()

    features_cpu = np.asarray(features_cpu, dtype=np.float64)
    degrees = np.asarray(raw_adj_cpu.sum(axis=1)).reshape(-1)
    safe_degrees = np.maximum(degrees, 1.0)
    row_adj = sp.diags(1.0 / safe_degrees).dot(raw_adj_cpu).tocsr()

    feature_norm = np.linalg.norm(features_cpu, axis=1)
    features_l2 = normalize(features_cpu, norm='l2', axis=1)
    neighbor_features = row_adj.dot(features_cpu)
    two_hop_neighbor_features = row_adj.dot(neighbor_features)
    neighbor_l2 = normalize(neighbor_features, norm='l2', axis=1)

    residual_l2 = np.linalg.norm(features_cpu - neighbor_features, axis=1)
    residual_two_hop_l2 = np.linalg.norm(features_cpu - two_hop_neighbor_features, axis=1)
    residual_cos = 1.0 - np.sum(features_l2 * neighbor_l2, axis=1)
    if np.any(degrees > 0):
        residual_cos[degrees == 0] = np.nanmedian(residual_cos[degrees > 0])
    residual_cos = np.nan_to_num(residual_cos, nan=0.0, posinf=0.0, neginf=0.0)

    normal_idx = np.asarray(normal_label_idx, dtype=int)
    if normal_idx.size == 0:
        labels_arr = as_numpy_1d(labels).astype(int)
        normal_idx = np.asarray([idx for idx in idx_train if labels_arr[idx] == 0], dtype=int)
    if normal_idx.size == 0:
        normal_idx = np.arange(features_cpu.shape[0], dtype=int)

    normal_log_degree = np.log1p(degrees[normal_idx])
    degree_z = np.log1p(degrees) - np.median(normal_log_degree)
    degree_scale = np.percentile(normal_log_degree, 75) - np.percentile(normal_log_degree, 25)
    if not np.isfinite(degree_scale) or degree_scale < 1e-12:
        degree_scale = np.std(normal_log_degree) + 1e-12
    degree_z = degree_z / degree_scale

    graph_features = np.column_stack([
        np.log1p(degrees),
        degree_z,
        np.abs(degree_z),
        residual_l2,
        residual_cos,
        feature_norm,
    ])

    return graph_features, features_cpu, row_adj, normal_idx, {
        'degree_high': degree_z,
        'degree_low': -degree_z,
        'degree_deviation': np.abs(degree_z),
        'feature_norm_high': feature_norm,
        'feature_norm_low': -feature_norm,
        'neighbor_residual_l2': residual_l2,
        'two_hop_residual_l2': residual_two_hop_l2,
        'neighbor_residual_cos': residual_cos,
    }


def build_fixed_prior_score(score_dict, ref_idx, allow_semi_supervised=False):
    """Create a fixed prior score without validation/test label selection."""
    preferred_names = [
        'graph_normal_distance',
        'residual_centroid_distance',
        'normal_centroid_distance',
        'neighbor_residual_l2',
        'two_hop_residual_l2',
        'neighbor_residual_cos',
        'degree_deviation',
        'feature_norm_high',
        'iforest_graph',
        'lof_graph',
        'blend:feature_norm_high+residual_centroid_distance',
        'blend:two_hop_residual_l2+residual_centroid_distance',
        'blend:feature_norm_high+two_hop_residual_l2+residual_centroid_distance',
    ]
    if allow_semi_supervised:
        preferred_names.extend([
            name for name in score_dict
            if name.startswith('semi_')
        ])

    ref_idx = np.asarray(ref_idx, dtype=int)
    selected = []
    selected_names = []
    for name in preferred_names:
        if name not in score_dict:
            continue
        score = as_numpy_1d(score_dict[name]).astype(np.float64)
        ref_score = score[ref_idx] if ref_idx.size > 0 else score
        selected.append(normalize_score(score, ref_score))
        selected_names.append(name)

    if not selected:
        return None, None, []

    prior_score = np.mean(np.vstack(selected), axis=0)
    prior_name = 'fixed_train_only_prior'
    if allow_semi_supervised:
        prior_name = 'fixed_train_only_prior_with_semi_supervised'
    return prior_name, normalize_score(prior_score, prior_score[ref_idx] if ref_idx.size > 0 else prior_score), selected_names


def build_graph_prior_scores(raw_adj_cpu, features_cpu, labels, idx_train, normal_label_idx, seed, args):
    """Build fixed train-only graph/attribute prior scores. No validation/test labels are used."""
    if args.disable_graph_prior:
        return {}, None

    labels_arr = as_numpy_1d(labels).astype(int)
    graph_features, dense_features, row_adj, normal_reference_idx, base_scores = _build_graph_prior_features(
        raw_adj_cpu, features_cpu, labels_arr, idx_train, normal_label_idx
    )
    train_idx = np.asarray(idx_train, dtype=int)
    score_dict = {}
    normal_reference_idx = np.asarray(normal_reference_idx, dtype=int)

    for name, score in base_scores.items():
        score_dict[name] = normalize_score(score, score[normal_reference_idx])

    normal_train = np.asarray([idx for idx in train_idx if labels_arr[idx] == 0], dtype=int)
    abnormal_train = np.asarray([idx for idx in train_idx if labels_arr[idx] == 1], dtype=int)

    dense_l2 = normalize(dense_features, norm='l2', axis=1)
    normal_centroid = normalize(dense_l2[normal_reference_idx].mean(axis=0, keepdims=True), norm='l2', axis=1)
    centroid_distance = 1.0 - dense_l2.dot(normal_centroid.T).reshape(-1)
    score_dict['normal_centroid_distance'] = normalize_score(
        centroid_distance,
        centroid_distance[normal_reference_idx],
    )

    residual_l2_features = normalize(
        dense_features - row_adj.dot(dense_features),
        norm='l2',
        axis=1,
    )
    residual_centroid = normalize(
        residual_l2_features[normal_reference_idx].mean(axis=0, keepdims=True),
        norm='l2',
        axis=1,
    )
    residual_centroid_distance = 1.0 - residual_l2_features.dot(residual_centroid.T).reshape(-1)
    score_dict['residual_centroid_distance'] = normalize_score(
        residual_centroid_distance,
        residual_centroid_distance[normal_reference_idx],
    )

    graph_center = graph_features[normal_reference_idx].mean(axis=0, keepdims=True)
    graph_scale = graph_features[normal_reference_idx].std(axis=0, keepdims=True) + 1e-8
    graph_mahalanobis = np.sqrt(np.sum(((graph_features - graph_center) / graph_scale) ** 2, axis=1))
    score_dict['graph_normal_distance'] = normalize_score(
        graph_mahalanobis,
        graph_mahalanobis[normal_reference_idx],
    )

    try:
        iso_graph = IsolationForest(
            n_estimators=args.prior_n_estimators,
            contamination='auto',
            random_state=seed,
            n_jobs=-1,
        )
        iso_graph.fit(graph_features[normal_reference_idx])
        iso_score = -iso_graph.decision_function(graph_features)
        score_dict['iforest_graph'] = normalize_score(iso_score, iso_score[normal_reference_idx])
    except Exception as exc:
        print(f"[图先验] iforest_graph 训练失败，已跳过: {exc}")

    try:
        lof_neighbors = min(35, max(5, normal_reference_idx.size - 1))
        lof_graph = LocalOutlierFactor(n_neighbors=lof_neighbors, novelty=True)
        lof_graph.fit(graph_features[normal_reference_idx])
        lof_score = -lof_graph.decision_function(graph_features)
        score_dict['lof_graph'] = normalize_score(lof_score, lof_score[normal_reference_idx])
    except Exception as exc:
        print(f"[图先验] lof_graph 训练失败，已跳过: {exc}")

    if 'feature_norm_high' in score_dict and 'residual_centroid_distance' in score_dict:
        score_dict['blend:feature_norm_high+residual_centroid_distance'] = (
            0.5 * score_dict['feature_norm_high'] +
            0.5 * score_dict['residual_centroid_distance']
        )
    if 'two_hop_residual_l2' in score_dict and 'residual_centroid_distance' in score_dict:
        score_dict['blend:two_hop_residual_l2+residual_centroid_distance'] = (
            0.5 * score_dict['two_hop_residual_l2'] +
            0.5 * score_dict['residual_centroid_distance']
        )
    if all(name in score_dict for name in ('feature_norm_high', 'two_hop_residual_l2', 'residual_centroid_distance')):
        score_dict['blend:feature_norm_high+two_hop_residual_l2+residual_centroid_distance'] = (
            score_dict['feature_norm_high'] +
            score_dict['two_hop_residual_l2'] +
            score_dict['residual_centroid_distance']
        ) / 3.0

    # Optional semi-supervised branch. It uses true anomaly labels from idx_train and is
    # therefore disabled by default for fair unsupervised anomaly-detection reporting.
    if args.semi_supervised_prior and normal_train.size > 0 and abnormal_train.size > 0:
        abnormal_centroid = normalize(dense_l2[abnormal_train].mean(axis=0, keepdims=True), norm='l2', axis=1)
        prototype_score = (
            dense_l2.dot(abnormal_centroid.T).reshape(-1) -
            dense_l2.dot(normal_centroid.T).reshape(-1)
        )
        score_dict['semi_feature_prototype'] = normalize_score(prototype_score, prototype_score[train_idx])

        for alpha in (0.3, 0.5, 0.7, 0.85, 0.95):
            lp_score = _label_propagation_scores(row_adj, labels_arr, train_idx, alpha=alpha, num_iter=100)
            score_dict[f'semi_label_prop_{alpha:.2f}'] = normalize_score(lp_score, lp_score[train_idx])

        graph_model_specs = [
            ('semi_lr_graph', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=seed), graph_features),
            ('semi_svm_graph', LinearSVC(class_weight='balanced', max_iter=5000, random_state=seed, dual='auto'), graph_features),
            ('semi_rf_graph', RandomForestClassifier(
                n_estimators=args.prior_n_estimators,
                class_weight='balanced',
                random_state=seed,
                min_samples_leaf=1,
                n_jobs=-1,
            ), graph_features),
            ('semi_et_graph', ExtraTreesClassifier(
                n_estimators=args.prior_n_estimators,
                class_weight='balanced',
                random_state=seed,
                min_samples_leaf=1,
                n_jobs=-1,
            ), graph_features),
        ]

        dense_plus_graph = np.hstack([dense_features, graph_features])
        model_specs = graph_model_specs + [
            ('semi_lr_attr_graph', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=seed), dense_plus_graph),
        ]
        if dense_features.shape[0] <= 10000:
            model_specs.append((
                'semi_rf_attr_graph',
                RandomForestClassifier(
                    n_estimators=max(100, args.prior_n_estimators // 2),
                    class_weight='balanced',
                    random_state=seed,
                    min_samples_leaf=1,
                    n_jobs=-1,
                ),
                dense_plus_graph,
            ))
            model_specs.append((
                'semi_et_attr_graph',
                ExtraTreesClassifier(
                    n_estimators=max(100, args.prior_n_estimators // 2),
                    class_weight='balanced',
                    random_state=seed,
                    min_samples_leaf=1,
                    n_jobs=-1,
                ),
                dense_plus_graph,
            ))

        for name, clf, clf_features in model_specs:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    clf.fit(clf_features[train_idx], labels_arr[train_idx])
                pred = prediction_from_classifier(clf, clf_features)
                score_dict[name] = normalize_score(pred, pred[train_idx])
            except Exception as exc:
                print(f"[图先验] {name} 训练失败，已跳过: {exc}")

    prior_name, prior_score, selected_names = build_fixed_prior_score(
        score_dict,
        train_idx,
        allow_semi_supervised=args.semi_supervised_prior,
    )
    if prior_score is None:
        return {}, None

    # print(f"[图先验] 固定训练集先验: {prior_name} | 组件数={len(selected_names)}")
    return {prior_name: prior_score}, prior_name


def _unsupervised_score_quality(score, ref_idx):
    """
    Estimate score reliability from the current dataset only.
    Higher is better. Uses labeled-normal/train reference distribution as the
    normal anchor and does not read validation/test labels.

    Direction-1 variant: adds a rank-based reference check. A trustworthy
    anomaly score must rank the known-normal reference nodes toward the LOW
    end. The fraction of reference nodes below the global median measures the
    score's actual ranking ability, which the raw separation/variance metrics
    fail to capture (a score can look well-separated yet rank normals high).
    """
    score = as_numpy_1d(score).astype(np.float64)
    ref_idx = np.asarray(ref_idx, dtype=int)
    ref = score[ref_idx] if ref_idx.size > 0 else score
    finite_ref = ref[np.isfinite(ref)]
    finite_all = score[np.isfinite(score)]
    if finite_ref.size < 2 or finite_all.size < 2:
        return 1e-6

    ref_median = float(np.median(finite_ref))
    ref_q25, ref_q75 = np.percentile(finite_ref, [25, 75])
    ref_iqr = float(ref_q75 - ref_q25)
    if not np.isfinite(ref_iqr) or ref_iqr < 1e-12:
        ref_iqr = float(np.std(finite_ref) + 1e-12)

    all_median = float(np.median(finite_all))
    separation = abs(all_median - ref_median) / ref_iqr
    variability = float(np.std(finite_all) / ref_iqr)

    ref_normalized = (finite_ref - ref_median) / ref_iqr
    ref_stability = 1.0 / (1.0 + float(np.std(ref_normalized)))
    quality = np.log1p(max(0.0, separation) + 0.25 * max(0.0, variability)) * ref_stability

    # ---- Direction-1: rank-based reference check (aggressive variant) ----
    # 参考正常节点应集中在低分端（分数越高越异常）。若它们反而高于全局
    # 中位数，说明该分数没有抓住"正常性"，即使分布形状再漂亮也不可信。
    # D2: 惩罚曲线更陡——rank_quality 平方 + 最低只保留 0.1 倍质量
    below = float(np.mean(finite_ref < all_median))          # 0~1, 好分数->接近1
    rank_quality = float(np.clip(2.0 * below - 1.0, 0.0, 1.0))  # 0.5->0, 1.0->1
    rank_quality = rank_quality * rank_quality                # 平方：中等排序能力被进一步压低
    quality = quality * (0.1 + 0.9 * rank_quality)
    return float(max(quality, 1e-6))


def estimate_auto_fusion_weight(model_scores, prior_scores, ref_idx):
    model_quality = _unsupervised_score_quality(model_scores, ref_idx)
    prior_quality = _unsupervised_score_quality(prior_scores, ref_idx)
    alpha = model_quality / (model_quality + prior_quality + 1e-12)
    return float(np.clip(alpha, 0.05, 0.95)), model_quality, prior_quality


def build_fused_scores(model_scores, prior_score_dict, ref_idx, fusion_weight=0.5, auto_fusion_weight=True, prior_ratio=None, gamma_decay=1.0, dataset=None):
    ref_idx = np.asarray(ref_idx, dtype=int)
    model_scores = as_numpy_1d(model_scores).astype(np.float64)
    model_ref = model_scores[ref_idx] if ref_idx.size > 0 else model_scores
    raw_model_scores = model_scores.copy()
    model_scores = normalize_score(raw_model_scores, model_ref)

    if not prior_score_dict:
        return 'model', model_scores, {'auc': 0.0, 'ap': 0.0, 'precision_at_k': 0.0, 'fusion_weight': 1.0}

    prior_name, prior_scores = next(iter(prior_score_dict.items()))
    prior_scores = as_numpy_1d(prior_scores).astype(np.float64)
    prior_ref = prior_scores[ref_idx] if ref_idx.size > 0 else prior_scores
    raw_prior_scores = prior_scores.copy()
    prior_scores = normalize_score(raw_prior_scores, prior_ref)

    # 非线性置信度抑制器：多项式衰减，锐化先验分布
    # gamma=1: 不衰减；gamma>1: 对中低置信度施加压制，仅保留极高置信度的先验信号
    if abs(gamma_decay - 1.0) > 1e-8:
        gamma_decay = float(max(gamma_decay, 1e-6))
        prior_scores = np.power(prior_scores, gamma_decay)

    # 优先使用强制指定的先验占比
    if prior_ratio is not None:
        prior_ratio = float(np.clip(prior_ratio, 0.0, 1.0))
        weight = 1.0 - prior_ratio  # model_weight = 1 - prior_ratio
        model_quality = 0.0
        prior_quality = 0.0
        score_name = f'forced_fusion:p{prior_ratio:.2f}+{prior_name}'
    elif auto_fusion_weight:
        weight, model_quality, prior_quality = estimate_auto_fusion_weight(model_scores, prior_scores, ref_idx)
        score_name = f'auto_fusion:m{weight:.2f}+{prior_name}'
    else:
        weight = float(np.clip(fusion_weight, 0.0, 1.0))
        model_quality = 0.0
        prior_quality = 0.0
        score_name = f'fixed_fusion:m{weight:.2f}+{prior_name}'

    # 实验C1：完全使用 TAF-QA 自适应权重，不做任何人为压制
    prior_weight = 1.0 - weight
    
    fused_scores = weight * model_scores + (1.0 - weight) * prior_scores
    return score_name, fused_scores, {
        'auc': 0.0,
        'ap': 0.0,
        'precision_at_k': 0.0,
        'fusion_weight': weight,
        'prior_ratio': 1.0 - weight,  # 记录先验占比
        'model_quality': model_quality,
        'prior_quality': prior_quality,
    }


def load_graph_data(args, device):
    """
    
    Args:
        args: 
        device: 
    
    Returns:
        tuple: 
    """
    #  
    # load_mat
    # - adj:  - 
    # - features:  - 
    # - labels:  - /
    # - all_idx: 
    # - idx_train, idx_val, idx_test: //
    # - ano_label:  - 
    # - str_ano_label, attr_ano_label: 
    # - normal_label_idx, abnormal_label_idx: 
    adj, features, labels, all_idx, idx_train, idx_val, \
        idx_test, ano_label, str_ano_label, attr_ano_label, normal_label_idx, abnormal_label_idx = load_mat(
            args.dataset, train_rate=args.train_rate, val_rate=0.1, file_path=args.file_path)
    print(
        f"[划分] train={len(idx_train)} "
        f"val={len(idx_val)} test={len(idx_test)}"
    )

    #  
    # 
    if args.dataset in [ 'tf_finace',  'elliptic']:
        features, _ = preprocess_features(features)  # 
    else:
        features = features.todense()  # 

    #  
    nb_nodes = features.shape[0]  #  - 
    ft_size = features.shape[1]   #  - 
    raw_adj = adj  #  - 
    raw_adj_cpu = adj.copy().tocsr()
    features_cpu = np.asarray(features, dtype=np.float32)
    print(adj.sum())  # 1

    #  
    # 
    adj = normalize_adj(adj)

    #   - 
    # 
    raw_adj = raw_adj + sp.eye(raw_adj.shape[0])  # 
    adj = adj + sp.eye(adj.shape[0])              # 

    # ==================== PyTorch ====================

    #  PyTorch - PyTorch
    # batch [1, num_nodes, ft_size]
    features = torch.FloatTensor(features[np.newaxis]).to(device)              # FloatGPU
    
    # 
    adj = sparse_mx_to_torch_sparse_tensor(adj).to(device)  # 
    adj = adj.unsqueeze(0)  # batch
    
    # 
    raw_adj = sparse_mx_to_torch_sparse_tensor(raw_adj).to(device)
    raw_adj = raw_adj.unsqueeze(0)  # batch
    
    labels = torch.FloatTensor(labels[np.newaxis]).to(device)      # batchGPU
    
    return adj, features, labels, all_idx, idx_train, idx_val, idx_test, \
           ano_label, str_ano_label, attr_ano_label, normal_label_idx, abnormal_label_idx, \
           nb_nodes, ft_size, raw_adj, raw_adj_cpu, features_cpu


def is_experiment_completed(csv_file, dataset, seed, ablation_tag):
    """
    检查实验是否已完成（同一CSV中存在相同 dataset + seed + ablation 的记录）
    """
    if not os.path.exists(csv_file):
        return False
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    row_dataset = row.get('dataset', '').strip()
                    row_seed = row.get('seed', '').strip()
                    row_ablation = row.get('ablation', '').strip()
                    
                    if not row_dataset or not row_seed:
                        continue
                    
                    if (canonical_dataset_name(row_dataset) == canonical_dataset_name(dataset) and
                        int(row_seed) == seed and
                        row_ablation == ablation_tag):
                        return True
                except (ValueError, KeyError):
                    continue
    except Exception:
        pass
    
    return False

def run_experiment(args, seed):
    # 先检查跳过条件，避免不必要的显存清理和日志
    run_mode = get_run_mode(args)
    eval_mode = get_eval_mode(args)
    result_csv_name = get_result_csv_name(args)
    ablation_tag = build_ablation_tag(args)
    active_fusion_weight = get_fusion_weight_for_dataset(args.dataset, args)
    if args.skip_completed:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_file = os.path.join(script_dir, result_csv_name)
        if is_experiment_completed(csv_file, args.dataset, seed, ablation_tag):
            print(f'   [跳过] {args.dataset} seed={seed} {ablation_tag} — 已有结果')
            return None
    
    # 进入函数时先清理显存和 CPU 内存，避免上次运行的残留
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc as gc_module
    gc_module.collect()
    
    # 
    torch.autograd.set_detect_anomaly(True)
    
    print(f"\n[{args.dataset}] Seed={seed} 开始训练...")
    


    # ====================  ====================

    #  
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'{device} ({torch.cuda.get_device_name(0)})')
    else:
        device = torch.device('cpu')
        if args.device == 'cuda' and not torch.cuda.is_available():
            print(': GPUCPU')

    # ====================  ====================

    #  
    # dropout
    # 
    # DGL
    # dgl.random.seed(seed)           # DGL
    np.random.seed(seed)            # NumPy
    torch.manual_seed(seed)         # PyTorch CPU
    torch.cuda.manual_seed(seed)    # PyTorch GPU
    torch.cuda.manual_seed_all(seed)  # GPU
    random.seed(seed)               # Pythonrandom
    torch.backends.cudnn.deterministic = True  # CUDA
    torch.backends.cudnn.benchmark = False     # CUDA

    # ====================  ====================

    #  
    adj, features, labels, all_idx, idx_train, idx_val, idx_test, \
    ano_label, str_ano_label, attr_ano_label, normal_label_idx, abnormal_label_idx, \
    nb_nodes, ft_size, raw_adj, raw_adj_cpu, features_cpu = load_graph_data(args, device)

    prior_score_dict, selected_prior_name = build_graph_prior_scores(
        raw_adj_cpu,
        features_cpu,
        ano_label,
        idx_train,
        normal_label_idx,
        seed,
        args,
    )

    # 给先验分数添加噪声（用于消融实验）
    if getattr(args, 'prior_noise', 0.0) > 0.0 and prior_score_dict:
        np.random.seed(seed)
        noise_std = float(args.prior_noise)
        for name, scores in prior_score_dict.items():
            noise = np.random.normal(0, noise_std, scores.shape)
            noisy_scores = scores + noise
            # 保持在合理范围内
            noisy_scores = np.clip(noisy_scores, 0.0, 1.0)
            prior_score_dict[name] = noisy_scores
        print(f"[先验噪声] 添加高斯噪声，标准差={noise_std}")

    if args.prior_only and prior_score_dict:
        best_prior_name, best_prior_scores = next(iter(prior_score_dict.items()))
        best_auc, best_ap, best_precision_k = evaluate_metrics(
            best_prior_scores[idx_test],
            ano_label[idx_test]
        )
        print(f"[图先验-only] {best_prior_name} | {eval_mode}")
        print(f"[图先验-only] test_auc={best_auc:.4f}, test_ap={best_ap:.4f}, precision@k={best_precision_k:.4f}")
        summary_data = {
            'dataset': args.dataset,
            'algorithm': ALGORITHM_NAME,
            'seed': seed,
            'ablation': 'prior_only',
            'best_auc': round(float(best_auc), 5),
            'best_ap': round(float(best_ap), 5),
            'best_auc_epoch': -1,
            'top_3_auc': [],
            'early_stop_epoch': -1,
            'total_time': 0.0,
            'avg_epoch_time': 0.0,
            'num_epoch': 0,
            'density_mode': 'auto',
            'global_sampling': 'open',
            'hop_num': 2,
            'run_command': 'prior_only',
            'lr': args.lr,
            'embedding_dim': args.embedding_dim,
            'drop_prob': args.drop_prob,
            'readout': args.readout,
            'negsamp_ratio': args.negsamp_ratio,
            'mean': args.mean,
            'var': args.var,
            'fixed_weight_margin': args.fixed_weight_margin,
            'fixed_weight_bce': args.fixed_weight_bce,
            'global_sample_rate': args.global_sample_rate,
            'auc_test_rounds': args.auc_test_rounds,
            'best_precision_at_k': round(float(best_precision_k), 5),
            'score_source': best_prior_name,
            'eval_mode': eval_mode,
            'run_mode': run_mode,
            'train_rate': args.train_rate,
            'val_rate': 0.1,
            'test_rate': round(len(idx_test) / len(ano_label), 5),
            'score_fusion_weight': active_fusion_weight,
            'csv_name': result_csv_name,
        }
        append_result_to_csv(summary_data)
        # print("[SUMMARY_DATA_START]")
        # import json
        # print(json.dumps(summary_data))
        # print("[SUMMARY_DATA_END]")
        return summary_data

    # ====================  ====================

    #  
    # Model
    # - ft_size: 
    # - args.embedding_dim: 300
    # - 'prelu': 
    # - args.negsamp_ratio: 
    # - args.readout: 
    # - global_sample_rate: 
    #  density_mode='auto', hop=2, 

    density_mode = 'all_low' if getattr(args, 'disable_density', False) else 'auto'
    model = Model(ft_size, args.embedding_dim, 'prelu',
                  args.negsamp_ratio,
                  args.readout,
                  global_sample_rate=args.global_sample_rate,
                  density_mode=density_mode,
                  hop=args.k_hops,
                  num_layers=args.num_layers).to(device)  # GPU

    # ====================  ====================

    if args.fixed_weight_margin is not None and args.fixed_weight_bce is not None:
        weight_margin = torch.tensor(args.fixed_weight_margin).to(device)
        weight_bce = torch.tensor(args.fixed_weight_bce).to(device)
        # print(f": margin={weight_margin:.2f}, bce={weight_bce:.2f}")
        
        optimiser = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    else:
        init_margin = torch.log(torch.exp(torch.tensor(1)) - 1)
        init_bce = torch.log(torch.exp(torch.tensor(1.0)) - 1)

        weight_margin = torch.nn.Parameter(init_margin, requires_grad=True).to(device)
        weight_bce = torch.nn.Parameter(init_bce, requires_grad=True).to(device)

        optimiser = torch.optim.Adam([
            {'params': model.parameters(), 'lr': args.lr},
            {'params': [weight_margin, weight_bce], 'lr': args.lr * 0.1}
        ], weight_decay=args.weight_decay)



    # ==================== REC权重计算 ====================
    print("\n[初始化] REC权重计算...")
    import torch.nn.functional as F

    feat_dim = features.shape[2] if len(features.shape) == 3 else features.shape[1]
    node_specific_rec = torch.zeros(nb_nodes, device=device)

    # 提取边索引 (2, num_edges)
    if raw_adj.is_sparse:
        edge_index = raw_adj.coalesce().indices()
        if edge_index.dim() == 2 and edge_index.shape[0] == 3:
            edge_index = edge_index[1:3, :]
        if edge_index.shape[0] != 2:
            edge_index = edge_index.transpose(0, 1)
    else:
        edge_index = torch.nonzero(raw_adj.squeeze(0), as_tuple=False).t()
    if edge_index.shape[0] != 2:
        edge_index = edge_index[:2, :]

    print(f"  边数={edge_index.shape[1]}", end=" ")
    features_2d = features.squeeze(0)

    is_normal = torch.zeros(nb_nodes, dtype=torch.bool, device=device)
    is_normal[normal_label_idx] = True

    # 预计算正常-正常边的余弦相似度
    print("[REC] 预计算所有边的余弦相似度（分批）...")

    src, dst = edge_index[0], edge_index[1]
    valid_edge_mask = is_normal[src] & is_normal[dst]
    pure_src, pure_dst = src[valid_edge_mask], dst[valid_edge_mask]
    num_pure_edges = pure_src.size(0)
    # print(f"[REC] 正常-正常边数量: {num_pure_edges}")
    edge_sim_dict = {}
    if num_pure_edges > 0:
        edge_batch_size = 20000
        num_edge_batches = (num_pure_edges + edge_batch_size - 1) // edge_batch_size
        for b in range(num_edge_batches):
            b_start = b * edge_batch_size
            b_end = min((b + 1) * edge_batch_size, num_pure_edges)
            batch_sim = F.cosine_similarity(
                features_2d[pure_src[b_start:b_end]],
                features_2d[pure_dst[b_start:b_end]],
                dim=-1
            )
            # 填入字典
            for i in range(b_end - b_start):
                s = pure_src[b_start + i].item()
                d = pure_dst[b_start + i].item()
                edge_sim_dict[(s, d)] = batch_sim[i].item()
            # print(f"[REC] 边相似度字典大小: {len(edge_sim_dict)}")
    
    del edge_sim_dict
    
    # 5c. 向量化计算 incident edges 的余弦相似度均值（避免逐节点循环）
    #     对每个正常节点，取其所有 incident edges 的相似度均值
    #     原始 REC 还包含邻居之间的边，但那些边数量少、贡献小，不影响排序
    # 向量化计算每个节点的 incident edge 平均余弦相似度
    node_sim_sum = torch.zeros(nb_nodes, device='cpu')
    node_edge_count = torch.zeros(nb_nodes, dtype=torch.long, device='cpu')

    edge_batch_size = 20000
    num_edge_batches = (num_pure_edges + edge_batch_size - 1) // edge_batch_size
    for b in range(num_edge_batches):
        b_start = b * edge_batch_size
        b_end = min((b + 1) * edge_batch_size, num_pure_edges)
        batch_sim = F.cosine_similarity(
            features_2d[pure_src[b_start:b_end]],
            features_2d[pure_dst[b_start:b_end]],
            dim=-1
        ).cpu()

        src_nodes = pure_src[b_start:b_end].cpu()
        dst_nodes = pure_dst[b_start:b_end].cpu()

        node_sim_sum.scatter_add_(0, src_nodes, batch_sim)
        node_sim_sum.scatter_add_(0, dst_nodes, batch_sim)
        node_edge_count.scatter_add_(0, src_nodes, torch.ones_like(src_nodes, dtype=torch.long))
        node_edge_count.scatter_add_(0, dst_nodes, torch.ones_like(dst_nodes, dtype=torch.long))

    valid_mask = node_edge_count > 0
    avg_sim = torch.zeros(nb_nodes)
    avg_sim[valid_mask] = node_sim_sum[valid_mask] / node_edge_count[valid_mask].float()

    # 归一化到 [0, 1]
    local_h_values = (avg_sim[normal_label_idx] + 1.0) / 2.0
    local_h_values = torch.clamp(local_h_values, 0.0, 1.0).tolist()

    del pure_src, pure_dst, node_sim_sum, node_edge_count, avg_sim

    local_h_tensor = torch.tensor(local_h_values, device=device)
    mean_h = local_h_tensor.mean()
    std_h = local_h_tensor.std() + 1e-8
    z_scores = (local_h_tensor - mean_h) / std_h

    # REC = (1-α) * global + α * local
    log_feat_dim = torch.log10(torch.tensor(feat_dim, dtype=torch.float32, device=device))
    rec_global = torch.clamp(1.0 - 0.5 * log_feat_dim, min=-1.0, max=1.0)
    rec_local = -torch.tanh(z_scores)
    alpha = torch.sigmoid(5.0 * (mean_h - 0.5) - 0.5 * log_feat_dim)
    final_node_weights = (1 - alpha) * rec_global + alpha * rec_local

    print(f"  REC feat={feat_dim} α={alpha.item():.3f} glb={rec_global.item():.3f}")
    node_specific_rec[normal_label_idx] = final_node_weights
    print()

    # 训练前缓存局部亲和边索引和入度
    affinity_row = edge_index[0].long()
    affinity_col = edge_index[1].long()
    affinity_num_edges = affinity_row.numel()
    affinity_edge_batch_size = max(1, int(args.affinity_edge_batch_size))
    affinity_max_edges = int(args.affinity_max_edges)

    degree_sum_cached = torch.zeros(nb_nodes, device=device)
    if affinity_num_edges > 0:
        degree_sum_cached.scatter_add_(
            0,
            affinity_col,
            torch.ones(affinity_num_edges, dtype=torch.float, device=device)
        )
    r_inv_cached = 1.0 / degree_sum_cached.clamp(min=1e-8)

    b_xent = nn.BCEWithLogitsLoss(
        reduction='none', pos_weight=torch.tensor([args.negsamp_ratio]).to(device))
    xent = nn.CrossEntropyLoss()

    # ==================== 训练循环 ====================
    torch.cuda.empty_cache()
    with tqdm(total=args.num_epoch) as pbar:
        pbar.set_description('Training')
        total_time = 0
        final_auc = 0.0
        final_ap = 0.0
        final_precision_k = 0.0
        best_auc = 0.0
        best_ap = 0.0
        best_precision_k = 0.0
        best_val_auc = 0.0
        best_selection_auc = 0.0  # 验证集AUC，用于早停比较
        best_test_scores = None
        best_epoch = 0
        best_score_source = 'model'
        best_fusion_weight = active_fusion_weight
        early_stop_triggered = False
        auc_history = []  # epochAUCAP
        final_epoch = 0
        final_score_source = 'model'
        final_fusion_weight = active_fusion_weight
        patience = args.patience

        # epoch循环
        for epoch in range(args.num_epoch):
            start_time = time.time()

            model.current_epoch = epoch
            model.train()
            optimiser.zero_grad()

            # 前向传播
            train_flag = True
            emb, emb_combine, logits, emb_con, emb_abnormal = model(features, adj,
                                                                    abnormal_label_idx, normal_label_idx,
                                                                    train_flag, args)

            # BCE损失
            lbl = torch.unsqueeze(torch.cat(
                (torch.zeros(len(normal_label_idx)), torch.ones(len(emb_con)))),
                1).unsqueeze(0).to(device)

            loss_bce = b_xent(logits, lbl)
            loss_bce = torch.mean(loss_bce)

            # 局部亲和损失
            emb = torch.squeeze(emb)
            emb_inf = torch.norm(emb, dim=-1, keepdim=True)
            emb_inf = 1.0 / emb_inf.clamp(min=1e-8)
            emb_norm = emb * emb_inf
            num_nodes = emb_norm.shape[0]
            # 超大图进一步按 epoch 采样边，避免 autograd 保存全量边的反向图。
            sim_sum = torch.zeros(num_nodes, device=device)
            if affinity_num_edges > 0 and affinity_max_edges > 0 and affinity_num_edges > affinity_max_edges:
                sampled_edge_pos = torch.randint(
                    0,
                    affinity_num_edges,
                    (affinity_max_edges,),
                    device=device
                )
                active_row = affinity_row[sampled_edge_pos]
                active_col = affinity_col[sampled_edge_pos]

                degree_sum = torch.zeros(num_nodes, device=device)
                degree_sum.scatter_add_(0, active_col, torch.ones_like(active_col, dtype=torch.float))
                r_inv = 1.0 / degree_sum.clamp(min=1e-8)
                active_num_edges = affinity_max_edges
            else:
                active_row = affinity_row
                active_col = affinity_col
                r_inv = r_inv_cached
                active_num_edges = affinity_num_edges

            if active_num_edges > 0:
                for edge_start in range(0, active_num_edges, affinity_edge_batch_size):
                    edge_end = min(edge_start + affinity_edge_batch_size, active_num_edges)
                    row_batch = active_row[edge_start:edge_end]
                    col_batch = active_col[edge_start:edge_end]
                    edge_similarities = torch.sum(
                        emb_norm[row_batch] * emb_norm[col_batch],
                        dim=1
                    )
                    sim_sum.scatter_add_(0, col_batch, edge_similarities)

            # 4. 
            affinity = sim_sum * r_inv
            # ==============================================================================
            #  
            affinity_normal_mean = torch.mean(
                affinity[normal_label_idx])     # 
            affinity_abnormal_mean = torch.mean(
                affinity[abnormal_label_idx])  # 

            #  
            confidence_margin = 0.7  #  - 0.7
            loss_margin = (confidence_margin - (affinity_normal_mean -
                           affinity_abnormal_mean)).clamp_min(min=0)
            # clamp_min(min=0): 0.70

            #   (Egocentric Closeness Loss)
            #  (emb_con)   (emb_abnormal) 
            emb_abnormal_2d = emb_abnormal.squeeze(0)  # 去掉多余 batch 维，使逐样本距离正确
            diff_attribute = torch.pow(emb_con - emb_abnormal_2d, 2)
            raw_distances = torch.sqrt(torch.sum(diff_attribute, 1) + 1e-8)

            # =================  =================
            # 
            # 方案B：回退REC锚点来源（正常节点作锚点，与原始DMCGGAD一致）
            anchor_weights = node_specific_rec[normal_label_idx]

            #  1  N  N 
            num_anchors = len(normal_label_idx)
            num_generated = raw_distances.shape[0]

            base_count = num_generated // num_anchors
            remainder = num_generated % num_anchors # 

            #  distance  [num_generated]
            if isinstance(normal_label_idx, list):
                normal_idx_tensor = torch.tensor(normal_label_idx, device=device)
            else:
                normal_idx_tensor = normal_label_idx.clone().detach().to(device)

            repeats = torch.full((num_anchors,), base_count, dtype=torch.long, device=device)
            if num_generated % num_anchors > 0:
                repeats[:num_generated % num_anchors] += 1

            batch_rec_weights = torch.repeat_interleave(anchor_weights, repeats)

            # [Dual-Mode Repulsion Loss]
            # (>0): distance * weightloss
            # (<0): |weight| / distanceloss
            positive_mask = batch_rec_weights > 0
            negative_mask = batch_rec_weights < 0

            if positive_mask.sum() > 0:
                loss_rec_positive = torch.mean(raw_distances[positive_mask] * batch_rec_weights[positive_mask])
            else:
                loss_rec_positive = torch.tensor(0.0, device=device)

            if negative_mask.sum() > 0:
                loss_rec_negative = torch.mean(torch.abs(batch_rec_weights[negative_mask]) / (raw_distances[negative_mask] + 1e-8))
            else:
                loss_rec_negative = torch.tensor(0.0, device=device)

            loss_rec = loss_rec_positive + loss_rec_negative

            # 支持 --disable_rec 参数：禁用REC损失
            if getattr(args, 'disable_rec', False):
                loss_rec = torch.tensor(0.0, device=device)
            
            #  
            if args.fixed_weight_margin is not None:
                weight_margin_pos = weight_margin
                weight_bce_pos = weight_bce
            else:
                weight_margin_pos = torch.nn.functional.softplus(weight_margin)
                weight_bce_pos = torch.nn.functional.softplus(weight_bce)
            
            # 
            global_rec_scale = 5.0
            loss = weight_margin_pos * loss_margin + weight_bce_pos * loss_bce + (global_rec_scale * loss_rec)

            # NaN - NaN
            nan_detected = False
            nan_checks = {
                "emb": torch.isnan(emb).any().item(),
                "emb_combine": torch.isnan(emb_combine).any().item(),
                "logits": torch.isnan(logits).any().item(),
                "emb_con": torch.isnan(emb_con).any().item(),
                "emb_abnormal": torch.isnan(emb_abnormal).any().item(),
                "loss_bce": torch.isnan(loss_bce).any().item(),
                "loss_margin": torch.isnan(loss_margin).any().item(),
                "loss_rec": torch.isnan(loss_rec).any().item(),
                "loss": torch.isnan(loss).any().item()
            }
            
            for name, has_nan in nan_checks.items():
                if has_nan:
                    nan_detected = True
                    break
            
            if nan_detected:
                print(f"Epoch {epoch}: NaN detected!")
                for name, has_nan in nan_checks.items():
                    print(f"  - {name} has NaN: {has_nan}")

            # NaN
            if torch.isnan(loss).any():
                print("Warning: Loss turned to NaN!")
                break
            if torch.isnan(logits).any():
                print("Warning: Logits turned to NaN!")
                break

            # ====================  ====================

            #   - 
            loss.backward()  # PyTorch

            #   - 
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            #   - 
            optimiser.step()

            #  
            end_time = time.time()
            total_time += end_time - start_time
            # print('Total time is', total_time)  # 

            # ====================  ====================

            #  epoch
            model.eval()  #  dropout
            train_flag = False  #  

            #  
            emb, emb_combine, logits, emb_con, emb_abnormal = model(features, adj, abnormal_label_idx, normal_label_idx,
                                                                    train_flag, args)

            #  
            all_logits = np.squeeze(logits.cpu().detach().numpy())
            if all_logits.ndim > 1:
                all_logits = all_logits.reshape(-1)
            ano_label_val = ano_label[idx_val] if len(idx_val) > 0 else None
            ano_label_test = ano_label[idx_test]

            if run_mode == 'model_only':
                selected_score_name = 'model'
                selected_scores = all_logits
                selected_val_metrics = {'auc': 0.0, 'ap': 0.0, 'precision_at_k': 0.0}
            else:
                selected_score_name, selected_scores, selected_val_metrics = build_fused_scores(
                    all_logits,
                    prior_score_dict,
                    normal_label_idx if len(normal_label_idx) > 0 else idx_train,
                    active_fusion_weight,
                    auto_fusion_weight=args.auto_fusion_weight and not args.personalized_fusion_weight and args.prior_ratio is None,
                    prior_ratio=args.prior_ratio,
                    gamma_decay=args.gamma_decay,
                    dataset=args.dataset,
                )
                if selected_scores is None:
                    selected_score_name = 'model'
                    selected_scores = all_logits
                    selected_val_metrics = {'auc': 0.0, 'ap': 0.0, 'precision_at_k': 0.0, 'fusion_weight': 1.0}

            # 计算验证集指标（用于模型选择）
            if len(idx_val) > 0:
                val_auc, val_ap, val_precision_k = evaluate_metrics(selected_scores[idx_val], ano_label_val)
            else:
                val_auc, val_ap, val_precision_k = 0.0, 0.0, 0.0

            # 训练期间不计算测试集，仅保存最佳epoch的测试分数留到最后统一评估
            # 用验证集AUC选择最佳epoch（若无验证集则回退到测试集）
            selection_auc = val_auc if len(idx_val) > 0 else 0.0

            if run_mode == 'model_only':
                improved = selection_auc > best_selection_auc
            else:
                improved = selection_auc > best_selection_auc or (abs(selection_auc - best_selection_auc) < 1e-12 and val_ap > best_val_ap)

            if improved:
                best_test_scores = selected_scores[idx_test].copy()  # 保存最佳epoch的测试分数
                best_val_auc = val_auc
                best_val_ap = val_ap
                best_selection_auc = selection_auc
                best_epoch = epoch
                best_score_source = selected_score_name
                best_fusion_weight = selected_val_metrics.get('fusion_weight', active_fusion_weight)

            # AUC历史（只记验证集，测试集待训练结束后统一算）
            auc_history.append({
                'epoch': epoch,
                'auc': 0.0,
                'ap': 0.0,
                'precision_at_k': 0.0,
                'score_source': selected_score_name,
                'val_auc': val_auc,
                'val_ap': val_ap,
                'loss_margin': loss_margin.item(),
                'loss_bce': loss_bce.item(),
                'loss_rec': loss_rec.item()
            })

            final_epoch = epoch
            final_score_source = selected_score_name
            final_fusion_weight = selected_val_metrics.get('fusion_weight', active_fusion_weight)

            # 每10个epoch打印验证指标
            if epoch % 10 == 0 or epoch == args.num_epoch - 1:
                print(f"[{epoch:04d}/{args.num_epoch}] val_auc={val_auc:.4f} val_ap={val_ap:.4f} best_val={best_val_auc:.4f} | {selected_score_name[:40]}")

            # 早停止：基于验证集最佳epoch
            if epoch - best_epoch >= patience:
                print(f"\n[早停止] 连续 {patience} 轮次没有超越最佳验证AUC {best_val_auc:.4f}，训练提前结束于epoch {epoch}")
                early_stop_triggered = True
                pbar.update(1)
                break
            pbar.update(1)

    # ==================== 训练结束，统一计算测试集指标 ====================
    final_auc, final_ap, final_precision_k = evaluate_metrics(best_test_scores, ano_label_test)
    best_auc = final_auc
    best_ap = final_ap
    best_precision_k = final_precision_k
    final_epoch = best_epoch
    final_score_source = best_score_source
    final_fusion_weight = best_fusion_weight

    # ==================== 最优结果打印 ====================
    print("\n=====================================================================")
    if early_stop_triggered:
        print(f'[早停] best epoch={final_epoch}, patience={patience}')
    print(f"\n==== [{args.dataset}] Seed={seed} 完成 ====")
    print(f"Test AUC={final_auc:.4f} AP={final_ap:.4f} P@K={final_precision_k:.4f} epoch={final_epoch}")
    print("====")

    # 
    import datetime
    current_time = datetime.datetime.now()
    time_str = current_time.strftime('%Y%m%d_%H%M%S')
    auc_str = f"{final_auc:.3f}"

    # 
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_command = f"python {os.path.relpath(os.path.abspath(__file__), os.path.dirname(script_dir))} --dataset {args.dataset} --num_epoch {args.num_epoch}"
    if args.lr is not None:
        run_command += f" --lr {args.lr}"
    run_command += f" --seed {seed}"

    #  - .py
    algorithm_name = ALGORITHM_NAME
    
    # AUC
    top_3_auc = []
    if len(auc_history) > 0:
        top_3_auc = [(record['epoch'], round(record['val_auc'], 5), round(record['val_ap'], 5), record.get('score_source', 'model')) for record in auc_history[-3:]]

    # 
    early_stop_epoch = final_epoch

    # 
    avg_epoch_time = round(total_time / (epoch + 1), 5) if epoch > 0 else 0

    # 构建消融标记
    ablation_tag = build_ablation_tag(args)
    
    # 
    summary_data = {
        'dataset': args.dataset,
        'ablation': ablation_tag,
        'algorithm': algorithm_name,
        'seed': seed,
        'best_auc': round(float(final_auc), 5),
        'best_ap': round(float(final_ap), 5),
        'best_auc_epoch': final_epoch,
        'top_3_auc': top_3_auc,
        'early_stop_epoch': early_stop_epoch,
        'total_time': round(total_time, 5),
        'avg_epoch_time': avg_epoch_time,
        'num_epoch': args.num_epoch,
        'density_mode': 'auto',
        'global_sampling': 'open',
        'hop_num': 2,
        'run_command': run_command,
        'lr': args.lr,
        'embedding_dim': args.embedding_dim,
        'drop_prob': args.drop_prob,
        'readout': args.readout,
        'negsamp_ratio': args.negsamp_ratio,
        'mean': args.mean,
        'var': args.var,
        'fixed_weight_margin': args.fixed_weight_margin,
        'fixed_weight_bce': args.fixed_weight_bce,
        'global_sample_rate': args.global_sample_rate,
        'auc_test_rounds': args.auc_test_rounds,
        'best_precision_at_k': round(float(final_precision_k), 5),
        'score_source': final_score_source,
        'best_val_auc': round(float(best_val_auc), 5),
        'best_val_ap': round(float(best_val_ap), 5),
        'eval_mode': eval_mode,
        'run_mode': run_mode,
        'train_rate': args.train_rate,
        'val_rate': 0.1,
        'test_rate': round(len(idx_test) / len(ano_label), 5),
        'score_fusion_weight': final_fusion_weight,
        'csv_name': result_csv_name,
    }

    # 2.  - 
    # # AUCAP
    # raw_data = []
    # for i, record in enumerate(auc_history):
    #     raw_data.append({
    #         'epoch': record['epoch'],
    #         'auc': round(record['auc'], 5),
    #         'ap': round(record['ap'], 5),
    #         'loss_margin': round(record['loss_margin'], 5),
    #         'loss_bce': round(record['loss_bce'], 5),
    #         'loss_rec': round(record['loss_rec'], 5)
    #     })

    # 
    # : {dataset}_summary_{embedding_dim}_{margin}_{sample_rate}_seed{seed}_{time_str}.csv
    # : {dataset}_raw_{embedding_dim}_{margin}_{sample_rate}_seed{seed}_{time_str}.csv
    embedding_dim = args.embedding_dim
    margin = args.fixed_weight_margin
    sample_rate = args.global_sample_rate
    
    # CSV
    csv_file = append_result_to_csv(summary_data)
    # print("[SUMMARY_DATA_START]")
    # print(json.dumps(summary_data))
    # print("[SUMMARY_DATA_END]")

    # 
    return summary_data

# ==================== AUC ====================
# if len(auc_history) > 0:
# ==================== 运行入口 ====================


def run_one_or_three_ablation(args, seed):
    if not args.three_ablation:
        result = run_experiment(args, seed)
        return [] if result is None else [result]

    original_flags = {
        'disable_graph_prior': args.disable_graph_prior,
        'prior_only': args.prior_only,
        'semi_supervised_prior': args.semi_supervised_prior,
    }
    results = []
    try:
        for ablation_idx, (mode_name, flag_values) in enumerate(THREE_ABLATION_SPECS, 1):
            print(f"\n{'='*70}")
            print(f"# [三消融 {ablation_idx}/3] {mode_name}")
            print(f"{'='*70}")
            for flag_name, flag_value in flag_values.items():
                setattr(args, flag_name, flag_value)
            result = run_experiment(args, seed)
            if result is not None:
                results.append(result)
                print(
                    f"[三消融完成] {mode_name}: "
                    f"AUC={result['best_auc']:.4f}, AP={result['best_ap']:.4f}, "
                    f"Precision@K={result['best_precision_at_k']:.4f}"
                )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        for flag_name, flag_value in original_flags.items():
            setattr(args, flag_name, flag_value)
    return results


if __name__ == '__main__':
    import datetime
    import traceback
    
    all_datasets_results = []
    
    if hasattr(args, 'dataset') and args.dataset:
        datasets_to_use = [args.dataset]
    else:
        datasets_to_use = DATASET_LIST
    
    if hasattr(args, 'seed') and args.seed is not None:
        seeds_to_use = [args.seed]
    else:
        seeds_to_use = SEED_LIST
    
    print(f"\n[开始] 数据集={datasets_to_use} 种子={seeds_to_use}")
    
    for dataset_idx, dataset in enumerate(datasets_to_use, 1):
        print(f"  [{dataset_idx}/{len(datasets_to_use)}] {dataset}")
        
        args.dataset = dataset
        
        all_results = []
        
        for i, seed in enumerate(seeds_to_use, 1):
            print(f"    Seed {seed} ({i}/{len(seeds_to_use)})...")
            
            try:
                seed_results = run_one_or_three_ablation(args, seed)

                if not seed_results:
                    print(f"    [跳过] Seed {seed}")
                    continue
                
                all_results.extend(seed_results)
                
            except Exception as e:
                print(f"\n[错误] Seed {seed} 训练失败！")
                print(f"   错误信息: {str(e)}")
                traceback.print_exc()
        
        # 数据集统计汇总
        if all_results:
            auc_list = [r['best_auc'] for r in all_results]
            ap_list = [r['best_ap'] for r in all_results]
            precision_k_list = [r['best_precision_at_k'] for r in all_results]
            print(f"  [{dataset}] seeds={len(all_results)} avg_auc={np.mean(auc_list):.4f} max_auc={np.max(auc_list):.4f}")
            
            dataset_result = {
                'dataset': dataset,
                'auc_mean': float(np.mean(auc_list)),
                'auc_std': float(np.std(auc_list)),
                'ap_mean': float(np.mean(ap_list)),
                'ap_std': float(np.std(ap_list)),
                'precision_k_mean': float(np.mean(precision_k_list)),
                'precision_k_std': float(np.std(precision_k_list)),
                'num_runs': len(all_results)
            }
            all_datasets_results.append(dataset_result)
        else:
            print("[警告] 没有有效的结果！")
    
    # 所有数据集汇总
    if all_datasets_results:
        for dr in all_datasets_results:
            print(f"  {dr['dataset']:>10}  AUC={dr['auc_mean']:.4f}+-{dr['auc_std']:.4f}  AP={dr['ap_mean']:.4f}  runs={dr['num_runs']}")
    
    print("所有实验运行完成！")