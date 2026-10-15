# -*- coding: utf-8 -*-
"""TF 数值对齐工具链的公共基础。

约定（对齐用合成 schema）：
    - 稀疏特征 f1（TF vocabulary_size=50）、f2（vocabulary_size=30），embedding_dim=8
    - 连续特征 d1（dimension=1）
    - TF 侧 embedding 表为 (vocabulary_size+1, dim)；torch 侧 hash_bucket = vocabulary_size+1
    - 测试 id 取值范围 [1, vocabulary_size-1]：避开 0（torch 侧 padding 语义与 TF 不同，
      见对齐报告），也避开 vocabulary_size（TF 侧 re_index 会 clip 到 vocabulary_size-1）
    - 连续特征取值 uniform[0.5, 2.0]：避开 MissValueLayer 的 |x|<1e-10 分支
"""
from __future__ import annotations

import os
import sys

ALIGN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(ALIGN_DIR))
ORIG_TF_DIR = os.path.join(ALIGN_DIR, "orig_tf")

# 确保 torch 侧包可导入
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
# 原库 vendored TF 代码
if ORIG_TF_DIR not in sys.path:
    sys.path.insert(0, ORIG_TF_DIR)

# 确定性：关闭 oneDNN 的算子重排（TF 官方提示其可能引入浮点舍入差异）
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# 对齐用 schema 配置
VOCAB = {"f1": 50, "f2": 30}
EMB_DIM = 8
DNN_HIDDEN = (16, 8)
BATCH = 64
DATA_SEED = 20261015
WEIGHT_SEED = 7
TOL = 1e-5


def make_tf_feature_columns():
    """构造 TF 侧 feature_column 列表（原库 SparseFeat/DenseFeat）。"""
    from tl.deepcxr.feature_column import SparseFeat, DenseFeat
    linear_fcs = [
        SparseFeat("f1", vocabulary_size=VOCAB["f1"], embedding_dim=EMB_DIM),
        SparseFeat("f2", vocabulary_size=VOCAB["f2"], embedding_dim=EMB_DIM),
        DenseFeat("d1", 1),
    ]
    dnn_fcs = [
        SparseFeat("f1", vocabulary_size=VOCAB["f1"], embedding_dim=EMB_DIM),
        SparseFeat("f2", vocabulary_size=VOCAB["f2"], embedding_dim=EMB_DIM),
        DenseFeat("d1", 1),
    ]
    return linear_fcs, dnn_fcs


def make_torch_schema():
    """构造 torch 侧 FeatureSchema（hash_bucket = vocab+1，与 TF 表大小一致）。"""
    from flatwhite_torch.features.schema import (
        FeatureSchema, FeatureSpec, FeatureType, LabelSpec, ValueType,
    )
    specs = [
        FeatureSpec(name="f1", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=VOCAB["f1"] + 1),
        FeatureSpec(name="f2", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=VOCAB["f2"] + 1),
        FeatureSpec(name="d1", feature_type=FeatureType.DENSE,
                    value_type=ValueType.FLOAT32),
    ]
    return FeatureSchema(features=specs, label=LabelSpec(name="label"))


def make_torch_config(extra=None):
    """构造 torch 侧模型 config（与 TF 侧超参对齐）。"""
    cfg = {
        "embedding_dim": EMB_DIM,
        "linear_features": ["f1", "f2", "d1"],
        "dnn_features": ["f1", "f2", "d1"],
        "dnn_hidden_units": list(DNN_HIDDEN),
        "dnn_activation": "swish",  # TF 侧默认 swish，torch 侧默认 relu，此处显式对齐
        "dnn_dropout": 0.0,
        "dnn_use_bn": False,
        "task": "binary",
    }
    if extra:
        cfg.update(extra)
    return cfg


def synthetic_numpy(seed=DATA_SEED, n=BATCH):
    """固定种子生成合成 numpy batch（TF / torch 两侧共用同一份）。"""
    import numpy as np
    rng = np.random.RandomState(seed)
    return {
        "f1": rng.randint(1, VOCAB["f1"], size=(n, 1)).astype("int64"),
        "f2": rng.randint(1, VOCAB["f2"], size=(n, 1)).astype("int64"),
        "d1": (0.5 + 1.5 * rng.rand(n, 1)).astype("float32"),
    }


def to_torch_batch(np_batch, torch_mod):
    """numpy batch -> torch 侧 batch dict（RankModelBase 的 key 约定）。"""
    torch = torch_mod
    n = np_batch["f1"].shape[0]
    return {
        "sparse:f1": torch.from_numpy(np_batch["f1"].copy()),
        "sparse:f1:len": torch.ones(n, dtype=torch.long),
        "sparse:f2": torch.from_numpy(np_batch["f2"].copy()),
        "sparse:f2:len": torch.ones(n, dtype=torch.long),
        "dense": torch.from_numpy(np_batch["d1"].copy()),
        "label": torch.zeros(n, 1),
    }


def compare(a, b, tol=TOL):
    """比较两个 numpy 数组，返回 (max_diff, mean_diff, passed)。"""
    import numpy as np
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    assert a.shape == b.shape, f"形状不一致: {a.shape} vs {b.shape}"
    diff = np.abs(a - b)
    max_d, mean_d = float(diff.max()), float(diff.mean())
    return max_d, mean_d, bool(max_d < tol)
