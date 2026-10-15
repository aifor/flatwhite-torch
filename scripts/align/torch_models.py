# -*- coding: utf-8 -*-
"""torch 侧对齐模型构建。"""
from __future__ import annotations

import common  # noqa: F401


def build_torch_deepfm():
    from flatwhite_torch.models.rank.deepfm import DeepFM
    schema = common.make_torch_schema()
    cfg = common.make_torch_config()
    return DeepFM(schema, cfg).eval(), schema, cfg


def build_torch_dcn():
    from flatwhite_torch.models.rank.dcn import DCN
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"cross_num": 2, "cross_parameterization": "vector"})
    return DCN(schema, cfg).eval(), schema, cfg


def build_torch_xdeepfm():
    from flatwhite_torch.models.rank.xdeepfm import xDeepFM
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"cin_layer_size": [8, 8], "cin_split_half": True,
         "cin_activation": "swish"})
    return xDeepFM(schema, cfg).eval(), schema, cfg


def build_torch_dssm():
    """torch 侧 DSSM（user/item 特征名与 TF 侧一致）。"""
    import torch
    from flatwhite_torch.features.schema import (
        FeatureSchema, FeatureSpec, FeatureType, LabelSpec, ValueType)
    from flatwhite_torch.models.dssm import DSSM
    specs = [
        FeatureSpec(name="u_f1", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=41),
        FeatureSpec(name="u_d1", feature_type=FeatureType.DENSE,
                    value_type=ValueType.FLOAT32),
        FeatureSpec(name="i_f1", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=61),
        FeatureSpec(name="i_d1", feature_type=FeatureType.DENSE,
                    value_type=ValueType.FLOAT32),
    ]
    schema = FeatureSchema(features=specs, label=LabelSpec(name="label"))
    cfg = {
        "embedding_dim": common.EMB_DIM,
        "user_features": ["u_f1", "u_d1"],
        "item_features": ["i_f1", "i_d1"],
        "user_dnn_hidden_units": [16, 8],
        "item_dnn_hidden_units": [16, 8],
        "dnn_activation": "swish",
        "dnn_dropout": 0.0,
        "dnn_use_bn": False,
        "temperature": 0.05,
        "loss_type": "logistic",
    }
    return DSSM(schema, cfg).eval(), schema, cfg


def build_torch_wdl():
    """torch 侧 WideAndDeep（仅对其 linear 部分做组件级对齐）。"""
    from flatwhite_torch.models.wdl import WideAndDeep
    schema = common.make_torch_schema()
    cfg = common.make_torch_config()
    return WideAndDeep(schema, cfg).eval(), schema, cfg


def build_torch_autoint():
    from flatwhite_torch.models.rank.autoint import AutoInt
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"att_layer_num": 3, "att_embedding_size": 8,
         "att_head_num": 2, "att_res": True})
    return AutoInt(schema, cfg).eval(), schema, cfg


def build_torch_fibinet():
    from flatwhite_torch.models.rank.fibinet import FiBiNET
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"bilinear_type": "interaction", "reduction_ratio": 3})
    return FiBiNET(schema, cfg).eval(), schema, cfg


def build_torch_nfm():
    from flatwhite_torch.models.rank.nfm import NFM
    schema = common.make_torch_schema()
    cfg = common.make_torch_config()
    return NFM(schema, cfg).eval(), schema, cfg


def build_torch_pnn():
    from flatwhite_torch.models.rank.pnn import PNN
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"use_inner": True, "use_outer": True, "kernel_type": "mat"})
    return PNN(schema, cfg).eval(), schema, cfg


def build_torch_afm():
    from flatwhite_torch.models.rank.afm import AFM
    schema = common.make_torch_schema()
    cfg = common.make_torch_config(
        {"use_attention": True, "attention_factor": 8, "afm_dropout": 0.0})
    return AFM(schema, cfg).eval(), schema, cfg


def dssm_torch_batch(np_batch, torch_mod):
    """DSSM 专用 torch batch（u_/i_ 特征名）。"""
    torch = torch_mod
    n = np_batch["u_f1"].shape[0]
    return {
        "sparse:u_f1": torch.from_numpy(np_batch["u_f1"].copy()),
        "sparse:u_f1:len": torch.ones(n, dtype=torch.long),
        "sparse:i_f1": torch.from_numpy(np_batch["i_f1"].copy()),
        "sparse:i_f1:len": torch.ones(n, dtype=torch.long),
        "dense": torch.from_numpy(
            __import__("numpy").concatenate(
                [np_batch["u_d1"], np_batch["i_d1"]], axis=1).copy()),
        "label": torch.zeros(n, 1),
    }


def synthetic_dssm_numpy(seed=common.DATA_SEED, n=common.BATCH):
    import numpy as np
    rng = np.random.RandomState(seed)
    return {
        "u_f1": rng.randint(1, 40, size=(n, 1)).astype("int64"),
        "u_d1": (0.5 + 1.5 * rng.rand(n, 1)).astype("float32"),
        "i_f1": rng.randint(1, 60, size=(n, 1)).astype("int64"),
        "i_d1": (0.5 + 1.5 * rng.rand(n, 1)).astype("float32"),
    }
