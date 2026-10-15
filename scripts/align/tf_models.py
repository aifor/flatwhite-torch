# -*- coding: utf-8 -*-
"""TF 侧参照模型构建（直接调用原库 vendored 代码）。

参照方式说明（诚实记录）：
    - deepfm / dcn / xdeepfm / wdl-linear：调用原库模型函数
      （tl.deepcxr.models.deepfm.DeepFM 等），100% 原代码，仅做了
      TF 2.21/Keras 3 兼容补丁（见 orig_tf/README_补丁说明.md）。
    - dssm：调用原库 tl.deepmatch.models.dssm.DSSM（loss_type='logistic'）；
      另构建 user_vector / item_vector 子模型用于逐样本打分比对
      （原 inner_product 是全 batch 求和，疑似原库 bug，见对齐报告）。
    - wdl：torch 侧 WideAndDeep 是 WDLV2 变体（logit 域 region gate），
      与原 tl/deepcxr WDL 及 modular wdl_v2 均不完全同构；此处仅对齐其
      linear 部分（调用原库 get_linear_logit），DNN 部分与 deepfm 共用已对齐。

MissValueLayer 路径判定：
    每个模型恰有两个 MissValueLayer（dense 特征 d1 在 linear 路径和 dnn 路径
    各一个）。通过补丁 MissValueLayer.__init__ 记录创建顺序来判定：
    rank 模型 linear 路径先建（get_linear_logit 先于 input_from_feature_columns 调用），
    dssm 则是 user tower 先建。返回 (linear_or_user_layer, dnn_or_item_layer)。
"""
from __future__ import annotations

import common  # noqa: F401  (初始化 sys.path / 环境变量)


def _track_miss_value_layers():
    """补丁 MissValueLayer.__init__，记录创建顺序。返回 (恢复函数, 记录列表)。"""
    import tl.deepcxr.layers.core as core
    orig_init = core.MissValueLayer.__init__
    created = []

    def patched_init(self, *a, **k):
        created.append(self)
        return orig_init(self, *a, **k)

    core.MissValueLayer.__init__ = patched_init

    def restore():
        core.MissValueLayer.__init__ = orig_init

    return restore, created


def _miss_layers_for_model(tf_model, created, n_expected=2):
    """取本次建模创建的 MissValueLayer（created 是本次调用的记录列表）。"""
    assert len(created) == n_expected, \
        f"期望 {n_expected} 个 MissValueLayer，实际 {len(created)}"
    return list(created)


def build_tf_deepfm():
    from tl.deepcxr.models.deepfm import DeepFM
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = DeepFM(linear_fcs, dnn_fcs,
                       dnn_hidden_units=common.DNN_HIDDEN,
                       dnn_activation="swish", dnn_dropout=0,
                       dnn_use_bn=False, task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_dcn():
    from tl.deepcxr.models.dcn import DCN
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = DCN(linear_fcs, dnn_fcs, cross_num=2,
                    cross_parameterization="vector",
                    dnn_hidden_units=common.DNN_HIDDEN,
                    dnn_activation="swish", dnn_dropout=0,
                    dnn_use_bn=False, task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_xdeepfm():
    from tl.deepcxr.models.xdeepfm import xDeepFM
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = xDeepFM(linear_fcs, dnn_fcs,
                        dnn_hidden_units=common.DNN_HIDDEN,
                        cin_layer_size=(8, 8), cin_split_half=True,
                        cin_activation="swish",
                        dnn_activation="swish", dnn_dropout=0,
                        dnn_use_bn=False, task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_dssm():
    """返回 (完整模型, 子模型(user_vec, item_vec), 路径信息)。"""
    from tl.deepcxr.feature_column import SparseFeat, DenseFeat
    from tl.deepmatch.models.dssm import DSSM
    restore, created = _track_miss_value_layers()
    try:
        u_fcs = [SparseFeat("u_f1", vocabulary_size=40,
                            embedding_dim=common.EMB_DIM),
                 DenseFeat("u_d1", 1)]
        i_fcs = [SparseFeat("i_f1", vocabulary_size=60,
                            embedding_dim=common.EMB_DIM),
                 DenseFeat("i_d1", 1)]
        model = DSSM(u_fcs, i_fcs,
                     user_dnn_hidden_units=(16, 8),
                     item_dnn_hidden_units=(16, 8),
                     dnn_activation="swish", dnn_use_bn=False,
                     dnn_dropout=0, loss_type="logistic",
                     temperature=0.05, seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    import tensorflow.keras as keras
    sub = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer("user_vector").output,
                 model.get_layer("item_vector").output])
    return model, sub, {"miss_user": miss[0], "miss_item": miss[1]}


def build_tf_linear_only():
    """仅 linear 部分的 TF 参照（给 wdl 组件级对齐用）：get_linear_logit。"""
    import tensorflow as tf
    import tensorflow.keras as keras
    from tl.deepcxr.feature_column import (
        SparseFeat, DenseFeat, build_input_features, get_linear_logit)
    linear_fcs = [
        SparseFeat("f1", vocabulary_size=common.VOCAB["f1"],
                   embedding_dim=common.EMB_DIM),
        SparseFeat("f2", vocabulary_size=common.VOCAB["f2"],
                   embedding_dim=common.EMB_DIM),
        DenseFeat("d1", 1),
    ]
    restore, created = _track_miss_value_layers()
    try:
        features, inputs_list = build_input_features(linear_fcs)
        logit = get_linear_logit(features, linear_fcs, seed=7,
                                 prefix="linear", l2_reg=0.00001)
        model = keras.Model(inputs=inputs_list, outputs=logit)
    finally:
        restore()
    miss = _miss_layers_for_model(model, created, n_expected=1)
    return model, {"miss_linear": miss[0]}


def build_tf_autoint():
    from tl.deepcxr.models.autoint import AutoInt
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = AutoInt(linear_fcs, dnn_fcs,
                        att_layer_num=3, att_embedding_size=8, att_head_num=2,
                        att_res=True,
                        dnn_hidden_units=common.DNN_HIDDEN,
                        dnn_activation="swish", dnn_dropout=0,
                        dnn_use_bn=False, task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_fibinet():
    from tl.deepcxr.models.fibinet import FiBiNET
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = FiBiNET(linear_fcs, dnn_fcs,
                        bilinear_type="interaction", reduction_ratio=3,
                        dnn_hidden_units=common.DNN_HIDDEN,
                        dnn_activation="swish", dnn_dropout=0,
                        task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_nfm():
    from tl.deepcxr.models.nfm import NFM
    linear_fcs, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = NFM(linear_fcs, dnn_fcs,
                    dnn_hidden_units=common.DNN_HIDDEN,
                    bi_dropout=0, dnn_dropout=0,
                    dnn_activation="swish", task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created)
    return model, {"miss_linear": miss[0], "miss_dnn": miss[1]}


def build_tf_pnn():
    """PNN 无 linear 部分：只有 dnn 路径的 1 个 MissValueLayer。"""
    from tl.deepcxr.models.pnn import PNN
    _, dnn_fcs = common.make_tf_feature_columns()
    restore, created = _track_miss_value_layers()
    try:
        model = PNN(dnn_fcs,
                    dnn_hidden_units=common.DNN_HIDDEN,
                    dnn_dropout=0, dnn_activation="swish",
                    use_inner=True, use_outter=True, kernel_type="mat",
                    task="binary", seed=7)["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created, n_expected=1)
    return model, {"miss_dnn": miss[0]}


def build_tf_afm():
    """AFM：dnn_feature_columns 只含稀疏特征（原实现 support_dense=False，
    含 DenseFeat 会抛 ValueError）；input_from_feature_columns 先于
    get_linear_logit 调用，故唯一的 MissValueLayer 是 linear 路径的。"""
    from tl.deepcxr.feature_column import SparseFeat
    from tl.deepcxr.models.afm import AFM
    linear_fcs, _ = common.make_tf_feature_columns()
    dnn_fcs = [
        SparseFeat("f1", vocabulary_size=common.VOCAB["f1"],
                   embedding_dim=common.EMB_DIM),
        SparseFeat("f2", vocabulary_size=common.VOCAB["f2"],
                   embedding_dim=common.EMB_DIM),
    ]
    restore, created = _track_miss_value_layers()
    try:
        model = AFM(linear_fcs, dnn_fcs, attention_factor=8, afm_dropout=0,
                    seed=7, task="binary")["model"]
    finally:
        restore()
    miss = _miss_layers_for_model(model, created, n_expected=1)
    return model, {"miss_linear": miss[0]}
    """仅 linear 部分的 TF 参照（给 wdl 组件级对齐用）：get_linear_logit。"""
    import tensorflow as tf
    import tensorflow.keras as keras
    from tl.deepcxr.feature_column import (
        SparseFeat, DenseFeat, build_input_features, get_linear_logit)
    linear_fcs = [
        SparseFeat("f1", vocabulary_size=common.VOCAB["f1"],
                   embedding_dim=common.EMB_DIM),
        SparseFeat("f2", vocabulary_size=common.VOCAB["f2"],
                   embedding_dim=common.EMB_DIM),
        DenseFeat("d1", 1),
    ]
    restore, created = _track_miss_value_layers()
    try:
        features, inputs_list = build_input_features(linear_fcs)
        logit = get_linear_logit(features, linear_fcs, seed=7,
                                 prefix="linear", l2_reg=0.00001)
        model = keras.Model(inputs=inputs_list, outputs=logit)
    finally:
        restore()
    miss = _miss_layers_for_model(model, created, n_expected=1)
    return model, {"miss_linear": miss[0]}
