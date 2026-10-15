# -*- coding: utf-8 -*-
"""TF 变量 -> torch 参数的权重映射。

方法：用同一份随机数生成权重，同时写入 TF 侧（按层名/类型定位）和 torch 侧
（按 named_parameters 定位），保证两边数学上完全一致。映射中的转置/折叠
均有注释说明（TF kernel 为 (in, out)，torch nn.Linear.weight 为 (out, in)；
MissValueLayer 的 w2 需折叠进首层 dense 列；linear 部分 dense 系数需折叠）。

容差：1e-5（float32 累积误差）。
"""
from __future__ import annotations

import numpy as np

import common  # noqa: F401


def _randn(rng, shape, scale=0.5):
    """随机权重。scale=0.5：贴近 glorot 初始化/训练后权重的实际量级，
    避免 std=1.0 的大权重经多层 matmul 把纯浮点舍入误差放大到 1e-5 以上
    （语义对齐已由各组件的 1e-5 断言保证）。"""
    return (rng.randn(*shape) * scale).astype(np.float32)


def _tf_layers_by_type(tf_model, cls_name):
    return [l for l in tf_model.layers if type(l).__name__ == cls_name]


def _tf_layer_by_weight_shape(tf_model, cls_name, shape):
    cands = [l for l in _tf_layers_by_type(tf_model, cls_name)
             if l.get_weights() and tuple(l.get_weights()[0].shape) == tuple(shape)]
    assert len(cands) == 1, f"{cls_name} shape={shape} 找到 {len(cands)} 个"
    return cands[0]


def _set_torch(params, name, arr):
    """params: dict(torch_model.named_parameters())。"""
    assert name in params, f"torch 参数缺失: {name}"
    p = params[name]
    assert tuple(p.shape) == tuple(arr.shape), \
        f"{name}: torch{p.shape} vs 映射{arr.shape}"
    p.data = __import__("torch").from_numpy(np.ascontiguousarray(arr))


def _set_dnn_pair(tf_dnn_layer, torch_dnn, rng):
    """设置一对 DNN（TF 侧 + torch 侧），权重直拷（转置）。

    tf_dnn_layer: TF DNN 层；torch_dnn: torch DNN 模块。
    MissValue 缩放不再折叠进权重，改为直接设 torch 侧 miss 参数。
    """
    torch = __import__("torch")
    linears = [m for m in torch_dnn.net if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 2, f"DNN 应有 2 个 Linear，实际 {len(linears)}"
    # 找到每个 Linear 在 net 中的索引（稳健起见，不假设固定位置）
    lin_idx = [i for i, m in enumerate(torch_dnn.net)
               if isinstance(m, torch.nn.Linear)]
    tf_weights = []
    params = dict(torch_dnn.named_parameters())
    for j, idx in enumerate(lin_idx):
        lin = linears[j]
        in_dim, out_dim = lin.in_features, lin.out_features
        k = _randn(rng, (in_dim, out_dim))
        b = _randn(rng, (out_dim,))
        tf_weights.append((k, b))
        _set_torch(params, f"net.{idx}.weight", k.T.copy())
        _set_torch(params, f"net.{idx}.bias", b)
    # TF 侧：set_weights 顺序为 [k0, k1, b0, b1]
    tf_dnn_layer.set_weights([tf_weights[0][0], tf_weights[1][0],
                              tf_weights[0][1], tf_weights[1][1]])
    return tf_weights


def _set_embeddings(tf_model, torch_model, rng, specs):
    """设置 embedding 表。specs: [(tf_shape, torch_param_name)]。"""
    params = dict(torch_model.named_parameters())
    for tf_shape, torch_name in specs:
        layer = _tf_layer_by_weight_shape(tf_model, "Embedding", tf_shape)
        table = _randn(rng, tf_shape)
        layer.set_weights([table])
        _set_torch(params, torch_name, table)


def _set_linear_part(tf_model, miss_linear, torch_model, rng, sparse_names):
    """设置 linear 部分：dim-1 表直拷；MissValue w2 直设 torch miss 参数。"""
    params = dict(torch_model.named_parameters())
    # 1) dim-1 embedding 表
    for name, vocab in sparse_names:
        layer = _tf_layer_by_weight_shape(tf_model, "Embedding", (vocab + 1, 1))
        table = _randn(rng, (vocab + 1, 1))
        layer.set_weights([table])
        _set_torch(params, f"linear_sparse_emb.{name}.weight", table)
    # 2) MissValueLayer（linear 路径）：w1 置 0（测试数据远离 0，不走该分支），w2 随机
    w1 = np.zeros((1,), dtype=np.float32)
    w2 = _randn(rng, (1, 1))
    miss_linear.set_weights([w1, w2])
    _set_torch(params, "miss_w_linear", w2.reshape(-1).copy())
    # 3) Linear 层 kernel (n_dense, 1)；torch 侧直拷转置（miss 缩放已由 miss_w_linear 承担）
    lin_layer = _tf_layers_by_type(tf_model, "Linear")[0]
    kernel = _randn(rng, (1, 1))  # 对齐配置只有 1 个 dense 特征
    lin_layer.set_weights([kernel])
    _set_torch(params, "linear_dense_w.weight", kernel.T.copy())  # (1,1)
    _set_torch(params, "linear_dense_w.bias", np.zeros((1,), np.float32))


def _set_miss_dnn(miss_dnn_layer, torch_model, rng):
    """设置 dnn 路径 MissValueLayer：TF 侧 + torch 侧 miss_w_dnn 直设。"""
    w1 = np.zeros((1,), dtype=np.float32)
    w2 = _randn(rng, (1, 1))
    miss_dnn_layer.set_weights([w1, w2])
    params = dict(torch_model.named_parameters())
    _set_torch(params, "miss_w_dnn", w2.reshape(-1).copy())


def _set_pred_bias(tf_model, torch_model, rng):
    """PredictionLayer global_bias -> torch pred.bias（设非零随机值，验证链路真实连通）。"""
    params = dict(torch_model.named_parameters())
    layer = _tf_layers_by_type(tf_model, "PredictionLayer")[0]
    gb = _randn(rng, (1,))
    layer.set_weights([gb])
    if "pred.bias" in params:
        _set_torch(params, "pred.bias", gb)


# ------------------------------------------------------------------
def apply_deepfm(tf_model, miss, torch_model, rng):
    V = common.VOCAB
    _set_embeddings(tf_model, torch_model, rng, [
        ((V["f1"] + 1, common.EMB_DIM), "sparse_emb.f1.emb.weight"),
        ((V["f2"] + 1, common.EMB_DIM), "sparse_emb.f2.emb.weight"),
    ])
    _set_linear_part(tf_model, miss["miss_linear"], torch_model, rng,
                     [("f1", V["f1"]), ("f2", V["f2"])])
    _set_miss_dnn(miss["miss_dnn"], torch_model, rng)
    dnn_layer = _tf_layers_by_type(tf_model, "DNN")[0]
    _set_dnn_pair(dnn_layer, torch_model.dnn, rng)
    # dnn_logit: TF Dense(1, use_bias=False)
    dense = _tf_layers_by_type(tf_model, "Dense")[0]
    k = _randn(rng, (common.DNN_HIDDEN[-1], 1))
    dense.set_weights([k])
    _set_torch(dict(torch_model.named_parameters()), "dnn_out.weight", k.T.copy())
    _set_pred_bias(tf_model, torch_model, rng)


def apply_dcn(tf_model, miss, torch_model, rng):
    V = common.VOCAB
    _set_embeddings(tf_model, torch_model, rng, [
        ((V["f1"] + 1, common.EMB_DIM), "sparse_emb.f1.emb.weight"),
        ((V["f2"] + 1, common.EMB_DIM), "sparse_emb.f2.emb.weight"),
    ])
    _set_linear_part(tf_model, miss["miss_linear"], torch_model, rng,
                     [("f1", V["f1"]), ("f2", V["f2"])])
    _set_miss_dnn(miss["miss_dnn"], torch_model, rng)
    dnn_layer = _tf_layers_by_type(tf_model, "DNN")[0]
    _set_dnn_pair(dnn_layer, torch_model.dnn, rng)
    # CrossNet：TF [k0, k1, b0, b1]，kernel (dim,1)，bias (dim,1)
    cross = _tf_layers_by_type(tf_model, "CrossNet")[0]
    dim = 2 * common.EMB_DIM + 1
    tf_w = []
    for _ in range(2):
        tf_w.append(_randn(rng, (dim, 1)))
    for _ in range(2):
        tf_w.append(_randn(rng, (dim, 1)))
    cross.set_weights(tf_w)
    params = dict(torch_model.named_parameters())
    for i in range(2):
        _set_torch(params, f"cross.kernels.{i}", tf_w[i])
        _set_torch(params, f"cross.bias.{i}", tf_w[2 + i].reshape(-1))
    # final：TF Concatenate([cross_out, deep_out]) 后 Dense(1)，kernel (25,1)
    dense = _tf_layers_by_type(tf_model, "Dense")[0]
    k = _randn(rng, (dim + common.DNN_HIDDEN[-1], 1))
    dense.set_weights([k])
    _set_torch(params, "final.weight", k.T.copy())
    _set_pred_bias(tf_model, torch_model, rng)


def apply_xdeepfm(tf_model, miss, torch_model, rng):
    V = common.VOCAB
    _set_embeddings(tf_model, torch_model, rng, [
        ((V["f1"] + 1, common.EMB_DIM), "sparse_emb.f1.emb.weight"),
        ((V["f2"] + 1, common.EMB_DIM), "sparse_emb.f2.emb.weight"),
    ])
    _set_linear_part(tf_model, miss["miss_linear"], torch_model, rng,
                     [("f1", V["f1"]), ("f2", V["f2"])])
    _set_miss_dnn(miss["miss_dnn"], torch_model, rng)
    dnn_layer = _tf_layers_by_type(tf_model, "DNN")[0]
    _set_dnn_pair(dnn_layer, torch_model.dnn, rng)
    # dnn_logit Dense(1, use_bias=False)
    denses = _tf_layers_by_type(tf_model, "Dense")
    d_dnn = [l for l in denses if l.get_weights()[0].shape[0] == common.DNN_HIDDEN[-1]][0]
    k = _randn(rng, (common.DNN_HIDDEN[-1], 1))
    d_dnn.set_weights([k])
    params = dict(torch_model.named_parameters())
    _set_torch(params, "dnn_out.weight", k.T.copy())
    # CIN：TF [f0, b0, f1, b1]，filter (1, in_ch, out_ch)
    cin = _tf_layers_by_type(tf_model, "CIN")[0]
    tf_w = []
    in_chs = [4, 8]  # layer_size=(8,8), split_half: F0*F0=4, (8//2)*F0=8
    for i, (ic, oc) in enumerate(zip(in_chs, [8, 8])):
        f = _randn(rng, (1, ic, oc))
        b = _randn(rng, (oc,))
        tf_w += [f, b]
        _set_torch(params, f"cin.convs.{i}.weight",
                   np.transpose(f, (2, 1, 0)).copy())  # -> (oc, ic, 1)
        _set_torch(params, f"cin.convs.{i}.bias", b)
    cin.set_weights(tf_w)
    # exFM_logit：Dense(1) 有 bias，kernel (12,1)
    d_cin = [l for l in denses if l.get_weights()[0].shape[0] == 12][0]
    kc = _randn(rng, (12, 1))
    bc = _randn(rng, (1,))
    d_cin.set_weights([kc, bc])
    _set_torch(params, "cin_out.weight", kc.T.copy())
    _set_torch(params, "cin_out.bias", bc)
    _set_pred_bias(tf_model, torch_model, rng)


def apply_dssm(tf_sub_info, torch_model, rng):
    """tf_sub_info: (tf_model, miss_user, miss_item)。"""
    tf_model, miss_user, miss_item = tf_sub_info
    params = dict(torch_model.named_parameters())
    # embedding 表
    for tf_shape, torch_name in [((41, common.EMB_DIM), "user_emb.u_f1.emb.weight"),
                                 ((61, common.EMB_DIM), "item_emb.i_f1.emb.weight")]:
        layer = _tf_layer_by_weight_shape(tf_model, "Embedding", tf_shape)
        table = _randn(rng, tf_shape)
        layer.set_weights([table])
        _set_torch(params, torch_name, table)
    # MissValueLayer：TF 侧 + torch 侧 miss 参数直设
    w2_u = _randn(rng, (1, 1))
    w2_i = _randn(rng, (1, 1))
    miss_user.set_weights([np.zeros((1,), np.float32), w2_u])
    miss_item.set_weights([np.zeros((1,), np.float32), w2_i])
    _set_torch(params, "miss_w_user", w2_u.reshape(-1).copy())
    _set_torch(params, "miss_w_item", w2_i.reshape(-1).copy())
    # 两个 DNN：按 kernel 首层输入维度区分 user/item（都是 (9,16)，用创建顺序）
    dnn_layers = _tf_layers_by_type(tf_model, "DNN")
    assert len(dnn_layers) == 2
    # user tower 先建（dssm.py 顺序）
    _set_dnn_pair(dnn_layers[0], torch_model.user_dnn, rng)
    _set_dnn_pair(dnn_layers[1], torch_model.item_dnn, rng)


def apply_wdl_linear(tf_model, miss_linear, torch_model, rng):
    """wdl 组件级对齐：torch WideAndDeep._linear_part vs TF get_linear_logit。"""
    V = common.VOCAB
    _set_linear_part(tf_model, miss_linear, torch_model, rng,
                     [("f1", V["f1"]), ("f2", V["f2"])])
