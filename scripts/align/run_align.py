# -*- coding: utf-8 -*-
"""TF 数值对齐主驱动（单进程）。

流程（每个模型）：
    1. 构建 TF 参照模型（原库 vendored 代码）与 torch 模型；
    2. 同一份随机权重写入两侧（weight_map.apply_*）；
    3. 同一份合成 numpy batch 前向（training=False / eval）；
    4. 比较 logit（max/mean diff），容差 1e-5；
    5. 结果落盘为 JSON，汇总打印。

运行（需 tf-venv，同时装有 TF 2.21 与 torch）：
    cd scripts/align && ~/workspace/tf-venv/bin/python run_align.py [模型名...]
    模型名：deepfm dcn xdeepfm dssm wdl autoint fibinet nfm pnn afm ；缺省跑全部。
"""
from __future__ import annotations

import json
import os
import sys

import common  # noqa: F401  (初始化 sys.path / 环境变量)
import numpy as np

ALIGN_DIR = common.ALIGN_DIR
TMP = os.path.join(ALIGN_DIR, "_tmp")
os.makedirs(TMP, exist_ok=True)

ALL_MODELS = ["deepfm", "dcn", "xdeepfm", "dssm", "wdl",
              "autoint", "fibinet", "nfm", "pnn", "afm"]


def _tf_inputs(tf_model, np_batch):
    """按模型输入结构构造输入。注意：Keras 3 Functional 模型若以 OrderedDict
    构建，调用时传普通 dict 会静默错位（实测），必须用 OrderedDict 且顺序一致。"""
    from collections import OrderedDict
    names = []
    for t in tf_model.inputs:
        n = t.name.split(":")[0]
        # 输入层名为特征名（如 'f1'）；Keras 可能加后缀，做宽松匹配
        names.append(n)
    od = OrderedDict()
    for n in names:
        assert n in np_batch, f"输入 {n} 不在 batch 中"
        od[n] = np_batch[n]
    return od


def _cmp(a, b):
    max_d, mean_d, passed = common.compare(a, b)
    return {"max_diff": max_d, "mean_diff": mean_d, "passed": passed,
            "n": int(np.asarray(a).size)}


def align_rank_model(name):
    """deepfm/dcn/xdeepfm：端到端 logit 对齐。"""
    import torch
    import tf_models
    import torch_models
    import weight_map

    builder_tf = {"deepfm": tf_models.build_tf_deepfm,
                  "dcn": tf_models.build_tf_dcn,
                  "xdeepfm": tf_models.build_tf_xdeepfm,
                  "autoint": tf_models.build_tf_autoint,
                  "fibinet": tf_models.build_tf_fibinet,
                  "nfm": tf_models.build_tf_nfm,
                  "pnn": tf_models.build_tf_pnn,
                  "afm": tf_models.build_tf_afm}[name]
    builder_torch = {"deepfm": torch_models.build_torch_deepfm,
                     "dcn": torch_models.build_torch_dcn,
                     "xdeepfm": torch_models.build_torch_xdeepfm,
                     "autoint": torch_models.build_torch_autoint,
                     "fibinet": torch_models.build_torch_fibinet,
                     "nfm": torch_models.build_torch_nfm,
                     "pnn": torch_models.build_torch_pnn,
                     "afm": torch_models.build_torch_afm}[name]
    apply = {"deepfm": weight_map.apply_deepfm,
             "dcn": weight_map.apply_dcn,
             "xdeepfm": weight_map.apply_xdeepfm,
             "autoint": weight_map.apply_autoint,
             "fibinet": weight_map.apply_fibinet,
             "nfm": weight_map.apply_nfm,
             "pnn": weight_map.apply_pnn,
             "afm": weight_map.apply_afm}[name]

    tf_model, miss = builder_tf()
    torch_model, schema, cfg = builder_torch()
    rng = np.random.RandomState(common.WEIGHT_SEED)
    apply(tf_model, miss, torch_model, rng)

    np_batch = common.synthetic_numpy()
    tf_inputs = _tf_inputs(tf_model, np_batch)
    # TF 模型输出为 prob；取 PredictionLayer 的输入为 logit（xdeepfm 有
    # 两个 _Add，直接按类型取会拿到中间的），与 torch 两端都比
    import tensorflow.keras as keras
    pred_layer = [l for l in tf_model.layers
                  if type(l).__name__ == "PredictionLayer"][0]
    tf_logit_model = keras.Model(tf_model.inputs, pred_layer.input)
    tf_logit = tf_logit_model(tf_inputs, training=False).numpy()
    tf_prob = tf_model(tf_inputs, training=False).numpy()

    with torch.no_grad():
        torch_batch = common.to_torch_batch(np_batch, torch)
        out = torch_model(torch_batch)
        torch_logit = out["logit"].numpy()
        torch_prob = out["prob"].numpy()

    results = []
    for label, a, b in [(f"{name}[logit]", tf_logit, torch_logit),
                        (f"{name}[prob]", tf_prob, torch_prob)]:
        r = {"model": label}
        r.update(_cmp(a, b))
        results.append(r)
    return results


def align_dssm():
    """dssm：user_vec/item_vec 经 TF 子模型取出，numpy 逐样本打分后与 torch score 比对。

    注：原库 inner_product 是全 batch 求和（疑似 bug），此处用逐样本语义比对，
    详见对齐报告。
    """
    import torch
    import tf_models
    import torch_models
    import weight_map

    tf_model, tf_sub, miss = tf_models.build_tf_dssm()
    torch_model, schema, cfg = torch_models.build_torch_dssm()
    rng = np.random.RandomState(common.WEIGHT_SEED)
    weight_map.apply_dssm((tf_model, miss["miss_user"], miss["miss_item"]),
                          torch_model, rng)

    np_batch = torch_models.synthetic_dssm_numpy()
    tf_inputs = _tf_inputs(tf_model, np_batch)
    u_vec, i_vec = tf_sub(tf_inputs, training=False)
    u_vec, i_vec = u_vec.numpy(), i_vec.numpy()
    tf_score = (u_vec * i_vec).sum(axis=-1, keepdims=True) / 0.05

    with torch.no_grad():
        torch_batch = torch_models.dssm_torch_batch(np_batch, torch)
        out = torch_model(torch_batch)

    results = []
    for label, a, b in [("dssm[user_vec]", u_vec, out["user_vec"].numpy()),
                        ("dssm[item_vec]", i_vec, out["item_vec"].numpy()),
                        ("dssm[score]", tf_score, out["score"].numpy())]:
        r = {"model": label}
        r.update(_cmp(a, b))
        results.append(r)
    return results


def align_wdl():
    """wdl 组件级对齐：torch WideAndDeep._linear_part vs TF get_linear_logit。

    说明：torch 侧 WideAndDeep 是 WDLV2 变体（logit 域 region gate），与原
    tl/deepcxr WDL 及 modular wdl_v2 均不完全同构，端到端对齐不适用；
    此处对齐其 linear 组件（与 deepfm 共用同一套语义），DNN 组件已由 deepfm 覆盖。
    """
    import torch
    import tf_models
    import torch_models
    import weight_map

    tf_model, miss = tf_models.build_tf_linear_only()
    torch_model, schema, cfg = torch_models.build_torch_wdl()
    rng = np.random.RandomState(common.WEIGHT_SEED)
    weight_map.apply_wdl_linear(tf_model, miss["miss_linear"], torch_model, rng)

    np_batch = common.synthetic_numpy()
    tf_inputs = _tf_inputs(tf_model, np_batch)
    tf_logit = tf_model(tf_inputs, training=False).numpy()
    with torch.no_grad():
        torch_batch = common.to_torch_batch(np_batch, torch)
        torch_logit = torch_model._linear_part(torch_batch).numpy()

    r = {"model": "wdl[linear_part]"}
    r.update(_cmp(tf_logit, torch_logit))
    return r


def main():
    names = sys.argv[1:] or ALL_MODELS
    for n in names:
        assert n in ALL_MODELS, f"未知模型: {n}"
    results = []
    for n in names:
        print(f"=== 对齐 {n} ===", flush=True)
        if n == "dssm":
            results.extend(align_dssm())
        elif n == "wdl":
            results.append(align_wdl())
        else:
            results.extend(align_rank_model(n))
        for r in results:
            if r["model"] == n or r["model"].startswith(n):
                print(f"  {r['model']}: max_diff={r['max_diff']:.3e} "
                      f"mean_diff={r['mean_diff']:.3e} "
                      f"{'PASS' if r['passed'] else 'FAIL'}", flush=True)
    with open(os.path.join(TMP, "align_results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    n_pass = sum(1 for r in results if r["passed"])
    print(f"\n汇总: {n_pass}/{len(results)} 通过")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
