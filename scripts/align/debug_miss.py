# -*- coding: utf-8 -*-
"""诊断：把 TF 侧 dnn 路径 MissValueLayer w2 置 1（恒等），验证 fibinet/nfm/pnn
其余部分是否对齐，从而确认超差根因是 torch 侧漏了 miss_w_dnn 缩放。"""
import sys
import numpy as np
from collections import OrderedDict

import common
import tf_models
import torch_models
import weight_map

import torch
import tensorflow.keras as keras

name = sys.argv[1]
builders_tf = {"fibinet": tf_models.build_tf_fibinet,
               "nfm": tf_models.build_tf_nfm,
               "pnn": tf_models.build_tf_pnn}
builders_torch = {"fibinet": torch_models.build_torch_fibinet,
                  "nfm": torch_models.build_torch_nfm,
                  "pnn": torch_models.build_torch_pnn}
applies = {"fibinet": weight_map.apply_fibinet,
           "nfm": weight_map.apply_nfm,
           "pnn": weight_map.apply_pnn}

tf_model, miss = builders_tf[name]()
torch_model, schema, cfg = builders_torch[name]()
rng = np.random.RandomState(common.WEIGHT_SEED)
applies[name](tf_model, miss, torch_model, rng)

# 诊断：将 dnn 路径 MissValueLayer 的 w2 置 1（恒等映射）
miss["miss_dnn"].set_weights([np.zeros((1,), np.float32),
                              np.ones((1, 1), np.float32)])

np_batch = common.synthetic_numpy()
tf_inputs = OrderedDict((t.name.split(":")[0], np_batch[t.name.split(":")[0]])
                        for t in tf_model.inputs)
pred = [l for l in tf_model.layers
        if type(l).__name__ == "PredictionLayer"][0]
tf_logit_model = keras.Model(tf_model.inputs, pred.input)
tf_logit = tf_logit_model(tf_inputs, training=False).numpy()
tf_prob = tf_model(tf_inputs, training=False).numpy()
with torch.no_grad():
    tb = common.to_torch_batch(np_batch, torch)
    out = torch_model(tb)
for label, a, b in [("logit", tf_logit, out["logit"].numpy()),
                    ("prob", tf_prob, out["prob"].numpy())]:
    d = np.abs(a.ravel() - b.ravel())
    print(f"{name}[{label}] w2=1: max_diff={d.max():.3e} "
          f"mean_diff={d.mean():.3e} {'PASS' if d.max() < 1e-5 else 'FAIL'}")
