# -*- coding: utf-8 -*-
"""对齐调试：逐组件比对 TF / torch 中间值。"""
import sys
import common  # noqa
import numpy as np

import tf_models
import torch_models
import weight_map

np_batch = common.synthetic_numpy()
tf_inputs = {k: np_batch[k] for k in ("f1", "f2", "d1")}

tf_model, miss = tf_models.build_tf_deepfm()
torch_model, schema, cfg = torch_models.build_torch_deepfm()
rng = np.random.RandomState(common.WEIGHT_SEED)
weight_map.apply_deepfm(tf_model, miss, torch_model, rng)

import torch
import tensorflow.keras as keras


def sub(name_part, cls):
    cands = [l for l in tf_model.layers
             if type(l).__name__ == cls and name_part in l.name]
    assert len(cands) == 1, (name_part, cls, [l.name for l in cands])
    return keras.Model(tf_model.inputs, cands[0].output)


tf_lin = sub("linear", "Linear")(tf_inputs, training=False).numpy()
tf_fm = sub("fm", "FM")(tf_inputs, training=False).numpy()
tf_dnn = sub("dnn", "DNN")(tf_inputs, training=False).numpy()

with torch.no_grad():
    tb = common.to_torch_batch(np_batch, torch)
    t_lin = torch_model._linear_part(tb).numpy()
    t_fm = torch_model.fm(torch_model._embed_stack(tb)).numpy()
    t_dnn = torch_model.dnn(torch_model._dnn_input(tb)).numpy()

for label, a, b in [("linear", tf_lin, t_lin), ("fm", tf_fm, t_fm),
                    ("dnn", tf_dnn, t_dnn)]:
    d = np.abs(a - b)
    print(f"{label}: tf_mean={a.mean():.4f} torch_mean={b.mean():.4f} "
          f"max_diff={d.max():.3e} mean_diff={d.mean():.3e}")
    if d.max() > 1e-5:
        print(f"   tf[0]={a.ravel()[:4]}")
        print(f"   torch[0]={b.ravel()[:4]}")
