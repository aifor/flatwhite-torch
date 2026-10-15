# -*- coding: utf-8 -*-
"""xDeepFM 对齐调试：逐组件比对。"""
import common  # noqa
import numpy as np
import torch
import tensorflow.keras as keras
from collections import OrderedDict

import tf_models, torch_models, weight_map

np_batch = common.synthetic_numpy()
tf_model, miss = tf_models.build_tf_xdeepfm()
torch_model, schema, cfg = torch_models.build_torch_xdeepfm()
rng = np.random.RandomState(common.WEIGHT_SEED)
weight_map.apply_xdeepfm(tf_model, miss, torch_model, rng)

ti = OrderedDict([(t.name.split(":")[0], np_batch[t.name.split(":")[0]])
                  for t in tf_model.inputs])


def sub(cls):
    cands = [l for l in tf_model.layers if type(l).__name__ == cls]
    assert len(cands) == 1, (cls, [l.name for l in cands])
    return keras.Model(tf_model.inputs, cands[0].output)


tf_cin = sub("CIN")(ti, training=False).numpy()
print("TF CIN 输出形状:", tf_cin.shape, "前几个:", tf_cin[0, :5])

with torch.no_grad():
    tb = common.to_torch_batch(np_batch, torch)
    stack = torch_model._embed_stack(tb)
    t_cin = torch_model.cin(stack).numpy()
print("torch CIN 输出形状:", t_cin.shape, "前几个:", t_cin[0, :5])
d = np.abs(tf_cin - t_cin)
print(f"CIN: max_diff={d.max():.3e} mean_diff={d.mean():.3e}")
