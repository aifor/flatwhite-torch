# -*- coding: utf-8 -*-
"""DCN 对齐调试：逐组件比对。"""
import common  # noqa
import numpy as np
import torch
import tensorflow.keras as keras

import tf_models, torch_models, weight_map

np_batch = common.synthetic_numpy()
tf_model, miss = tf_models.build_tf_dcn()
torch_model, schema, cfg = torch_models.build_torch_dcn()
rng = np.random.RandomState(common.WEIGHT_SEED)
weight_map.apply_dcn(tf_model, miss, torch_model, rng)


def sub(cls, name_part=None):
    cands = [l for l in tf_model.layers if type(l).__name__ == cls
             and (name_part is None or name_part in l.name)]
    assert len(cands) == 1, (cls, name_part, [l.name for l in cands])
    return keras.Model(tf_model.inputs, cands[0].output)


tf_inputs = common  # placeholder
from collections import OrderedDict
tf_inputs = OrderedDict([(t.name.split(":")[0], np_batch[t.name.split(":")[0]])
                         for t in tf_model.inputs])

tf_cross = sub("CrossNet")(tf_inputs, training=False).numpy()
tf_dnn = sub("DNN")(tf_inputs, training=False).numpy()

with torch.no_grad():
    tb = common.to_torch_batch(np_batch, torch)
    dnn_in = torch_model._dnn_input(tb)
    t_cross = torch_model.cross(dnn_in).numpy()
    t_dnn = torch_model.dnn(dnn_in).numpy()

for label, a, b in [("cross", tf_cross, t_cross), ("dnn", tf_dnn, t_dnn)]:
    d = np.abs(a - b)
    print(f"{label}: max_diff={d.max():.3e} mean_diff={d.mean():.3e}")
    if d.max() > 1e-5:
        print(f"   tf[0,:4]={a[0,:4]}")
        print(f"   torch[0,:4]={b[0,:4]}")
