# -*- coding: utf-8 -*-
"""动态哈希 embedding 测试。

覆盖：接口一致性（masked mean pooling）、动态分配、冻结语义、
频次统计、扩容、按覆盖度裁剪、稀疏梯度、大 key、save/load、
factory 接入。
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flatwhite_torch.embedding import (
    BaseEmbeddingTable,
    DynamicEmbeddingTable,
    build_embedding_table,
)

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


def make_table(**kw):
    cfg = {"dynamic_init_capacity": kw.pop("init_capacity", 64),
           "dynamic_init_std": 0.01}
    cfg.update(kw.pop("config", {}))
    return DynamicEmbeddingTable(embedding_dim=kw.pop("dim", 8),
                                 padding_idx=kw.pop("padding_idx", 0),
                                 config=cfg, name=kw.pop("name", "t"))


# ---------- 1. 接口一致性：masked mean pooling ----------
t = make_table()
t.train()
ids = torch.tensor([[5, 7, 0], [9, 0, 0], [0, 0, 0]])
out = t(ids)
check("输出形状 (3, 8)", tuple(out.shape) == (3, 8))
check("无 NaN", not torch.isnan(out).any())
check("全 padding 样本输出全零", out[2].abs().max() < 1e-6)
# padding 位不参与：单值样本向量 == 该 key 的行向量
row5 = t.emb.weight[t._key_to_idx[5]]
check("单值 pooling 等于行向量",
      torch.allclose(out[0:1],
                     (row5 + t.emb.weight[t._key_to_idx[7]]) / 2, atol=1e-6))
mask = (ids != 0).float()
check("是 BaseEmbeddingTable 子类", isinstance(t, BaseEmbeddingTable))
check("backend 标识为 dynamic", t.backend == "dynamic")

# ---------- 2. 同 id 多次前向向量一致 ----------
o1 = t(torch.tensor([[5, 7]]))
o2 = t(torch.tensor([[5, 7]]))
check("同 id 多次前向一致", torch.allclose(o1, o2))

# ---------- 3. 训练时 unseen key 分配新行 ----------
n0 = t.num_keys
t(torch.tensor([[12345]]))
check("unseen key 分配新行", t.num_keys == n0 + 1)

# ---------- 4. 大 key（20 亿级 / 接近 int64 上限） ----------
big = [2_000_000_001, 2**62, 2**62 + 123]
t.train()
ob = t(torch.tensor([big]))
check("大 key 前向正常无 NaN", not torch.isnan(ob).any())
check("大 key 已分配", all(k in t._key_to_idx for k in big))
check("大 key 互不相同",
      len({t._key_to_idx[k] for k in big}) == 3)

# ---------- 5. freeze：unseen 映射零向量，已见 key 正常 ----------
t.freeze()
check("frozen 标志", t.frozen)
n1 = t.num_keys
oz = t(torch.tensor([[999_999_999]]))
check("冻结后 unseen 不分配新行", t.num_keys == n1)
check("冻结后 unseen 输出零向量", oz.abs().max() < 1e-6)
ok = t(torch.tensor([[5]]))
check("冻结后已见 key 正常", ok.abs().max() > 1e-6)
t.unfreeze()
t(torch.tensor([[999_999_999]]))
check("解冻后 unseen 可分配", t.num_keys == n1 + 1)

# ---------- 6. eval 模式不分配 ----------
t.eval()
n2 = t.num_keys
t(torch.tensor([[888_888_888]]))
check("eval 模式不分配新行", t.num_keys == n2)
t.train()

# ---------- 7. 频次统计 ----------
f = make_table()
f.train()
f(torch.tensor([[1, 2], [1, 3]]))   # 1x2, 2x1, 3x1
f(torch.tensor([[1]]))              # 1x1
check("频次统计正确",
      f._freq.get(1) == 3 and f._freq.get(2) == 1 and f._freq.get(3) == 1)
check("padding 不计频次", 0 not in f._freq)

# ---------- 8. 扩容 ----------
g = make_table(init_capacity=16 // 2)  # 实际最小 16
g.train()
cap0 = g.capacity
keys = list(range(100, 100 + 40))
g(torch.tensor([keys]))
check("超过初始容量自动扩容", g.capacity > cap0)
check("扩容后 key 数正确", g.num_keys == 40)
v_before = {k: g.emb.weight[g._key_to_idx[k]].detach().clone()
            for k in keys[:5]}
g(torch.tensor([[200, 201]]))  # 再分配不影响已有行
check("扩容/分配后已有行向量不变",
      all(torch.allclose(g.emb.weight[g._key_to_idx[k]], v_before[k])
          for k in keys[:5]))

# ---------- 9. prune(min_freq) ----------
p = make_table()
p.train()
for _ in range(10):
    p(torch.tensor([[1]]))
for _ in range(3):
    p(torch.tensor([[2]]))
p(torch.tensor([[3]]))
vec1_before = p.emb.weight[p._key_to_idx[1]].detach().clone()
stats = p.prune(min_freq=5)
check("prune 返回统计", stats["num_before"] == 3 and stats["num_after"] == 1)
check("低频 key 被裁", 2 not in p._key_to_idx and 3 not in p._key_to_idx)
check("高频 key 保留", 1 in p._key_to_idx)
check("裁剪后高频向量不变",
      torch.allclose(p.emb.weight[p._key_to_idx[1]], vec1_before))
check("覆盖率正确", abs(stats["coverage"] - 10 / 14) < 1e-6)
check("裁剪后表紧凑", p.capacity >= 1 and p.num_keys == 1)

# ---------- 10. prune(keep_ratio) ----------
q = make_table()
q.train()
for i, c in enumerate([10, 8, 6, 4, 2]):
    for _ in range(c):
        q(torch.tensor([[100 + i]]))
st = q.prune(keep_ratio=0.6)
check("topk 保留数量", st["num_after"] == 3)
check("topk 保留的是高频", all(k in q._key_to_idx for k in [100, 101, 102]))
check("topk 裁掉低频", 103 not in q._key_to_idx and 104 not in q._key_to_idx)

# ---------- 11. 稀疏梯度 ----------
s = make_table()
s.train()
ids_s = torch.tensor([[11, 22], [11, 33]])
out_s = s(ids_s)
out_s.sum().backward()
grad = s.emb.weight.grad
check("梯度是稀疏 tensor", grad is not None and grad.is_sparse)
touched = {11, 22, 33}
nnz_idx = grad._indices()[0].tolist()
check("梯度只含触及行",
      set(nnz_idx) == {s._key_to_idx[k] for k in touched})
check("梯度无 NaN", not torch.isnan(grad._values()).any())

# ---------- 12. save / load ----------
import tempfile
sv = make_table()
sv.train()
sv(torch.tensor([[77, 78]]))
vec77 = sv.emb.weight[sv._key_to_idx[77]].detach().clone()
with tempfile.TemporaryDirectory() as d:
    pth = os.path.join(d, "t.pt")
    sv.save(pth)
    ld = DynamicEmbeddingTable.load(pth)
check("load 后 key 数一致", ld.num_keys == sv.num_keys)
check("load 后向量一致",
      torch.allclose(ld.emb.weight[ld._key_to_idx[77]], vec77))
check("load 后频次一致", ld._freq.get(77) == sv._freq.get(77))
with tempfile.TemporaryDirectory() as d:
    mp = os.path.join(d, "m.json")
    sv.export_mapping(mp)
    import json
    m = json.load(open(mp))
check("export_mapping 可读", m["mapping"]["77"]["idx"] == sv._key_to_idx[77])

# ---------- 13. factory 接入 ----------
ft = build_embedding_table(10**9, 8, {"embedding_backend": "dynamic"},
                           name="fd")
check("factory dynamic 返回 DynamicEmbeddingTable",
      isinstance(ft, DynamicEmbeddingTable))
fa = build_embedding_table(100, 8, {"embedding_backend": "auto"}, name="fa")
check("auto 小表仍走 torch", fa.backend == "torch")
try:
    build_embedding_table(100, 8, {"embedding_backend": "bogus"})
    check("非法 backend 报错", False)
except ValueError:
    check("非法 backend 报错", True)

print(f"\n共 {len(PASS)} 通过，{len(FAIL)} 失败")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
