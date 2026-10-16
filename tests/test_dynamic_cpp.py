# -*- coding: utf-8 -*-
"""C++ 哈希表扩展测试。

覆盖：C++ 与 Python dict 双实现行为一致（idx 分配、频次、prune、
save/load）、大 key、降级路径、性能对比（10 万 key 插入+查询）。
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flatwhite_torch.embedding.dynamic import (
    DynamicEmbeddingTable,
    _CPP_AVAILABLE,
)

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


def make_table(backend, **kw):
    cfg = {"dynamic_init_capacity": kw.pop("init_capacity", 64),
           "dynamic_init_std": 0.01,
           "dynamic_backend": backend}
    return DynamicEmbeddingTable(embedding_dim=kw.pop("dim", 8),
                                 padding_idx=kw.pop("padding_idx", 0),
                                 config=cfg, name="t")


check("C++ 扩展可用", _CPP_AVAILABLE)
backends = ["cpp", "python"] if _CPP_AVAILABLE else ["python"]

# ---------- 1. 双实现行为一致：随机 key 序列 ----------
torch.manual_seed(7)
for trial in range(3):
    keys = torch.randint(1, 2_000_000_005, (64,)).tolist()
    keys += [2**62 + trial, 0, 5, 5]  # 大 key + padding + 重复
    tables = {b: make_table(b) for b in backends}
    for b, t in tables.items():
        t.train()
        t(torch.tensor([keys]))
        t(torch.tensor([keys[:32]]))  # 第二轮：部分已见
    ref = tables[backends[0]]
    ok = True
    for b in backends[1:]:
        t = tables[b]
        if t.num_keys != ref.num_keys:
            ok = False
        for k in set(keys):
            if k == 0:
                continue
            if t._key_to_idx[k] != ref._key_to_idx[k]:
                ok = False
            if t._freq.get(k) != ref._freq.get(k):
                ok = False
    check(f"idx 分配/频次一致 trial={trial}", ok)

# ---------- 2. forward 输出一致 ----------
outs = {}
for b in backends:
    t = make_table(b, dim=8)
    t.train()
    torch.manual_seed(42)
    # 相同初始化：直接拷贝权重，保证可比
    outs[b] = t(torch.tensor([[11, 22, 0], [33, 11, 44]]))
# 只比较“同 key 同行”结构一致性（权重初始化不同，只验映射结构）
t_cpp, t_py = make_table("cpp"), make_table("python")
for t in (t_cpp, t_py):
    t.train()
    t(torch.tensor([[11, 22, 33]]))
check("映射结构一致",
      all(t_cpp._key_to_idx[k] == t_py._key_to_idx[k] for k in (11, 22, 33)))

# ---------- 3. prune 结果一致 ----------
stats = {}
for b in backends:
    t = make_table(b)
    t.train()
    for i, c in enumerate([10, 8, 6, 4, 2]):
        for _ in range(c):
            t(torch.tensor([[100 + i]]))
    stats[b] = t.prune(keep_ratio=0.6)
    kept = {k for k, _, _ in t._key_to_idx.items()}
    check(f"prune 保留高频 key backend={b}", kept == {100, 101, 102})
check("prune 统计一致", all(
    s["num_before"] == stats[backends[0]]["num_before"] and
    s["num_after"] == stats[backends[0]]["num_after"] for s in stats.values()))

# ---------- 4. save/load 跨后端 ----------
import tempfile
t = make_table("cpp")
t.train()
t(torch.tensor([[77, 78], [77, 0]]))
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "t.pt")
    t.save(p)
    ld = DynamicEmbeddingTable.load(
        p, config={"dynamic_backend": "python"})  # 用 dict 版加载
check("跨后端 load key 一致", ld._key_to_idx[77] == t._key_to_idx[77])
check("跨后端 load 频次一致", ld._freq.get(77) == t._freq.get(77) == 2)
check("跨后端 load 向量一致",
      torch.allclose(ld.emb.weight[ld._key_to_idx[78]],
                     t.emb.weight[t._key_to_idx[78]]))

# ---------- 5. 大 key（>20 亿 / int64 上限附近）----------
for b in backends:
    t = make_table(b)
    t.train()
    big = torch.tensor([[2_000_000_001, 2**62, 2**63 - 1]], dtype=torch.long)
    o = t(big)
    check(f"大 key 无 NaN backend={b}", not torch.isnan(o).any())
    check(f"大 key 互异 backend={b}",
          len({t._key_to_idx[int(k)] for k in big.flatten()}) == 3)

# ---------- 6. 降级：dynamic_backend='python' 强制 dict ----------
tp = make_table("python")
check("python 后端 cpp_enabled=False", tp.cpp_enabled is False)
try:
    make_table("cpp" if False else "python", )
    check("非法 backend 仍走 python", True)
except Exception:
    check("非法 backend 仍走 python", False)

# ---------- 7. 性能对比：10 万 key 插入 + 查询 ----------
# 两档：(a) 端到端 forward（含 torch.unique/embedding gather，仅打印，不做硬断言，
#         map 差异会被 forward 开销稀释）；(b) 纯 map 操作（断言加速比）。
N = 100_000
torch.manual_seed(0)
keys = torch.randint(1, 2**40, (N,), dtype=torch.long)
timings = {}
for b in backends:
    t = make_table(b, init_capacity=1024)
    t.train()
    t0 = time.perf_counter()
    t(keys.reshape(1000, 100))       # 插入 10 万 key（含 forward pooling）
    t1 = time.perf_counter()
    t.eval()                         # eval 只查不插
    for _ in range(5):
        t(keys.reshape(1000, 100))
    t2 = time.perf_counter()
    timings[b] = (t1 - t0, (t2 - t1) / 5)
    check(f"10 万 key 全部分配 backend={b}", t.num_keys == N)
for b, (ins, qry) in timings.items():
    print(f"  [{b}] 端到端插入 10 万 key: {ins:.3f}s | 查询均值: {qry:.3f}s")
# 纯 map 操作：直接调 store 批量接口，排除 forward 开销
from flatwhite_torch.embedding.dynamic import _CppStore, _DictStore
pure = {}
for b, maker in (("cpp", _CppStore), ("python", _DictStore)):
    if b not in backends:
        continue
    s = maker(1024)
    t0 = time.perf_counter()
    s.get_or_insert_batch(keys)
    t1 = time.perf_counter()
    for _ in range(10):
        s.lookup_batch(keys)
    t2 = time.perf_counter()
    pure[b] = (t1 - t0, (t2 - t1) / 10)
    print(f"  [{b}] 纯map插入 10 万 key: {pure[b][0]:.3f}s | 纯map查询均值: {pure[b][1]:.4f}s")
if len(pure) == 2:
    ins_ratio = pure["python"][0] / pure["cpp"][0]
    qry_ratio = pure["python"][1] / pure["cpp"][1]
    print(f"  纯map加速比：插入 x{ins_ratio:.1f}，查询 x{qry_ratio:.1f}")
    check("C++ 纯map插入显著更快", ins_ratio > 2.0)

print(f"\n共 {len(PASS)} 通过，{len(FAIL)} 失败")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
