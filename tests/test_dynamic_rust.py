# -*- coding: utf-8 -*-
"""Rust 哈希表扩展测试。

覆盖：三实现（rust/cpp/python）行为一致（idx 分配、频次、forward、
prune、save/load 跨后端）、大 key、降级链、性能对比（10 万 key
插入+查询，三实现耗时打印）。
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import flatwhite_torch.embedding.dynamic as dyn_mod
from flatwhite_torch.embedding.dynamic import (
    DynamicEmbeddingTable,
    _RUST_AVAILABLE,
    _CPP_AVAILABLE,
)

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


def make_table(backend, seed=0, **kw):
    torch.manual_seed(seed)  # 相同 seed => 权重初始化完全一致
    cfg = {"dynamic_init_capacity": kw.pop("init_capacity", 64),
           "dynamic_init_std": 0.01,
           "dynamic_backend": backend}
    return DynamicEmbeddingTable(embedding_dim=kw.pop("dim", 8),
                                 padding_idx=kw.pop("padding_idx", 0),
                                 config=cfg, name="t")


check("Rust 扩展可用", _RUST_AVAILABLE)
backends = []
if _RUST_AVAILABLE:
    backends.append("rust")
if _CPP_AVAILABLE:
    backends.append("cpp")
backends.append("python")

# ---------- 1. auto 优先级：rust 第一 ----------
t_auto = make_table("auto")
check("auto 选中 rust（rust 可用时）",
      (not _RUST_AVAILABLE) or t_auto.backend_name == "rust")
check("rust_enabled 属性", t_auto.rust_enabled == _RUST_AVAILABLE)

# ---------- 2. 三实现行为一致：随机 key 序列 ----------
torch.manual_seed(7)
for trial in range(3):
    keys = torch.randint(1, 2_000_000_005, (64,)).tolist()
    keys += [2**62 + trial, 0, 5, 5]  # 大 key + padding + 重复
    tables = {b: make_table(b, seed=100 + trial) for b in backends}
    for t in tables.values():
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
    check(f"trial{trial} 三实现 idx/频次一致", ok)

# ---------- 3. forward 数值一致（同 seed => 同权重同映射） ----------
keys = torch.randint(1, 10**9, (4, 16)).tolist()
outs = {}
for b in backends:
    t = make_table(b, seed=42)
    t.train()
    with torch.no_grad():
        outs[b] = t(torch.tensor(keys))
ref = outs[backends[0]]
ok = all(torch.equal(outs[b], ref) for b in backends[1:])
check("三实现 forward 输出逐位一致", ok)

# ---------- 4. prune 一致 ----------
pruned = {}
for b in backends:
    t = make_table(b, seed=42)
    t.train()
    for _ in range(3):
        t(torch.tensor([keys[0]]))   # 高频
    t(torch.tensor([keys[1][:4]]))   # 低频
    pruned[b] = t.prune(min_freq=2)
ref_n = pruned[backends[0]]["num_after"]
ok = all(pruned[b]["num_after"] == ref_n for b in backends[1:])
# 高频 key 的向量在裁剪前后不变（取 rust 表验证）
t = make_table("rust", seed=42)
t.train()
for _ in range(3):
    t(torch.tensor([keys[0]]))
t(torch.tensor([keys[1][:4]]))
with torch.no_grad():
    before = {k: t.emb.weight[t._key_to_idx[k]].clone()
              for k in keys[0][:4]}
t.prune(min_freq=2)
with torch.no_grad():
    ok = ok and all(
        torch.equal(before[k], t.emb.weight[t._key_to_idx[k]])
        for k in keys[0][:4])
check("三实现 prune 结果一致且高频向量不变", ok)

# ---------- 5. save/load 跨后端 ----------
if _RUST_AVAILABLE:
    t = make_table("rust", seed=1)
    t.train()
    t(torch.tensor([keys[0]]))
    p = "/tmp/dyn_rs_test.pt"
    t.save(p)
    # 用 python 后端 load：映射与权重一致
    t2 = DynamicEmbeddingTable.load(
        p, config={"dynamic_backend": "python"})
    ok = (t2.num_keys == t.num_keys and t2.backend_name == "python"
          and torch.equal(t2.emb.weight[:t2.num_keys],
                          t.emb.weight[:t.num_keys]))
    for k in keys[0][:8]:
        ok = ok and t2._key_to_idx[k] == t._key_to_idx[k]
    check("rust save -> python load 一致", ok)
    # 不指定 backend：延续保存时的 rust 后端
    t3 = DynamicEmbeddingTable.load(p)
    check("load 延续 rust 后端", t3.backend_name == "rust")
    os.remove(p)

# ---------- 6. 大 key / i64 边界 ----------
if _RUST_AVAILABLE:
    t = make_table("rust")
    t.train()
    big = [2_000_000_001, 2**62, 2**63 - 1, -2**63, -1]
    t(torch.tensor([big]))
    ok = all(t._key_to_idx[k] >= 0 for k in big)
    ok = ok and t.num_keys == len(big)
    check("i64 边界 key 正常", ok)

# ---------- 7. 降级链 ----------
t = make_table("python")
check("显式 python 后端可用", t.backend_name == "python")
# 模拟 rust 不可用：显式 rust 应报 ImportError
old = dyn_mod._RUST_AVAILABLE
dyn_mod._RUST_AVAILABLE = False
try:
    make_table("rust")
    check("rust 不可用时显式指定报错", False)
except ImportError:
    check("rust 不可用时显式指定报错", True)
finally:
    dyn_mod._RUST_AVAILABLE = old
# 非法 backend
try:
    make_table("go")
    check("非法 backend 报错", False)
except ValueError:
    check("非法 backend 报错", True)

# ---------- 8. 性能对比：10 万 key 插入 + 查询（三实现耗时打印） ----------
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
# 纯 map 操作（直接调 store 批量接口，排除 forward 开销；只记录，不硬断言）
from flatwhite_torch.embedding.dynamic import _RustStore, _CppStore, _DictStore
pure_makers = {"rust": _RustStore, "cpp": _CppStore, "python": _DictStore}
for b in backends:
    s = pure_makers[b](1024)
    t0 = time.perf_counter()
    s.get_or_insert_batch(keys)
    t1 = time.perf_counter()
    for _ in range(10):
        s.lookup_batch(keys)
    t2 = time.perf_counter()
    print(f"  [{b}] 纯map插入 10 万 key: {t1-t0:.3f}s | 纯map查询均值: {(t2-t1)/10:.4f}s")
if "rust" in timings and "python" in timings:
    print(f"  rust vs python：插入 x{timings['python'][0]/timings['rust'][0]:.1f}，"
          f"查询 x{timings['python'][1]/timings['rust'][1]:.1f}")
if "rust" in timings and "cpp" in timings:
    print(f"  rust vs cpp：插入 x{timings['cpp'][0]/timings['rust'][0]:.1f}，"
          f"查询 x{timings['cpp'][1]/timings['rust'][1]:.1f}")

print(f"\n共 {len(PASS)} 通过，{len(FAIL)} 失败")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
