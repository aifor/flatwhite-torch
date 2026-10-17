# -*- coding: utf-8 -*-
"""动态哈希 embedding：key 空间无界、存储稀疏的 embedding 表。

对应原库 tl/deepcxr/layers/dy_embedding.py 的动态 embedding 语义
（TFRA dynamic embedding：无哈希冲突、按需分配），torch 版实现。

适用场景：
    - key 总规模可达 20 亿以上（int64 key 空间，不做 hash_bucket 截断）；
    - 但实际出现的 key 稀疏：只为训练中见过的 key 分配存储行；
    - 推理前可按 key 覆盖度（频次）裁剪低频 key，压缩 serving 体积。

与其它后端对比：
    torch 后端      ：nn.Embedding(num_buckets)，hash 截断，有冲突，大小固定；
    torchrec 后端   ：TBE，大表 + GPU，大小固定；
    dynamic 后端    ：本模块，key 无界、存储稀疏、动态增长、可裁剪，CPU 可用。

key->行号映射的三实现：
    - Rust 实现（默认优先）：flatwhite_torch/embedding/rsrc/ 的哈希表
      （std HashMap，即 hashbrown SwissTable），经 PyO3 + maturin 构建为
      dyn_emb_rs 扩展；批量接口一次处理整个 key 数组（numpy 零拷贝），
      无 Python 逐个调用开销；
    - C++ 实现：flatwhite_torch/embedding/csrc/ 的开放寻址哈希表，
      经 torch.utils.cpp_extension 构建为 _dyn_emb*.so；
    - Python dict 降级：无编译环境（或扩展缺失）时自动回退，
      对外 API 与行为完全一致。
    config["dynamic_backend"]: "auto"（默认，优先级 rust > cpp > python）/
      "rust" / "cpp" / "python"。

稀疏梯度：emb 使用 sparse=True，反向得到稀疏梯度；训练请配合
稀疏优化器（如 torch.optim.SparseAdam），稠密 Adam 会把稀疏梯度
densify 从而失去稀疏优势。

注意（扩容与优化器）：
    容量翻倍扩容时会替换底层的 nn.Embedding 参数对象；若在训练中途
    发生扩容，优化器仍持有旧参数引用——请在扩容前把 init_capacity
    设得足够大，或扩容后重建优化器（或为新参数 add_param_group）。

注意（线程）：Rust / C++ 哈希表均为单线程假设；多线程同时 forward
    会有数据竞争，如需并发请在外层加锁（Rust 版误用会直接 panic，
    fail-fast，比 C++ 更安全）。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .base import BaseEmbeddingTable

try:
    from . import _dyn_emb as _cpp_ext
    _CPP_AVAILABLE = True
except ImportError:  # 无编译环境：降级为纯 Python dict 实现
    _cpp_ext = None
    _CPP_AVAILABLE = False

try:
    import dyn_emb_rs as _rs_ext  # maturin develop 装进 venv 的 site-packages
    _RUST_AVAILABLE = True
except ImportError:
    try:
        from . import dyn_emb_rs as _rs_ext  # .so 直接放在包目录的部署方式
        _RUST_AVAILABLE = True
    except ImportError:  # Rust 扩展未构建：继续降级
        _rs_ext = None
        _RUST_AVAILABLE = False

import numpy as _np  # Rust 扩展的批量接口走 numpy（与 torch CPU tensor 零拷贝互转）


# ---------------- 映射存储抽象 ----------------
class _MapStore:
    """key->行号 + 频次存储的统一接口（rust / C++ / dict 三实现）。"""

    def get_or_insert_batch(self, keys: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """批量取行号；不存在则按调用顺序分配新行。返回 (idx[int64], is_new[bool])。"""
        raise NotImplementedError

    def lookup_batch(self, keys: torch.Tensor) -> torch.Tensor:
        """批量只查；不存在返回 -1，不插入。"""
        raise NotImplementedError

    def add_freq_batch(self, keys: torch.Tensor, counts: torch.Tensor) -> None:
        """批量累加频次。"""
        raise NotImplementedError

    def size(self) -> int:
        raise NotImplementedError

    def items(self) -> List[Tuple[int, int, int]]:
        """全部条目 [(key, idx, freq)]。"""
        raise NotImplementedError

    def key_at(self, key: int) -> int:
        """单个 key 的行号；不存在返回 -1。"""
        raise NotImplementedError

    def freq_of(self, key: int) -> int:
        """单个 key 的频次；不存在返回 -1。"""
        raise NotImplementedError

    # --- dict 式只读视图（兼容旧测试的 t._key_to_idx[k] / k in ... 用法）---
    def __getitem__(self, key: int) -> int:
        idx = self.key_at(int(key))
        if idx < 0:
            raise KeyError(key)
        return idx

    def __contains__(self, key: int) -> bool:
        return self.key_at(int(key)) >= 0

    def get(self, key: int, default=None):
        idx = self.key_at(int(key))
        return idx if idx >= 0 else default


class _DictStore(_MapStore):
    """纯 Python dict 实现（降级路径）。"""

    def __init__(self, init_capacity: int = 1024):
        self._d: Dict[int, int] = {}
        self._f: Dict[int, int] = {}

    def get_or_insert_batch(self, keys):
        idx, is_new = [], []
        for k in keys.tolist():
            k = int(k)
            if k in self._d:
                idx.append(self._d[k])
                is_new.append(False)
            else:
                ni = len(self._d)
                self._d[k] = ni
                self._f[k] = 0
                idx.append(ni)
                is_new.append(True)
        return (torch.tensor(idx, dtype=torch.long),
                torch.tensor(is_new, dtype=torch.bool))

    def lookup_batch(self, keys):
        return torch.tensor([self._d.get(int(k), -1) for k in keys.tolist()],
                            dtype=torch.long)

    def add_freq_batch(self, keys, counts):
        for k, c in zip(keys.tolist(), counts.tolist()):
            k = int(k)
            if k in self._f:
                self._f[k] += int(c)

    def size(self):
        return len(self._d)

    def items(self):
        return [(k, i, self._f.get(k, 0)) for k, i in self._d.items()]

    def key_at(self, key):
        return self._d.get(int(key), -1)

    def freq_of(self, key):
        return self._f.get(int(key), -1)


class _CppStore(_MapStore):
    """C++ 开放寻址哈希表实现（高性能路径）。"""

    def __init__(self, init_capacity: int = 1024):
        self._m = _cpp_ext.DynamicHashMap(int(init_capacity))

    def get_or_insert_batch(self, keys):
        keys = keys.detach().to(torch.long).cpu().contiguous()
        return self._m.get_or_insert_batch(keys)

    def lookup_batch(self, keys):
        keys = keys.detach().to(torch.long).cpu().contiguous()
        return self._m.lookup_batch(keys)

    def add_freq_batch(self, keys, counts):
        keys = keys.detach().to(torch.long).cpu().contiguous()
        counts = counts.detach().to(torch.long).cpu().contiguous()
        self._m.add_freq_batch(keys, counts)

    def size(self):
        return int(self._m.size())

    def items(self):
        return [(int(k), int(i), int(f)) for k, i, f in self._m.items()]

    def key_at(self, key):
        r = self._m.lookup_batch(torch.tensor([int(key)], dtype=torch.long))
        return int(r[0])

    def freq_of(self, key):
        return int(self._m.get_freq(int(key)))


class _RustStore(_MapStore):
    """Rust (PyO3) 哈希表实现（最高性能路径）。

    与 C++ 版接口完全一致；批量接口经 numpy 零拷贝传数组
    （torch CPU tensor .numpy() 与 torch.from_numpy 均为零拷贝）。
    """

    def __init__(self, init_capacity: int = 1024):
        self._m = _rs_ext.DynamicHashMap(int(init_capacity))

    @staticmethod
    def _to_np(t: torch.Tensor) -> "_np.ndarray":
        return t.detach().to(torch.long).cpu().contiguous().numpy()

    def get_or_insert_batch(self, keys):
        idx_np, is_new_np = self._m.get_or_insert_batch(self._to_np(keys))
        return (torch.from_numpy(idx_np), torch.from_numpy(is_new_np))

    def lookup_batch(self, keys):
        return torch.from_numpy(self._m.lookup_batch(self._to_np(keys)))

    def add_freq_batch(self, keys, counts):
        self._m.add_freq_batch(self._to_np(keys), self._to_np(counts))

    def size(self):
        return int(self._m.size())

    def items(self):
        return [(int(k), int(i), int(f)) for k, i, f in self._m.items()]

    def key_at(self, key):
        r = self._m.lookup_batch(_np.array([int(key)], dtype=_np.int64))
        return int(r[0])

    def freq_of(self, key):
        return int(self._m.get_freq(int(key)))


class _FreqView:
    """频次的 dict 式只读视图（兼容旧测试的 t._freq.get(k) 用法）。"""

    def __init__(self, store: _MapStore):
        self._s = store

    def get(self, key: int, default: int = 0) -> int:
        f = self._s.freq_of(int(key))
        return f if f >= 0 else default

    def __contains__(self, key: int) -> bool:
        return self._s.freq_of(int(key)) >= 0

    def items(self) -> List[Tuple[int, int]]:
        return [(k, f) for k, _, f in self._s.items()]


def migrate_optimizer_state(optimizer: torch.optim.Optimizer,
                            old_param: torch.Tensor,
                            new_param: torch.Tensor) -> None:
    """把优化器中 old_param 的逐行 state 迁移到 new_param。

    约定：new_param[:n_old] 与 old_param 的行一一对应（扩容语义）；
    新增行零初始化。逐行 state（Adam 的 exp_avg/exp_avg_sq、
    Adagrad 的 sum 等，shape[0] == n_old）按行拷贝；标量 state
    （如 step）直接沿用。

    实现上直接操作 optimizer.param_groups / optimizer.state，
    不经过 state_dict，避免索引映射的脆弱性。
    """
    n_old = old_param.shape[0]
    n_new = new_param.shape[0]
    if n_new < n_old:
        raise ValueError(f"new_param 行数 {n_new} < old_param {n_old}，"
                         "迁移要求扩容语义")
    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if p is old_param:
                old_state = optimizer.state.get(old_param, {})
                new_state = {}
                for k, v in old_state.items():
                    if torch.is_tensor(v) and v.dim() > 0 \
                            and v.shape[0] == n_old:
                        nv = torch.zeros((n_new,) + v.shape[1:],
                                         dtype=v.dtype, device=v.device)
                        nv[:n_old] = v
                        new_state[k] = nv
                    elif torch.is_tensor(v):
                        new_state[k] = v.clone()
                    else:
                        new_state[k] = v
                group["params"][i] = new_param
                if old_param in optimizer.state:
                    del optimizer.state[old_param]
                if new_state:
                    optimizer.state[new_param] = new_state
                return
    raise ValueError("old_param 不在 optimizer 的参数中")

class DynamicEmbeddingTable(BaseEmbeddingTable):
    """动态哈希 embedding 表。

    Args:
        num_buckets: 兼容基类签名；dynamic 后端忽略（key 空间无界）。
        embedding_dim: 向量维度。
        padding_idx: 视为 padding 的 id（默认 0），不参与 pooling，
            也不分配存储行。
        config: 可选配置：
            dynamic_init_capacity: 初始容量（默认 1024），满时翻倍扩容；
            dynamic_init_std: 新行初始化 trunc_normal 的 std（默认 0.01）；
            dynamic_backend: "auto"（默认，优先级 rust > cpp > python）/
                "rust" / "cpp" / "python"。
        name: 表名（日志/导出用）。
    """

    backend = "dynamic"

    def __init__(self, num_buckets: int = 0, embedding_dim: int = 8,
                 padding_idx: int = 0,
                 config: Optional[Dict] = None,
                 name: str = "table"):
        super().__init__(0, embedding_dim, padding_idx)
        cfg = config or {}
        self.table_name = str(name)
        self._init_std = float(cfg.get("dynamic_init_std", 0.01))
        init_cap = max(16, int(cfg.get("dynamic_init_capacity", 1024)))
        self._init_cap = init_cap
        self._frozen = False
        # 映射存储：auto 优先级 rust > cpp > python
        want = str(cfg.get("dynamic_backend", "auto")).lower()
        if want == "rust" and not _RUST_AVAILABLE:
            raise ImportError(
                "dynamic_backend='rust' 但 Rust 扩展未构建："
                "请见 README 的 Rust 构建说明（rsrc/ + maturin develop）")
        if want == "cpp" and not _CPP_AVAILABLE:
            raise ImportError(
                "dynamic_backend='cpp' 但 C++ 扩展未构建："
                "请执行 python setup.py build_ext --inplace")
        if want not in ("auto", "rust", "cpp", "python"):
            raise ValueError(f"dynamic_backend 非法: {want}")
        if want == "auto":
            backend = ("rust" if _RUST_AVAILABLE
                       else "cpp" if _CPP_AVAILABLE else "python")
        else:
            backend = want
        self._backend = backend
        self._rust_enabled = backend == "rust"
        self._cpp_enabled = backend == "cpp"
        makers = {"rust": _RustStore, "cpp": _CppStore, "python": _DictStore}
        self._store: _MapStore = makers[backend](init_cap)
        # dict 式只读视图（兼容旧访问方式；写操作走 _store 批量接口）
        self._key_to_idx: _MapStore = self._store
        self._freq = _FreqView(self._store)
        self._used = 0
        self.emb = nn.Embedding(init_cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(self.emb.weight, std=self._init_std)

    # ---------------- 基本属性 ----------------
    @property
    def num_keys(self) -> int:
        """已分配存储行的 key 数量。"""
        return self._store.size()

    @property
    def capacity(self) -> int:
        """当前紧凑表容量。"""
        return self.emb.num_embeddings

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def rust_enabled(self) -> bool:
        """是否正在使用 Rust 哈希表。"""
        return self._rust_enabled

    @property
    def cpp_enabled(self) -> bool:
        """是否正在使用 C++ 哈希表。"""
        return self._cpp_enabled

    @property
    def backend_name(self) -> str:
        """当前映射后端：rust / cpp / python。"""
        return self._backend

    def freeze(self) -> "DynamicEmbeddingTable":
        """冻结增长并转推理模式：unseen key 映射为零向量，不再分配新行。"""
        self._frozen = True
        return self

    def unfreeze(self) -> "DynamicEmbeddingTable":
        """解冻：恢复训练时的动态分配行为。"""
        self._frozen = False
        return self

    def _new_store(self) -> _MapStore:
        makers = {"rust": _RustStore, "cpp": _CppStore, "python": _DictStore}
        return makers[self._backend](self._init_cap)


    # ---------------- 动态分配 ----------------
    def _grow(self, need: int = 1) -> None:
        """容量不足时翻倍扩容并拷贝权重。"""
        cap = self.emb.num_embeddings
        while self._used + need > cap:
            cap *= 2
        if cap == self.emb.num_embeddings:
            return
        old = self.emb
        new = nn.Embedding(cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(new.weight, std=self._init_std)
        with torch.no_grad():
            new.weight[:old.num_embeddings] = old.weight
        # 注意：替换参数对象后，若调用方持有旧参数的优化器，
        # 请用 grow(optimizer=...) 或 migrate_optimizer_state 迁移 state，
        # 否则优化器仍指向旧参数（见模块 docstring）
        self.emb = new

    def grow(self, need: int = 1,
             optimizer: Optional[torch.optim.Optimizer] = None
             ) -> "DynamicEmbeddingTable":
        """公开扩容接口。

        optimizer 给出时：扩容后自动把其逐行 state
        （exp_avg 等）从旧权重迁移到新权重，老 key 的动量保持，
        新增行零初始化；optimizer=None 时行为与旧 _grow 一致
        （调用方需自行重建优化器）。
        """
        old_weight = self.emb.weight
        self._grow(need)
        if optimizer is not None and self.emb.weight is not old_weight:
            migrate_optimizer_state(optimizer, old_weight,
                                    self.emb.weight)
        return self

    # ---------------- 前向 ----------------
    def forward(self, ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """查表 + masked mean pooling（与基类语义一致）。

        batch 内先 torch.unique 去重，C++ 侧批量查/插映射；
        训练模式（未冻结）下 unseen key 分配新行并累加频次；
        推理/冻结模式下 unseen key 输出零向量。
        """
        ids = ids.to(torch.long)
        bsz, seqlen = ids.shape
        flat = ids.reshape(-1)
        uniq, inverse = torch.unique(flat, return_inverse=True)
        alloc = self.training and not self._frozen
        uniq_cpu = uniq.detach().cpu()
        not_pad = uniq_cpu != self.padding_idx
        rows = torch.full((uniq_cpu.numel(),), -1, dtype=torch.long)
        active = uniq_cpu[not_pad]
        if active.numel():
            if alloc:
                # 先只查，精确算出新增 key 数再扩容（与旧逐个 _grow(1) 等价）
                n_new = int((self._store.lookup_batch(active) < 0).sum())
                if n_new:
                    self._grow(n_new)
                idx_t, _ = self._store.get_or_insert_batch(active)
                self._used = self._store.size()
                counts = torch.bincount(inverse.cpu(),
                                        minlength=uniq_cpu.numel())[not_pad]
                self._store.add_freq_batch(active, counts)
            else:
                idx_t = self._store.lookup_batch(active)
            rows[not_pad] = idx_t.cpu()
        rows = rows.to(flat.device)

        valid = rows >= 0
        vecs = self.emb(rows.clamp(min=0))          # (U, D)
        vecs = vecs * valid.to(vecs.dtype).unsqueeze(-1)
        out = vecs[inverse].reshape(bsz, seqlen, self.embedding_dim)

        mask = (ids != self.padding_idx).to(out.dtype).unsqueeze(-1)
        summed = (out * mask).sum(dim=1)            # (B, D)
        denom = mask.sum(dim=1).clamp(min=1.0)      # (B, 1)
        return summed / denom

    # ---------------- 裁剪 ----------------
    def prune(self, min_freq: Optional[int] = None,
              keep_ratio: Optional[float] = None) -> Dict:
        """按 key 覆盖度（频次）裁剪低频 key，紧凑重建表。

        min_freq / keep_ratio 二选一：
            min_freq  ：只保留频次 >= min_freq 的 key；
            keep_ratio：按频次从高到低保留 keep_ratio 比例的 key。

        返回裁剪统计：num_before / num_after / coverage
        （coverage = 保留 key 的频次和 / 全部频次和）。
        """
        if (min_freq is None) == (keep_ratio is None):
            raise ValueError("min_freq 与 keep_ratio 二选一")
        ranked = sorted(self._freq.items(), key=lambda kv: kv[1],
                        reverse=True)
        n_before = len(ranked)
        total = sum(f for _, f in ranked)
        if min_freq is not None:
            kept = [(k, f) for k, f in ranked if f >= int(min_freq)]
        else:
            ratio = float(keep_ratio)
            if not 0.0 < ratio <= 1.0:
                raise ValueError(f"keep_ratio 须在 (0, 1]，实际 {ratio}")
            kept = ranked[:max(1, int(n_before * ratio))]
        kept_sum = sum(f for _, f in kept)

        # 旧行号（拷贝权重用）：必须在替换 store 之前取出
        old_rows = {k: self._store.key_at(k) for k, _ in kept}
        new_store = self._new_store()
        if kept:
            keys_t = torch.tensor([k for k, _ in kept], dtype=torch.long)
            new_store.get_or_insert_batch(keys_t)  # 按 kept 顺序分配 0..n-1
            new_store.add_freq_batch(
                keys_t, torch.tensor([f for _, f in kept], dtype=torch.long))

        new_cap = max(len(kept), 16)
        new_emb = nn.Embedding(new_cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(new_emb.weight, std=self._init_std)
        old_w = self.emb.weight.data
        with torch.no_grad():
            for ni, (k, _f) in enumerate(kept):
                new_emb.weight[ni] = old_w[old_rows[k]]
        self._store = new_store
        self._key_to_idx = new_store
        self._freq = _FreqView(new_store)
        self.emb = new_emb
        self._used = len(kept)
        # 注意：同扩容，替换参数对象后训练中途需重建优化器
        return {"num_before": n_before, "num_after": len(kept),
                "coverage": (kept_sum / total) if total else 1.0}

    # ---------------- 导出 / 存取 ----------------
    def export_mapping(self, path: str) -> str:
        """导出 key->idx 映射 + 频次（JSON），供 serving 端加载。"""
        payload = {
            "table": self.table_name,
            "embedding_dim": self.embedding_dim,
            "num_keys": self._store.size(),
            "mapping": {str(k): {"idx": i, "freq": self._freq.get(k, 0)}
                        for k, i, _ in self._key_to_idx.items()},
        }
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp)
        return path

    def save(self, path: str) -> str:
        """保存权重 + 映射 + 频次（torch.save 单文件）。"""
        torch.save({
            "state_dict": self.state_dict(),
            "key_to_idx": {k: i for k, i, _ in self._key_to_idx.items()},
            "freq": {k: f for k, f in self._freq.items()},
            "used": self._used,
            "meta": {"table": self.table_name,
                     "embedding_dim": self.embedding_dim,
                     "padding_idx": self.padding_idx,
                     "init_std": self._init_std,
                     "frozen": self._frozen,
                     "backend": self._backend,
                     "cpp": self._cpp_enabled},  # 旧文件兼容字段
        }, path)
        return path

    @classmethod
    def load(cls, path: str, map_location: str = "cpu",
             config: Optional[Dict] = None,
             name: Optional[str] = None) -> "DynamicEmbeddingTable":
        """从 save() 的文件恢复（含映射与频次）。"""
        blob = torch.load(path, map_location=map_location,
                          weights_only=False)
        meta = blob["meta"]
        sd = blob["state_dict"]
        saved_cap = int(sd["emb.weight"].shape[0])
        cfg = dict(config or {})
        # load 默认延续保存时的后端选择；保存后端不可用则回退到 auto
        if "dynamic_backend" not in cfg:
            sb = meta.get("backend")
            if sb is None:  # 旧文件兼容：只有 cpp/python 两种
                sb = "cpp" if meta.get("cpp", True) else "python"
            avail = {"rust": _RUST_AVAILABLE, "cpp": _CPP_AVAILABLE,
                     "python": True}
            cfg["dynamic_backend"] = sb if avail.get(sb, False) else "auto"
        obj = cls(embedding_dim=meta["embedding_dim"],
                  padding_idx=meta["padding_idx"],
                  config=cfg,
                  name=name or meta["table"])
        obj._init_std = float(meta.get("init_std", 0.01))
        # 按保存时的容量重建，避免 shape mismatch
        obj.emb = nn.Embedding(saved_cap, obj.embedding_dim, sparse=True)
        obj.load_state_dict(sd)
        # 按 idx 排序回放，重建完全一致的映射（idx 稠密 0..n-1）
        entries = sorted(blob["key_to_idx"].items(), key=lambda kv: kv[1])
        freqs = blob.get("freq", {})
        if entries:
            keys_t = torch.tensor([int(k) for k, _ in entries],
                                  dtype=torch.long)
            idx_t, _ = obj._store.get_or_insert_batch(keys_t)
            assert (idx_t == torch.arange(len(entries))).all(), \
                "load 回放 idx 不一致"
            obj._store.add_freq_batch(
                keys_t,
                torch.tensor([int(freqs.get(k, 0)) for k, _ in entries],
                             dtype=torch.long))
        obj._used = int(blob["used"])
        if meta.get("frozen"):
            obj.freeze()
        return obj
