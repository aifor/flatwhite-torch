# -*- coding: utf-8 -*-
"""embedding 后端测试：factory 选择逻辑 + torch 后端行为 + torchrec 分支。

本机说明：torchrec 的 TBE 需要 fbgemm-gpu（CUDA 构建），本机 CPU
环境不可用，因此 TORCHREC_AVAILABLE 为 False 时 torchrec 相关用例
自动 skip，并重点断言降级行为。GPU 环境请先装好 torchrec 再跑全量。
"""

import logging
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flatwhite_torch.embedding import (
    TORCHREC_AVAILABLE,
    BaseEmbeddingTable,
    TorchRecEmbeddingBag,
    build_embedding_table,
)
from flatwhite_torch.models.layers.core import SparseEmbedding

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


# ---------- 1. torch 后端行为（与原 SparseEmbedding 一致） ----------
t = build_embedding_table(100, 8, {}, name="f1")
check("默认 backend 为 torch", isinstance(t, SparseEmbedding))
check("是 BaseEmbeddingTable 子类", isinstance(t, BaseEmbeddingTable))
check("backend 标识为 torch", t.backend == "torch")

torch.manual_seed(0)
ids = torch.tensor([[1, 2, 0], [3, 0, 0], [0, 0, 0]])
lengths = torch.tensor([2, 1, 0])
out = t(ids, lengths)
check("输出形状 (3, 8)", tuple(out.shape) == (3, 8))
check("无 NaN", not torch.isnan(out).any())
check("全 padding 样本输出全零", out[2].abs().max() < 1e-6)

# lengths=None 时按 mask 自动推导
out2 = t(ids)
check("lengths=None 与显式 lengths 一致",
      torch.allclose(out, out2, atol=1e-6))

# 与直接构造的 SparseEmbedding 数值一致（同种子）
torch.manual_seed(7)
a = build_embedding_table(50, 4, {"embedding_backend": "torch"}, name="a")
torch.manual_seed(7)
b = SparseEmbedding(50, 4)
check("factory torch 与 SparseEmbedding 同权重同输出",
      torch.allclose(a(ids[:, :2] % 50), b(ids[:, :2] % 50), atol=1e-6))

# 反向
out.sum().backward()
check("torch 后端梯度存在且无 NaN",
      t.emb.weight.grad is not None
      and not torch.isnan(t.emb.weight.grad).any())

# ---------- 2. auto 模式阈值 ----------
small = build_embedding_table(100, 8, {"embedding_backend": "auto",
                                       "torchrec_min_buckets": 1000},
                              name="small")
check("auto 小表走 torch", small.backend == "torch")

big = build_embedding_table(10_000_000, 8,
                            {"embedding_backend": "auto",
                             "torchrec_min_buckets": 1000},
                            name="big")
if TORCHREC_AVAILABLE:
    check("auto 大表走 torchrec", big.backend == "torchrec")
else:
    check("auto 大表 torchrec 不可用时降级 torch", big.backend == "torch")

# ---------- 3. 显式 backend 选择 ----------
exp_torch = build_embedding_table(10_000_000, 8,
                                  {"embedding_backend": "torch"}, name="e")
check("显式 torch 不受阈值影响", exp_torch.backend == "torch")

try:
    build_embedding_table(100, 8, {"embedding_backend": "bogus"}, name="x")
    check("非法 backend 报错", False)
except ValueError:
    check("非法 backend 报错", True)

# ---------- 4. torchrec 不可用时的降级 ----------
if not TORCHREC_AVAILABLE:
    # 4a. fallback=true（默认）：警告 + 降级
    import io as _io
    logger = logging.getLogger("flatwhite-embedding")
    logger.setLevel(logging.WARNING)
    stream = _io.StringIO()
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    tbl = build_embedding_table(100, 8, {"embedding_backend": "torchrec"},
                                name="fb")
    logger.removeHandler(handler)
    check("torchrec 不可用 + fallback=true 降级为 torch",
          tbl.backend == "torch")
    check("降级时打出警告日志", "降级" in stream.getvalue())

    # 4b. fallback=false：明确报错
    try:
        build_embedding_table(100, 8,
                              {"embedding_backend": "torchrec",
                               "torchrec_fallback": False}, name="nf")
        check("fallback=false 时报错", False)
    except RuntimeError as e:
        check("fallback=false 时报错", "torchrec" in str(e))

    # 4c. 直接实例化 TorchRecEmbeddingBag 也报错
    try:
        TorchRecEmbeddingBag(100, 8, name="direct")
        check("直接实例化不可用时报错", False)
    except RuntimeError:
        check("直接实例化不可用时报错", True)
else:
    print("SKIP torchrec 不可用分支（本机可用，走下面分支）")

# ---------- 5. torchrec 可用时的行为（本机 skip，GPU 环境执行） ----------
if TORCHREC_AVAILABLE:
    tr = build_embedding_table(1000, 8, {"embedding_backend": "torchrec"},
                               name="tr")
    check("torchrec 后端实例化成功", tr.backend == "torchrec")
    o = tr(ids)
    check("torchrec 前向形状正确", tuple(o.shape) == (3, 8))
    check("torchrec 前向无 NaN", not torch.isnan(o).any())
    check("torchrec 全 padding 输出全零", o[2].abs().max() < 1e-5)
    o.sum().backward()
    has_grad = any(p.grad is not None and not torch.isnan(p.grad).any()
                   for p in tr.parameters())
    check("torchrec 反向梯度存在无 NaN", has_grad)
    # int8 量化配置可构造
    q = build_embedding_table(1000, 8,
                              {"embedding_backend": "torchrec",
                               "torchrec_quant": "int8"}, name="trq")
    check("int8 量化表可构造", q.backend == "torchrec")
else:
    print("SKIP torchrec 可用分支（本机 fbgemm-gpu 不可用）")

print(f"\n共 {len(PASS)} 通过，{len(FAIL)} 失败")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
