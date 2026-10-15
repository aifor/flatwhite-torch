# GPU 环境验证 torchrec TBE 步骤

> 范围：把 `TorchRecEmbeddingBag`（`flatwhite_torch/embedding/torchrec_backend.py`）真正跑在 GPU 上。
> 本机（torch 2.14.1+cpu）CPU 环境无法运行 TBE：fbgemm-gpu 只有 CUDA wheel，`TORCHREC_AVAILABLE` 为 False 时测试自动 skip 并断言降级行为。以下全部是 GPU 机器操作。

## 1. 版本对齐表

torch / torchrec / fbgemm-gpu 必须同 CUDA 构建、版本互相匹配，错配装不上或导入失败。对应关系（发布线）：

| torch | torchrec | fbgemm-gpu | CUDA |
|-------|----------|------------|------|
| 2.4.x | 1.3.x | 1.3.x | 12.1 / 12.4 |
| 2.5.x | 1.4.x | 1.4.x | 12.1 / 12.4 |
| 2.6.x | 1.5.x | 1.5.x | 12.4 / 12.6 |
| 2.7.x | 1.6.x | 1.6.x | 12.6 / 12.8 |
| 2.8.x | 1.7.x | 1.7.x | 12.8 |

- 以实际需求的 torch 版本为基准：先 `pip install torch==<x.y.z>+cu<cuda>`（按 torch 官网 CUDA 对应版本），再装 **同 minor 版本** 的 `torchrec` 和 `fbgemm-gpu`。
- 本机记录：torch 2.14.1+cpu，torchrec 1.9.2 曾尝试安装，但 fbgemm-gpu 无 CPU 可用 wheel，TBE 无法导入。结论：torchrec 只能在 GPU 机器装，**不要在本机折腾**。

## 2. 安装步骤

```bash
# 1) 确认 NVIDIA 驱动 + CUDA
nvidia-smi

# 2) 装 torch（按官网 CUDA 版本选，如 cu126）
pip install torch==2.6.1+cu126 -f https://download.pytorch.org/whl/torch_stable.html

# 3) 装 torchrec + fbgemm-gpu，同 minor 版本（torch 2.6 -> 1.5）
pip install torchrec==1.5.0 fbgemm-gpu==1.5.0

# 4) 验证
python -c "
import torchrec
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from flatwhite_torch.embedding.torchrec_backend import TORCHREC_AVAILABLE
print('torchrec ok, TORCHREC_AVAILABLE =', TORCHREC_AVAILABLE)
assert TORCHREC_AVAILABLE
"
```

如果第 4 步断言失败，先看第 7 节排查，不要直接跑模型。

## 3. 跑测试的 torchrec 分支

```bash
cd /path/to/flatwhite-torch
python tests/test_torchrec_embedding.py
```

`TORCHREC_AVAILABLE=True` 时测试会自动执行第 5 分支（本机是 skip），断言：
- `backend == "torchrec"` 可实例化
- 前向形状正确、无 NaN
- 全 padding 样本输出全零（阈值 1e-5）
- 反向梯度存在且无 NaN
- int8 量化配置可构造

全部 PASS 才能继续。任何 FAIL 先按第 7 节排查。

## 4. 同权重 torch 后端 vs torchrec 后端前向对比

用同权重的 `SparseEmbedding`（torch）和 `TorchRecEmbeddingBag`（fp32）对比前向，确认 pooling 语义一致：

```python
import torch
from flatwhite_torch.embedding import build_embedding_table

B, L, buckets, dim = 64, 20, 10000, 16
torch.manual_seed(0)
ids = torch.randint(1, buckets, (B, L))          # id=0 留作 padding
# 随机塞 padding
ids[torch.rand(B, L) < 0.2] = 0

cfg_torch = {"embedding_backend": "torch"}
cfg_tr = {"embedding_backend": "torchrec", "torchrec_device": "cuda",
          "torchrec_quant": "fp32"}

torch.manual_seed(42)
t = build_embedding_table(buckets, dim, cfg_torch, name="cmp")
torch.manual_seed(42)
tr = build_embedding_table(buckets, dim, cfg_tr, name="cmp")

# 拷贝权重到 torchrec 表
with torch.no_grad():
    for (n1, p1), (n2, p2) in zip(
            t.named_parameters(), tr.named_parameters()):
        if "weight" in n1 and p1.shape == p2.shape:
            p2.copy_(p1)

out_t, out_tr = t(ids), tr(ids.cuda() if torch.cuda.is_available() else ids)
d = (out_t.cpu() - out_tr.cpu()).abs()
print("max_diff:", d.max().item(), "mean_diff:", d.mean().item())
assert d.max() < 1e-4, "torch vs torchrec 前向不一致，检查 pooling/权重拷贝"
```

容差建议：
- fp32 + CPU/GPU 一致性：`max_diff < 1e-4`（padding 导致的 mean pooling 分母语义是主要风险点，阈值放宽但零样本必须严格为 0）
- 同侧两次前向：`max_diff == 0`（必须位一致）
- 如果 `d.max()` 在 1e-4~1e-3：先确认 padding 行的 length 是否把 padding 正确剔除（本实现按 `ids != padding_idx` 推导 lengths），再查权重拷贝是否漏了某张表

## 5. int8 量化精度抽查

```python
cfg_int8 = {"embedding_backend": "torchrec", "torchrec_device": "cuda",
            "torchrec_quant": "int8"}
tr8 = build_embedding_table(buckets, dim, cfg_int8, name="cmp8")
with torch.no_grad():  # 同样方式拷贝权重
    for (n1, p1), (n2, p2) in zip(
            t.named_parameters(), tr8.named_parameters()):
        if "weight" in n1 and p1.shape == p2.shape:
            p2.copy_(p1)

out8 = tr8(ids.cuda())
d8 = (out_t.cpu() - out8.cpu()).abs()
print("int8 max_diff:", d8.max().item(), "mean_diff:", d8.mean().item())
rel = d8.max() / out_t.abs().max().clamp_min(1e-6)
print("relative max_diff:", rel.item())
assert rel < 0.05, "int8 量化相对误差超过 5%，排查校准或改用 fp16"
```

合格线：
- int8：相对最大误差 `< 5%`（按输出幅值归一）；超限先换 fp16，再不行就是该特征分布不适合量化
- fp16：`max_diff < 1e-3`
- 抽查数据用真实特征分布，不要用纯随机 id：取线上抽样 batch（含真实 padding 比例和长尾 id），否则 int8 误差被低估

## 6. 多卡分片 smoke（torchrun + EmbeddingBagCollectionSharder）

单表上多卡用 `EmbeddingBagCollectionSharder` 做表级分片（shard_by_table 或 shard_by_row）：

```bash
torchrun --nproc_per_node=2 smoke_shard.py
```

`smoke_shard.py` 要点：

```python
import torch.distributed as dist
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.storage_reservations import (
    HeuristicalStorageReservation)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.model_parallel import DistributedModelParallel

def main():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ebc = ...  # 同第 4 节构建 fp32 EBC，device=cpu 先放 CPU
    planner = EmbeddingShardingPlanner(
        topology=Topology(local_world_size=2, compute_device="cuda"),
        storage_reservation=HeuristicalStorageReservation(),
    )
    plan = planner.collective_plan(ebc, [EmbeddingBagCollectionSharder()],
                                  dist.GroupMember.WORLD)
    model = DistributedModelParallel(ebc, device=torch.device("cuda"),
                                     plan=plan[""])
    # forward smoke：各 rank 同 batch，结果 gather 后对比单卡输出
    ...
```

smoke 合格标准：
- plan 能生成、无 OOM（大表优先 `shard_by_row`，小表 `shard_by_table`）
- 多卡前向 gather 结果与单卡 TBE 前向 `max_diff < 1e-5`（同 fp32、同一权重）
- `backward()` 各 rank 梯度聚合后无 NaN

注意：分片 smoke 只验证工程链路通（plan 可生成、前向一致、梯度可回传），不做性能基准；吞吐/QPS 压测是上线前独立环节。

## 7. 常见失败排查

| 现象 | 原因 | 处理 |
|------|------|------|
| `pip install fbgemm-gpu` 找不到版本 | torch minor 版本与 wheel 构建版本不匹配 | 先装对 torch CUDA 版，再装同 minor 的 fbgemm-gpu；查 `https://download.pytorch.org/whl/` |
| `import torchrec` 报 `undefined symbol` | torch / fbgemm-gpu CUDA 构建不一致 | 重装三件套到同一 CUDA 行（如都 cu126），删干净 `pip uninstall torchrec fbgemm-gpu torch` 再装 |
| `TORCHREC_AVAILABLE=True` 但前向 hang | NCCL / GPU 不可见 | `nvidia-smi` 确认卡，`CUDA_VISIBLE_DEVICES` 别设错；单卡先跑 `device=cuda:0` |
| torchrec 前向与 torch 后端 max_diff > 1e-4 | lengths 推导语义或权重拷贝漏表 | 查 padding 行 length 是否剔除 padding；打印两边 `named_parameters()` 逐张表对齐后再拷贝 |
| int8 相对误差 > 5% | 长尾分布量化失真 | 换 fp16；或 int8 只用于推理、训练保持 fp32 |
| 多卡 plan 报 OOM | 单表太大、shard 策略不对 | 大表用 `shard_by_row`，调小 `batch_size`；`HeuristicalStorageReservation` 留足余量 |
| `EmbeddingBagConfig` 报 `pooling` 不支持 | torchrec 版本过旧 | 升级到与 torch 同 minor 的版本（MEAN pooling 需较新 torchrec） |
| 本机跑测试想看 torchrec 分支 | 不可能 | CPU 环境无 fbgemm-gpu，必须去 GPU 机器；本机只断言降级行为 |

## 8. 验证通过的交付物

GPU 机器上依次完成 3/4/5/6 节后，把以下内容回传：
1. `python tests/test_torchrec_embedding.py` 完整输出（全部 PASS）
2. 第 4 节脚本输出：fp32 max_diff / mean_diff
3. 第 5 节 int8 相对误差
4. 多卡 smoke 的 plan 摘要（每张表的 shard 策略）+ 多卡 vs 单卡 max_diff
5. 环境：`pip freeze | grep -iE "torch|fbgemm"` + `nvidia-smi` 截图/文本

只有 5 项齐全，才认为 torchrec 后端"已在 GPU 验证"，才能把生产配置切到 `embedding_backend: torchrec`。
