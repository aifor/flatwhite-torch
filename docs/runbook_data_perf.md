# 数据链路性能调优 runbook

本文档：DataLoader 预读取参数说明 + IO/预处理瓶颈判断方法 + TFRecord/Avro 说明。

## 1. 数据格式

| 格式 | parser | 说明 |
|---|---|---|
| parquet（默认） | `ParquetParser` | 列式存储；支持分区裁剪、投列裁剪、谓词下推；按 row group 分片 |
| TFRecord | `TFRecordParser` | 原 flatwhite 训练格式；纯 Python 实现（不依赖 tensorflow）；按文件分片 |
| 密文列 | `CipherParquetParser` | parquet + 列值级 AES-GCM 解密 |
| Avro | `AvroParser` | Avro 二进制容器；纯 Python 实现，零新增依赖；按文件分片 |

TFRecord 用法：

```python
from flatwhite_torch.train.dataloader import build_dataloader
loader = build_dataloader("configs/schema.yaml", "/data/tfrecord",
                          data_format="tfrecord", batch_size=1024)
```

`--data-format tfrecord` 也可直接传给 `train.py`。

### TFRecord 字段映射

默认映射：Example 内 key = schema 特征名，kind 按 value_type 推导
（string→bytes，int64→int，float32→float）；sparse/seq/dense 取多值，
identity/label 取单值。Example 内 key 不同时，在 schema YAML 里配：

```yaml
tfrecord_fields:
  user_id: {key: uid, kind: bytes}      # kind: bytes|int|float
  price:   {key: price, kind: float}
```

CRC 校验失败时的行为：`TFRecordParser(..., on_crc_error="raise"|"skip")`。
注意：长度头 CRC 损坏时无法定位下一条 record，skip 模式会直接停止读取
（数据区 CRC 损坏则只跳过该条）。

限制：TFRecord 是行式存储，无谓词下推/投列裁剪；`schema.filters` 对其无效
（parser 侧直接忽略，不报错）。

### Avro 说明

Avro 用法：`build_dataloader(..., data_format="avro")` 或
`train.py --data-format avro`。record 的 schema 从容器文件头自带，
无需额外配置；codec 支持 `null`/`deflate`，其他抛清晰错误；
sync marker 不匹配或文件截断抛 `ValueError`。

字段映射走 `schema.avro_fields`（YAML 可配，格式与 `tfrecord_fields`
一致，只是 `key` 换成 `field`）：

```yaml
avro_fields:
  user_id: {field: uid, kind: bytes}   # kind: bytes|int|float
```

限制：Avro 是行式存储，无谓词下推/投列裁剪；`schema.filters` 对其无效；
skip 语义不适用（sync 损坏即抛错，由上游保证文件完整）。
解码支持 record（含嵌套）/array/map/union/enum/fixed 及全部 primitive
类型；logical type 按底层类型解码。

## 2. DataLoader 预读取参数

`build_dataloader` / `build_from_schema` / `train.py` 均支持：

| 参数 | 默认 | 说明 |
|---|---|---|
| `prefetch_factor` | 2 | 每个 worker 预取的 batch 数（num_workers=0 时不可设） |
| `pin_memory` | 有 CUDA 则 True | 锁页内存，加速 host→device 拷贝；CPU 训练无意义 |
| `persistent_workers` | num_workers>0 则 True | worker 进程常驻，多 epoch 训练避免每轮 fork 开销 |
| `pin_memory_device` | "" | pin_memory 目标设备（如 `cuda:0`），多卡 pinned 内存亲和性 |

`train.py` CLI：`--prefetch-factor`、`--pin-memory`/`--no-pin-memory`、
`--persistent-workers`/`--no-persistent-workers`、`--pin-memory-device`。

## 3. 瓶颈判断与调优

先看现象（`nvidia-smi` / 训练日志的 batch 间隔）：

- **GPU 利用率低、batch 间隔抖动大**：大概率数据供给跟不上。
  1. 先加 `num_workers`（4→8→16），看 GPU 利用率是否回升；
     到 ~16 还不见好转就不是 worker 数量问题。
  2. 再加 `prefetch_factor`（2→4），掩盖单 batch 读取抖动。
  3. `batch_rows`（parser 单次读的行数，默认 4096）调大到 16384，
     减少 IO 请求次数；parquet 场景同时把 `row_groups_per_task` 调大，
     让每个 plan 单元一次读多个 row group。
- **worker CPU 打满、GPU 还是饿**：瓶颈在 CPU 预处理
  （`transforms` 的哈希/parse_seq），不是 IO。
  1. `num_workers` 继续加（预处理是 CPU 密集，可超配到 2x 核心数试试）。
  2. 检查是否有重型 transform（如大序列 max_len 过大），从 schema 侧裁剪。
- **首个 epoch 慢、后面正常**：`persistent_workers=True` 已默认开；
  若仍慢，检查是否每个 epoch 重建了 DataLoader（应该只建一次）。

典型起点（单机 8 卡、parquet）：

```
--num-workers 8 --prefetch-factor 2 --batch-size 4096
```

TFRecord 场景：文件数 >> worker 数时分片才均衡；小文件很多时把
`row_groups_per_task`（语义为 files_per_task）调大，如 4~8，
减少 plan 单元数量。

## 4. 相关代码位置

- `flatwhite_torch/io/tfrecord_parser.py`：TFRecord 读取 + Example 解析
- `flatwhite_torch/io/parquet_parser.py`：parquet 读取
- `flatwhite_torch/data/dataset.py`：`BaseIterableDataset`（多 worker 分片）
- `flatwhite_torch/train/dataloader.py`：`loader_kwargs` / `build_dataloader`
