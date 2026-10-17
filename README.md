# flatwhite-torch

FlatWhite 推荐训练框架的 PyTorch 迁移版。

原项目 `aifor/flatwhite` 是基于 TensorFlow（TFRecord / Avro 数据 + Keras 模型）
的推荐训练框架。本仓库是它的 PyTorch 重写：**parquet 数据 IO + torch
Dataset/DataLoader + nn.Module 模型**，迁移规划分四个阶段（见下）。

## 目录结构

```
flatwhite-torch/
├── flatwhite_torch/
│   ├── features/      # 框架无关的特征 schema 抽象
│   │   ├── schema.py      # FeatureSpec / LabelSpec / FeatureSchema
│   │   ├── transforms.py  # 连续特征变换（log/sigmoid/norm/...，对齐原 dense_deal_type）
│   │   └── config.py      # YAML -> FeatureSchema
│   ├── io/            # 数据解析器
│   │   ├── base_parser.py     # 抽象基类（对齐原 BaseDataParser 接口）
│   │   ├── parquet_parser.py  # pyarrow.dataset：分区裁剪/投列裁剪/谓词下推/按 row group 批读
│   │   └── tfrecord_parser.py # TFRecord：纯 Python 实现（不依赖 TF），按文件分片
│   │   └── avro_parser.py     # Avro 二进制容器：纯 Python 实现（零依赖），按文件分片
│   ├── data/          # torch 数据层
│   │   ├── dataset.py     # IterableDataset（多 worker 按 row group 分片）+ collate_batch
│   │   └── transforms.py  # pad_or_trunc / 稀疏 id 哈希（对齐原 base_dataparser 语义）
│   ├── embedding/     # 稀疏 embedding 后端（统一接口 + factory）
│   │   ├── base.py            # BaseEmbeddingTable 抽象接口
│   │   ├── factory.py         # build_embedding_table：torch/torchrec/dynamic/auto 选择
│   │   ├── torchrec_backend.py# TorchRecEmbeddingBag（TBE，需 GPU + fbgemm-gpu）
│   │   ├── dynamic.py         # DynamicEmbeddingTable：动态哈希表（20 亿 key 空间 + 按覆盖度裁剪）
│   │   ├── bi_encoder.py      # BiEncoderModel：HF 双向 encoder + pooling + projection + L2（EmbeddingGemma 类）
│   │   └── contrastive.py     # InfoNCE / HardNegativeMiner / ContrastiveTrainer / eval_retrieval
│   ├── models/        # 模型（nn.Module，统一走 models.registry.MODELS 注册）
│   │   ├── base.py    # ModelBase：取数/组装/linear 公共逻辑（Rank/Recall 基类继承它）
│   │   ├── registry.py# 注册机制：MODELS / LOSSES / OPTIMIZERS + YAML 驱动构建
│   │   ├── wdl.py     # 兼容 shim（实际实现见 rank/wdl.py）
│   │   ├── dssm.py    # 兼容 shim（实际实现见 recall/dssm.py）
│   │   ├── layers/    # 通用组件（由原 layers.py 单文件升级为包，旧 import 不变）
│   │   │   ├── activation.py   # Dice/PSwish/HSwish/Mish/Gelu2（移植 tl 语义）
│   │   │   ├── core.py         # DNN / SparseEmbedding / PredictionLayer
│   │   │   ├── interaction.py  # FM / CrossNet(vector+matrix) / CIN
│   │   │   ├── normalization.py# LayerNorm
│   │   │   └── sequence.py     # DIN attention 池化 / AUGRU / TransformerBlock / FGCNNLayer / CapsuleLayer / LabelAwareAttention / SDM 序列组件
│   │   ├── rank/      # 排序模型（tl/deepcxr）
│   │   │   ├── base.py    # RankModelBase：linear/embedding栈/DNN输入组装/序列helper
│   │   │   ├── wdl.py     # Wide & Deep（region gate + bias tower，移植原 wdl_v2.py）
│   │   │   ├── deepfm.py  # DeepFM（linear + FM + DNN）
│   │   │   ├── dcn.py     # DCN（CrossNet + DNN，可退化单分支）
│   │   │   ├── xdeepfm.py # xDeepFM（CIN + DNN + linear）
│   │   │   ├── autoint.py # AutoInt（自注意力交互 + DNN）
│   │   │   ├── fibinet.py # FiBiNET（SENet + 双线性交互 + DNN）
│   │   │   ├── nfm.py     # NFM（Bi-Interaction + DNN）
│   │   │   ├── pnn.py     # PNN（乘积层 + DNN）
│   │   │   ├── afm.py     # AFM（注意力 FM + linear）
│   │   │   ├── difm.py    # DIFM（双路输入感知因子）
│   │   │   ├── din.py     # DIN（目标 attention 激活行为序列）
│   │   │   ├── dien.py    # DIEN（GRU 抽取 + AUGRU/AGRU/AIGRU 演化）
│   │   │   ├── bst.py     # BST（Transformer 行为序列编码）
│   │   │   ├── dsin.py    # DSIN（会话内 attention + 会话间 BiGRU）
│   │   │   └── fgcnn.py   # FGCNN（CNN 特征生成 + DNN + linear）
│   │   ├── recall/    # 召回模型（tl/deepmatch）
│   │   │   ├── base.py       # RecallModelBase：双塔 embedding/序列工具
│   │   │   ├── dssm.py       # DSSM 双塔（移植原 deepmatch dssm.py）
│   │   │   ├── youtubednn.py # YouTubeDNN（用户塔 + item id 塔）
│   │   │   ├── mind.py       # MIND（动态路由多兴趣 + LabelAwareAttention）
│   │   │   ├── comirec.py    # ComiRec（SA/DR 两种兴趣抽取器）
│   │   │   ├── sdm.py        # SDM（长短期序列门控融合）
│   │   │   ├── fm.py         # FMRecall（embedding 求和 + 内积）
│   │   │   └── ncf.py        # NCF（GMF + MLP 融合）
│   │   └── multitask/ # 多任务（sharedbottom/mmoe/ple/esmm）
│   │       ├── base.py       # MultiTaskModelBase：多标签映射
│   │       ├── sharedbottom.py / mmoe.py / ple.py / esmm.py
│   ├── registry.py    # 兼容 shim（实际实现见 models/registry.py）
│   ├── gen/           # 生成式推荐（P0 生成式召回 / P1 DPO / P2 SLM LoRA / System-1 决策，见 docs/design_generative_rec.md）
│   │   ├── semantic_id.py # RQ-VAE / HierarchicalKMeans：item embedding -> semantic ID
│   │   ├── tiger.py       # GenerativeRetrieval：encoder-decoder 自回归生成 SID
│   │   ├── constrained.py # Trie + constrained beam search（保证生成合法 item）
│   │   ├── train_gen.py   # SFT 训练入口（复用 train/callbacks.py）
│   │   ├── lora_utils.py  # find_all_linear_names（P2 用）
│   │   ├── slm.py         # P2: SLMRecModel/SLMRecTrainer（HF+LoRA）
│   │   └── registry.py    # GEN_MODELS 独立注册表（签名与 MODELS 不同）
│   ├── export/        # 模型导出与推理加速
│   │   ├── __init__.py
│   │   ├── export.py      # DictBatchWrapper + export_torchscript / export_onnx
│   │   ├── tensorrt.py    # ONNX -> TensorRT engine（GPU 机器，需 --extra trt）
│   │   └── triton/        # Triton model repository 生成 + client 示例
│   ├── losses/        # 损失函数（移植原 loss_util.py 常用损失）
│   └── train/         # 训练入口
│       ├── dataloader.py  # schema -> DataLoader 组装
│       └── train.py       # 训练主循环骨架（含 DDP 说明）
├── configs/
│   ├── example_schema.yaml  # 示例特征配置
│   ├── example_model.yaml   # registry 驱动的训练配置（model/loss/optimizer）
│   ├── rank_deepfm.yaml     # DeepFM 示例配置
│   ├── rank_dcn.yaml        # DCN 示例配置
│   ├── rank_xdeepfm.yaml    # xDeepFM 示例配置
│   ├── rank_autoint.yaml    # AutoInt 示例配置
│   ├── rank_fibinet.yaml    # FiBiNET 示例配置
│   ├── rank_nfm.yaml        # NFM 示例配置
│   ├── rank_pnn.yaml        # PNN 示例配置
│   ├── rank_afm.yaml        # AFM 示例配置
│   ├── rank_difm.yaml       # DIFM 示例配置
│   ├── rank_din.yaml        # DIN 示例配置
│   ├── rank_dien.yaml       # DIEN 示例配置
│   ├── rank_bst.yaml        # BST 示例配置
│   ├── rank_dsin.yaml       # DSIN 示例配置
│   ├── rank_fgcnn.yaml      # FGCNN 示例配置
│   ├── recall_youtubednn.yaml  # YouTubeDNN 示例配置
│   ├── recall_mind.yaml        # MIND 示例配置
│   ├── recall_comirec.yaml     # ComiRec 示例配置
│   └── recall_sdm.yaml         # SDM 示例配置
└── tests/
    ├── make_synthetic_data.py  # 生成合成 parquet 测试数据
    ├── test_pipeline.py        # 端到端验证脚本（WDL/DSSM）
    ├── test_rank_models.py     # 第一批排序模型验证（registry/layers/deepfm/dcn/xdeepfm）
    ├── test_rank_models_batch2.py  # 第二批排序模型验证（6 模型+新算子）
    ├── test_rank_models_batch3.py  # 第三批序列模型验证（5 模型+序列算子）
    ├── test_recall_models.py   # 第四批召回模型验证（4 模型+胶囊/注意力算子）
    ├── test_multitask_models.py# 第五批多任务验证（4 模型+fm/ncf）
    ├── test_gen.py           # 生成式推荐 P0（RQ-VAE/Trie/生成式召回，10 项）
    ├── test_dien_auxloss.py    # DIEN auxiliary loss 验证（21 项）
    ├── test_export.py          # 导出验证（TorchScript/ONNX，14 项）
    └── test_cipher_parquet.py  # 密文列解析验证（19 项，密钥临时生成）
    └── test_tfrecord.py      # TFRecord 解析验证（编解码/CRC/端到端/parquet 一致性）
    └── test_avro.py          # Avro 解析验证（全类型 roundtrip/deflate/错误路径/parquet 一致性）
```

### 新旧路径对照表（架构重构后）

| 旧路径 | 新路径 | 说明 |
|--------|--------|------|
| `flatwhite_torch/registry.py` | `flatwhite_torch/models/registry.py` | 旧路径保留兼容 shim |
| `flatwhite_torch/models/wdl.py`（WideAndDeep 实现） | `flatwhite_torch/models/rank/wdl.py` | 旧路径保留兼容 shim；现继承 RankModelBase |
| `flatwhite_torch/models/dssm.py`（DSSM 实现） | `flatwhite_torch/models/recall/dssm.py` | 旧路径保留兼容 shim；现继承 ModelBase |
| —— | `flatwhite_torch/models/base.py` | 新建：ModelBase 统一基类 |

`from flatwhite_torch.models import WideAndDeep/DSSM`、
`from flatwhite_torch.registry import MODELS` 等旧导入全部继续可用。

## registry + YAML 驱动（新增）

搬新模型 = 三步：`models/rank/<x>.py`（或 recall/multitask）实现（构造签名 `(schema, config)`）
→ `@MODELS.register("<name>")` 注册 → 写个 YAML（如 `configs/example_model.yaml`）。
训练入口 `train/train.py` 只认注册名，不再按模型名硬编码：

    python -m flatwhite_torch.train.train --schema configs/example_schema.yaml \
        --data-root /data/train --train-config configs/example_model.yaml

损失（binary_ce/focal/bound_bce/mse/huber/inbatch_softmax）和
优化器（adam/adamw/sgd/adagrad）同样走 `LOSSES` / `OPTIMIZERS` 注册表。

## 迁移四阶段规划

| 阶段 | 内容 | 状态 |
|------|------|------|
| 1. IO 接口抽象 | `features/`：框架无关的特征 schema（sparse/dense/seq/identity），`io/base_parser.py` 抽象接口 | ✅ 已完成 |
| 2. parquet IO 先行 | `io/parquet_parser.py` + `data/`：分区裁剪、投列裁剪、谓词下推、row group 批读、多 worker 分片 | ✅ 已完成 |
| 3. 模型层迁移 | `models/`：WDL、DSSM；`losses/`：BCE/Focal/BoundBCE/MSE/Huber/InBatchSoftmax | ✅ 已完成（代表性模型） |
| 4. 训练入口重写 | `train/`：DataLoader 组装、训练主循环、DDP 分片说明 | ✅ 骨架已完成 |

原 TF 版中尚未迁移的部分：`avro_cypher` 密文特征链路、
大规模稀疏 embedding 的 torchrec 方案。TF 数值对齐见下节
"TF 数值对齐计划"（deepfm/dcn/xdeepfm/dssm/wdl[linear] 已对齐通过，
详见 docs/align_report.md）。
按"一个模型一个 PR"的方式逐个移植。

## parquet IO 设计

- **Schema 映射**：sparse 存 `list<int64>` / `list<string>`，dense 存
  `list<float>`，seq 存变长 `list<int64>`（读取后在 dataset 侧 pad/trunc），
  identity 存标量 `int64`。
- **分区裁剪**：hive 风格目录（`dt=2026-10-14/`），`plan_row_groups(partitions=...)`
  只扫描指定分区；原 flatwhite 的"日期通配"逻辑在这里落地。
- **投列裁剪**：只读 schema 定义的列，不读整行。
- **谓词下推**：`schema.filters`（如 `is_train == 1`）直接下推到 parquet 读取层；
  注意：过滤列必须是标量列（list 列不支持 `==` 谓词）。
- **按 row group 批读**：`plan_row_groups()` 返回 `[(文件, [row_group...])]` 计划，
  一次读一个或多个 row group；DataLoader 的每个 worker 按计划分片并行读。
- **CPU 预处理**：字符串 id 用稳定哈希（md5，跨进程一致）映射到
  `[0, hash_bucket)`；序列 `pad_or_trunc` 语义与原 `BaseDataParser._pad_or_trunc`
  一致（超长取前 N，不足尾部补 0）。

## 数据格式：parquet / TFRecord / Avro

| 格式 | parser | 分片 | 说明 |
|---|---|---|---|
| parquet（默认） | `ParquetParser` | row group | 列式；分区裁剪/投列裁剪/谓词下推 |
| TFRecord | `TFRecordParser` | 文件 | 原 flatwhite 训练格式；纯 Python 实现，不依赖 tensorflow |
| Avro | `AvroParser` | 文件 | Avro 二进制容器；纯 Python 实现，零新增依赖；record schema 从文件头自带 |

Avro 用法：`build_dataloader(..., data_format="avro")` 或
`train.py --data-format avro`。data_root 可以是目录或单个 `.avro` 文件。
codec 支持 `null`/`deflate`，其他抛错；sync marker 损坏或截断抛清晰错误。

字段映射走 `schema.avro_fields`（YAML 可配，格式与 `tfrecord_fields` 一致），
未配置走默认映射（field=特征名，kind 按 value_type 推导；
sparse/seq/dense 取多值，identity/label 取单值）：

```yaml
avro_fields:
  user_id: {field: uid, kind: bytes}   # kind: bytes|int|float
```

限制：行式存储，无谓词下推/投列裁剪；`schema.filters` 对 Avro 无效。
（注：第九批的 avro_cypher 只是列名映射语义，落在 parquet 上；
本节是 Avro 二进制容器格式本身。）

TFRecord 用法：`build_dataloader(..., data_format="tfrecord")` 或
`train.py --data-format tfrecord`。data_root 可以是目录或单个 `.tfrecord` 文件。

字段映射走 `schema.tfrecord_fields`（YAML 可配），未配置走默认映射
（key=特征名，kind 按 value_type 推导；sparse/seq/dense 取多值，
identity/label 取单值）：

```yaml
tfrecord_fields:
  user_id: {key: uid, kind: bytes}   # kind: bytes|int|float
```

CRC 校验：`TFRecordParser(..., on_crc_error="raise"|"skip")`。
限制：行式存储，无谓词下推；`schema.filters` 对 TFRecord 无效。

## DataLoader 预读取调优

`build_dataloader` / `build_from_schema` / `train.py` 支持：

| 参数 | 默认 | 说明 |
|---|---|---|
| `prefetch_factor` | 2 | 每个 worker 预取 batch 数 |
| `pin_memory` | 有 CUDA 则 True | 锁页内存加速 H2D 拷贝 |
| `persistent_workers` | num_workers>0 则 True | worker 常驻，多 epoch 免重启 |
| `pin_memory_device` | "" | 如 `cuda:0` |

`train.py` CLI：`--prefetch-factor`、`--pin-memory`/`--no-pin-memory`、
`--persistent-workers`/`--no-persistent-workers`、`--pin-memory-device`。
详细调优指南见 `docs/runbook_data_perf.md`。

## 快速开始

```bash
# uv 管理（推荐）：默认依赖 CPU 可用
uv sync
# 开发（含 pytest）
uv sync --extra dev
# GPU 机器：torchrec 大表 / TensorRT / tritonclient
uv sync --extra gpu        # torchrec+fbgemm-gpu，版本须与 torch 严格对齐
uv sync --extra trt        # TensorRT 导出（见下）
uv sync --extra serve      # tritonclient

# 说明：
# - 依赖 pin 到 2026-10-15 的 PyPI 最新稳定版，见 pyproject.toml；
#   升级用 `uv lock --upgrade` 整体刷新并重跑 tests/ 回归。
# - requires-python>=3.12（numpy 2.5.x 不再支持 3.10/3.11）。
# - uv.lock 未提交到仓库（体积超出推送通道单文件限制），
#   首次使用请 `uv lock` 生成；`requirements.txt` 已废弃，仅作对照。
# - [trt] extra 的 tensorrt 是 sdist stub，lock/安装时从 pypi.nvidia.com
#   下载数百 MB 二进制，网络受限的机器上 `uv sync` 会卡住，
#   此时用 `uv sync --frozen`（用已有 lock，不重新解析），
#   trt 相关请到 GPU 机器上装。

# 1. 生成合成测试数据
python tests/make_synthetic_data.py --out /tmp/fwtest

# 2. 跑端到端验证（parquet -> batch -> WDL/DSSM 前向 -> loss -> 反向）
python tests/test_pipeline.py --data-root /tmp/fwtest
# 2b. 跑排序模型验证（registry/layers/deepfm/dcn/xdeepfm）
python tests/test_rank_models.py --data-root /tmp/fwtest
# 2c. DIEN auxiliary loss / 导出验证（无需 parquet）
python tests/test_dien_auxloss.py
python tests/test_export.py
# 2d. 密文列 parquet 解析验证（19 项，密钥临时生成）
python tests/test_cipher_parquet.py

# 3. 训练（单机）
python -m flatwhite_torch.train.train \
    --schema configs/example_schema.yaml \
    --data-root /tmp/fwtest \
    --model wdl --epochs 3 --batch-size 1024

# 分布式
torchrun --nproc_per_node=8 -m flatwhite_torch.train.train \
    --schema configs/example_schema.yaml --data-root /data/train \
    --model wdl --distributed
```

## 模型说明

### WideAndDeep（`models/wdl.py`）

移植原 `modular/modelv2/custom/wdl_v2.py` 的 WDLV2：

- `linear_features`：wide 部分（稀疏 id 查标量权重 + 连续特征线性加权求和）
- `dnn_features`：deep 部分（sparse embedding concat dense -> DNN）
- `region_number=2`：两个 linear learner 打分 + softmax，得到 wide/deep 的加权系数
- `bias_features`（可选）：bias tower，小 DNN 的 logit 直接相加
- 输出 `{"logit", "prob", "region_score"}`，训练用 logit + BCE，推理用 prob

### DSSM（`models/dssm.py`）

移植原 `tl/deepmatch/models/dssm.py`：

- `user_features` / `item_features` 分别走 user/item 双塔，输出 L2 归一化向量
- `loss_type="softmax"`：batch 内 softmax（InfoNCE），见 `losses.inbatch_softmax_loss`
- `loss_type="logistic"`：内积 / temperature 后接 sigmoid 二分类
- `encode_user` / `encode_item` 可独立调用，用于推理时向量导出

### 第一批排序模型（`models/rank/`）

移植原 `tl/deepcxr` 第一批（特征交互经典三件套），统一继承 `RankModelBase`
（构造签名 `(schema, config)`，`forward(batch)` 返回 `{"logit", "prob"}`）：

- `deepfm`（`rank/deepfm.py`）：linear + FM 二阶交叉 + DNN，`fm_features`
  指定参与显式交叉的特征（默认 = dnn 非 dense 特征）
- `dcn`（`rank/dcn.py`）：CrossNet（vector/matrix 参数化，`cross_num` 层）
  + DNN，可退化为 only-cross / only-deep
- `xdeepfm`（`rank/xdeepfm.py`）：CIN（`cin_layer_size`/`cin_split_half`）
  + DNN + linear，cin 为空时退化为 linear + DNN

通用组件在 `models/layers/`：`FM` / `CrossNet` / `CIN`（interaction.py，
与原 TF 实现逐行对照过的语义）、`Dice` / `PSwish` / `HSwish` / `Mish`
（activation.py）、DIN attention 池化（sequence.py）。
tl 的 `estimator/`（TF estimator 绑定）、`feature_column.py`（TF 语义）、
`contrib/rnn.py`（torch 原生覆盖）不迁移。

验证：`python tests/test_rank_models.py --data-root /tmp/fwtest`（registry
构建、layers 算子单元、三个模型前向+反向、DCN/xDeepFM 退化形态）。

### 第二批排序模型（`models/rank/`）

移植原 `tl/deepcxr` 第二批，同样继承 `RankModelBase` + `@MODELS.register`：

- `autoint`（`rank/autoint.py`）：多头自注意力交互层（`att_layer_num` /
  `att_embedding_size` / `att_head_num` / `att_res`）+ DNN，att 为空时只有 deep
- `fibinet`（`rank/fibinet.py`）：SENet 特征加权 + 双线性交互
  （`bilinear_type`: all/each/interaction，`reduction_ratio`）+ DNN
- `nfm`（`rank/nfm.py`）：Bi-Interaction 池化（`bi_dropout`）+ DNN
- `pnn`（`rank/pnn.py`）：乘积层（`use_inner` / `use_outer`，
  `kernel_type`: mat/vec/num）+ DNN；原实现无 linear 部分，保持一致
- `afm`（`rank/afm.py`）：注意力 FM（`attention_factor` / `afm_dropout`），
  `use_attention=false` 时退化为标准 FM
- `difm`（`rank/difm.py`）：双路输入感知因子 `m_vec + m_bit` 同时加权
  linear 侧与 FM 侧

新补的通用算子都在 `models/layers/interaction.py`：
`BiInteractionPooling` / `InteractingLayer` / `SENETLayer` /
`BilinearInteraction` / `InnerProductLayer` / `OuterProductLayer` /
`AFMLayer`。

验证：`python tests/test_rank_models_batch2.py --data-root /tmp/fwtest`
（registry 构建、算子单元+公式断言、六个模型前向+反向、退化形态）。

### 第三批序列模型（`models/rank/`）

移植原 `tl/deepcxr/models/sequence/` + `models/fgcnn.py`，同样继承
`RankModelBase` + `@MODELS.register`。序列输入约定：`sequence_features`
指定行为序列特征名（SEQ 类型），`target_features` 指定目标特征名
（其 embedding 做 attention query），batch key 为 `seq:<name>` /
`seq:<name>:mask`（1=有效，0=padding）：

- `din`（`rank/din.py`）：DIN，目标 attention 激活行为序列
  （`att_hidden_units` / `att_activation`），hist 拼进 DNN
- `dien`（`rank/dien.py`）：DIEN，GRU 兴趣抽取 + 兴趣演化
  （`gru_type`: GRU / AUGRU / AGRU / AIGRU，`gru_hidden_dim`）；
  auxiliary loss 见"第六批"（`use_aux_loss` + `neg_<seq>` 负采样特征）
- `bst`（`rank/bst.py`）：BST，目标拼到序列首位 -> Transformer 编码
  （`transformer_num` / `att_head_num`）-> 取目标位置输出
- `dsin`（`rank/dsin.py`）：DSIN，`session_features` 为按时间顺序的多个
  SEQ 特征；会话内 Transformer + attention -> 会话间 BiGRU ->
  attention；空 session 自动置零，不出 NaN
- `fgcnn`（`rank/fgcnn.py`）：FGCNN，CNN 在 fm embedding 栈上生成组合
  特征（`conv_kernel_width` / `conv_filters` / `new_maps` /
  `pooling_width`，四个 list 等长，池化后高度不能归零）+
  pairwise 内积 + DNN + linear

新补的通用组件都在 `models/layers/sequence.py`：`AUGRUCell` / `AUGRU`
（padding 步不更新隐状态）、`TransformerBlock`（可学习位置编码 +
多头自注意力，padding mask 全 True 保护）、`FGCNNLayer`
（conv -> tanh -> pooling -> 1x1 重组，逐层收集新特征，
`output_dim` 属性供组装 DNN）。另：`Dice` 激活已支持 N-D 输入
（attention MLP 是 3D 的）。

验证：`python tests/test_rank_models_batch3.py --schema
configs/example_schema.yaml`（registry 构建、AUGRU mask 正确性、
Transformer padding 隔离、FGCNN 输出维度、padding 位 attention
权重为 0、五个模型前向+反向、DIEN 四种 gru_type、DSIN 空 session、
DIN 双序列）。

### 第四批召回模型（`models/recall/`）

移植原 `tl/deepmatch/models/`，统一继承 `RecallModelBase`
（构造签名 `(schema, config)`，双塔 `encode_user` / `encode_item`
独立导出，`forward(batch)` 返回 `{"user_vec", "item_vec", "score"}`，
训练用 `losses.inbatch_softmax_loss` 做 batch 内 softmax）：

- `youtubednn`（`recall/youtubednn.py`）：用户画像 + 行为序列
  （masked mean pooling）+ 连续特征 -> DNN -> L2 归一化；
  item 塔为单个 item id embedding（原实现要求只能 1 个 item 特征）
- `mind`（`recall/mind.py`）：行为序列 -> `CapsuleLayer` 动态路由
  聚成 k_max 个兴趣 -> 拼用户其他特征 -> DNN ->
  `LabelAwareAttention`（目标 item 为 query，`p` 锐化指数）；
  `dynamic_k` 按 log2(hist_len+1) 自适应兴趣数；
  `encode_user_interests` 导出 (B, K, D) 供多路 ANN 召回
- `comirec`（`recall/comirec.py`）：`interest_extractor` 可选
  `sa`（位置编码 + 自注意力加权）或 `dr`（动态路由），
  其余与 MIND 相同
- `sdm`（`recall/sdm.py`）：prefer 长期序列 query attention +
  short 短期序列（Dense -> 多层 GRU 残差 -> 因果多头自注意力 ->
  UserAttention），门控融合后 L2 归一化；item 向量维度 = units

新补的通用组件都在 `models/layers/sequence.py`：`CapsuleLayer` /
`squash` / `LabelAwareAttention` / `adaptive_interest_num` /
`mask_user_embedding`（MIND/ComiRec）、`SinusoidalPositionEncoding`
（ComiRec-SA）、`QueryAttentionPooling` / `UserAttention` /
`SelfMultiHeadAttention`（因果 + LayerNorm）/ `DynamicMultiRNN`
（多层 GRU + 残差 + pack_padded）（SDM）。

验证：`python tests/test_recall_models.py`（70 项：registry 构建、
胶囊/squash/label-attention 算子单元、四模型前向+反向+L2 归一化、
双塔独立导出、dynamic_k mask、in-batch softmax 反向）。

### 第五批多任务模型（`models/multitask/`）+ 召回补齐

移植原 `tl/deepcxr/models/multitask/`，统一继承 `MultiTaskModelBase`
（`RankModelBase` 子类，构造签名 `(schema, config)`；`forward(batch)`
返回 `{task: prob, f"{task}_logit": logit}`）：

- `sharedbottom`：共享 bottom DNN + 各任务独立 tower + 输出头
- `mmoe`：`num_experts` 个 expert DNN + 每个任务独立 gate
  （softmax）加权融合 + tower
- `ple`：`num_levels` 层 CGC；每层任务特定 expert + 共享 expert，
  任务门融合（本任务 expert + 共享 expert），非最后一层另有
  共享门输出给下一层
- `esmm`：CTR/CVR 双 tower，`pCTCVR = pCTR * pCVR` 全空间建模；
  要求恰好 2 个 binary 任务；CVR tower 只通过 CTCVR 乘积间接学到

多标签数据约定：主标签走 `batch["label"]`，其余任务标签列在
schema 里声明为 `extra_labels`（见 `configs/example_schema.yaml`
的写法），数据链路拼成 `batch["label:<name>"]`；模型用
`task_labels(batch)` 按 `task_label_names` 取出各任务标签。

多任务 loss：`losses.MultiTaskLoss`（`LOSSES` 注册名 `multitask`）：
按 `task_loss_weights` 加权求和，支持 `use_uncertainty=True`
的不确定性加权；ESMM 的 ctcvr 输出是概率而非 logit，用
`prob_tasks=["ctcvr"]` 走 BCE 形式。

召回补齐（`models/recall/`）：
- `fm_recall`：user 侧各稀疏特征 embedding 求和 -> L2 归一化，
  内积 / temperature 打分；支持 logistic / softmax
- `ncf`：GMF（逐元素相乘）+ MLP（拼接进 DNN）融合；两侧 GMF
  总维度自动对齐；最后有融合层故非严格双塔，`encode_user` /
  `encode_item` 返回拼接表示（近似，供 ANN 导出）

验证：`python tests/test_multitask_models.py`（80 项：registry 构建、
四模型前向+反向、加权 loss 手工验算、uncertainty 模式、ESMM
`pCTCVR=pCTR*pCVR` 数值断言、回归任务类型、fm L2 归一化 +
in-batch softmax 反向、ncf 前向反向+独立导出、extra_labels
端到端数据链路）。

## 已知限制 / 风险

1. 大规模稀疏 embedding：已接入 `flatwhite_torch/embedding/` 统一后端
   （见下节"embedding 后端选择"）；亿级表需 GPU + torchrec + fbgemm-gpu。
2. 密文特征链路：已迁移为列值级 AES-GCM 方案（见下节"密文链路"）；
   与原库语义不同，需要数据侧配合重写。
3. 原 TF 图模式中的 `tf.cond` 等动态逻辑，移植到 torch 时需逐个检查语义。
4. 每个新移植的模型上线前必须做数值对齐和线上 metric 灰度对比（见下节
   "TF 数值对齐计划"）。

### 第九批：密文列 parquet 解析

## 密文链路

`flatwhite_torch/io/` 提供列值级密文方案：

- `cipher.py`：`KeyProvider` 密钥提供者抽象（`EnvKeyProvider` 环境变量 /
  `FileKeyProvider` 密钥文件 / `DictKeyProvider` 仅测试用）+
  AES-GCM 单值加解密（`encrypt_value`/`decrypt_value`，
  输出 `nonce(12B) || ciphertext || tag(16B)` 存 parquet binary 列）。
  密钥绝不进代码、日志和异常信息。
- `cipher_parquet_parser.py`：`CipherParquetParser(ParquetParser)`，
  投列读取后、batch 组装前解密密文列，是 `ParquetParser` 的直接替换
  （`data.Dataset` 无需改动）。解密失败策略 `on_decrypt_error`：
  `raise`（默认）/ `skip`（丢行）/ `null`（置 None）。

```python
parser = CipherParquetParser(
    schema, data_root,
    cipher_columns={"secret": {"key_id": "k1"}},   # 列名 -> key_id
    key_provider=EnvKeyProvider(),                 # FLATWHITE_CIPHER_KEY_K1
    on_decrypt_error="raise",
)
```

限制：密文列不支持按明文谓词下推（filter 只能作用于明文列）。

### 从 avro_cypher 迁移的操作步骤

原库语义（`data_io/avro_cypher_dataparser.py`）：
cipher 只是**列名级映射**——开启时 Hive 表特征列名为
`cipher_prefix + 原列名`（label 列不加密），真正的加解密在数仓层，
parser 里没有任何密码学代码。

迁移到本方案需要数据侧配合（语义变更）：

1. 数仓侧：对需要加密的列，用 `encrypt_value`（或等价 AES-GCM 实现）
   逐值加密后写成 parquet binary 列（列名保持原特征名即可，不再需要前缀）。
2. 密钥分发：把 base64 密钥放到训练环境的 `FLATWHITE_CIPHER_KEY_<KEY_ID>`
   环境变量，或 600 权限的密钥文件（`FileKeyProvider`）。
3. 训练侧：`ParquetParser` 换成 `CipherParquetParser`，配置
   `cipher_columns` 映射；`Dataset`/`DataLoader` 其余不动。
4. 验证：先用 `tests/test_cipher_parquet.py` 的方式造小规模加密数据
   跑通解密，再切全量。

### 第八批：torchrec 大规模 embedding 集成

## embedding 后端选择

`flatwhite_torch/embedding/` 提供统一接口 `BaseEmbeddingTable`
（`forward(ids, lengths)`，masked mean pooling，padding_idx=0 不参与），
所有模型经 `build_embedding_table(num_buckets, dim, config, name)` 构造，
后端按配置选择：

| `embedding_backend` | 行为 |
|---|---|
| `torch` | 强制 nn.Embedding（原 `SparseEmbedding` 语义） |
| `torchrec` | 强制 torchrec `EmbeddingBagCollection`（TBE，MEAN pooling）；不可用时按 `torchrec_fallback` 降级（默认 true，警告）或报错 |
| `dynamic` | 强制动态哈希表（见下节）：key 空间无界、存储稀疏、可按覆盖度裁剪 |
| `auto`（默认） | `hash_bucket >= torchrec_min_buckets`（默认 1e6）且 torchrec 可用时用 torchrec，否则用 torch；不自动选 dynamic |

相关配置项：`torchrec_min_buckets`、`torchrec_fallback`、
`torchrec_quant`（fp32/fp16/int8）、`torchrec_device`（cpu/cuda）、
`dynamic_init_capacity`（默认 1024）、`dynamic_init_std`（默认 0.01）。
示例见 `configs/embedding_torchrec.yaml`、`configs/embedding_dynamic.yaml`。

默认行为与原来完全一致：小表走 nn.Embedding，旧权重、旧测试不受影响。
注意切换后端后 `state_dict` 结构不同（TBE 为分表结构），权重不可直接迁移，
需重新初始化或写映射脚本。

## embedding 模型训练（EmbeddingGemma 类）

`flatwhite_torch/embedding/bi_encoder.py` + `contrastive.py`：文本向量模型的
训练与优化（调研见 `docs/research_embedding_models.md`，GPU 流程见
`docs/runbook_embedding_train.md`）。

```python
from flatwhite_torch.embedding.bi_encoder import BiEncoderModel, MatryoshkaHead
from flatwhite_torch.embedding.contrastive import (
    InfoNCELoss, HardNegativeMiner, ContrastiveTrainer, eval_retrieval)

# 双向 encoder + mean pooling + projection + L2（对齐 EmbeddingGemma-2 做法）
model = BiEncoderModel.from_pretrained("google/embeddinggemma-2", pooling="mean")
vecs = model.encode(["query: 手机", "query: 电脑"])          # (2, 768) numpy

# Matryoshka 多粒度：一次训练，推理按需截断
mrl = MatryoshkaHead([128, 256, 512, 768])
small = MatryoshkaHead.truncate(vecs_torch, 256)              # (N, 256)

# 对比训练：InfoNCE（in-batch 负样本 + 显式 hard negatives）
trainer = ContrastiveTrainer(model, InfoNCELoss(temperature=0.05),
                             optimizer, device="cuda", grad_accum_steps=8)

# 难负例挖掘：当前模型 ANN 检索 top-K 去正例
miner = HardNegativeMiner(model)
neg_idx = miner.mine(queries, corpus, positive_idx, top_k=50, num_neg=7)

# 离线评估
metrics = eval_retrieval(q_emb, item_emb, ground_truth, ks=(1, 5, 10))
```

与现有召回打通：`model.as_dual_encoder()` 得到 `encode_user/encode_item`
adapter，可直接复用 `losses.inbatch_softmax_loss` 与向量导出流程。
依赖只有 `[gen]` extra 已有的 transformers，不引入 sentence-transformers。

### torchrec 部署要求

- 环境：GPU 机器，`pip install torchrec fbgemm-gpu`（版本与 torch 对齐，
  如 torch 2.x 配 torchrec 1.x 同 minor 版本）；
- 量化：大表建议 `torchrec_quant: int8`（推理）或 fp16（训练），省显存；
- 分布式：多卡时用 torchrec 的 `EmbeddingBagCollectionSharder` 做表分片，
  配合 DDP/`torchrun`，`train/train.py` 的 DDP 说明同样适用；
- 本机 CPU 说明：fbgemm-gpu 官方 wheel 为 CUDA 构建，CPU 环境无法运行 TBE；
  因此 torchrec 分支代码按官方 API 编写但未在本机实测，
  `tests/test_torchrec_embedding.py` 在 torchrec 不可用时自动 skip 并断言降级行为，
  上 GPU 环境后请先跑该测试的 torchrec 分支验证。

### 动态哈希 embedding（dynamic 后端）

对应原库 `tl/deepcxr/layers/dy_embedding.py` 的动态 embedding 语义
（TFRA dynamic embedding：无哈希冲突、按需分配）的 torch 版实现，
见 `flatwhite_torch/embedding/dynamic.py`。

| 维度 | torch | torchrec | dynamic |
|---|---|---|---|
| key 空间 | `hash_bucket` 截断（有冲突） | 无界 | 无界（int64 原始 id） |
| 存储 | 固定 `num_buckets × dim` | 固定表（可分片/量化） | 稀疏：只存见过的 key |
| 增长 | 不支持 | 不支持 | 容量满翻倍扩容 |
| 裁剪 | 不支持 | 不支持 | `prune(min_freq)` / `prune(keep_ratio)` 按覆盖度裁剪 |
| CPU 可用 | 是 | 否（需 fbgemm-gpu） | 是 |
| 梯度 | 稠密 | 稀疏（TBE） | 稀疏（`sparse=True`，配 SparseAdam） |

核心语义：
- 训练时 unseen key 自动分配新行（Rust 哈希表映射，见下；
  无编译环境时降级为 C++/Python dict，行为一致），batch 内 `torch.unique`
  去重后批量查/插；频次按训练 forward 累加；
- `freeze()` 后转推理：unseen key 映射为零向量，不再分配；
  `eval()` 模式同样不分配；
- 推理裁剪流程：`freeze()` → `prune(min_freq=5)`（或 `keep_ratio=0.8`）
  → `export_mapping("mapping.json")` 供 serving → `save("table.pt")`；
- 扩容会替换底层参数对象：训练中途扩容后需重建优化器
  （建议把 `dynamic_init_capacity` 设大，或只在 warmup 期让表增长）。

测试见 `tests/test_dynamic_embedding.py`（41 项，走 rust 路径）、
`tests/test_dynamic_rust.py`（三实现一致性 + 性能对比，17 项）与
`tests/test_dynamic_cpp.py`（C++/dict 双实现一致性 + 性能对比，20 项）。

#### 哈希表扩展：Rust（默认优先）/ C++ / dict 三实现

`dynamic` 后端的 key→行号映射有三实现，`dynamic_backend: auto`
（默认）按 rust > cpp > python 自动选择；也可强制指定
`rust` / `cpp`（缺失则报错）/ `python`。

**Rust 实现**（`flatwhite_torch/embedding/rsrc/`，PyO3 + maturin）：
用 `std::collections::HashMap`（底层即 hashbrown SwissTable，
久经考验，无手写 unsafe）；批量接口走 numpy 零拷贝；
`entry` API 保证每个 key 只哈希一次。单线程假设（误用会直接
panic，fail-fast）。

```bash
# 1. 装 Rust 工具链（一次）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
# 2. 装 maturin（进项目 venv）
~/workspace/fw-venv/bin/pip install maturin
# 3. 构建并安装扩展
cd flatwhite_torch/embedding/rsrc
export PATH="$HOME/.cargo/bin:$PATH" VIRTUAL_ENV=~/workspace/fw-venv
~/workspace/fw-venv/bin/maturin develop --release
# Rust 单测：cargo test --release（6 项：高冲突/i64 边界/频次/clear）
```

**C++ 实现**（`flatwhite_torch/embedding/csrc/`，保留备用）：
自研开放寻址哈希表，线性探测 + splitmix64，纯 C++20 无外部依赖。

```bash
cd <repo> && python setup.py build_ext --inplace   # 需 torch + g++
# 产物：flatwhite_torch/embedding/_dyn_emb*.so（已加入 .gitignore，不进 git）
```

- 降级链：rust 扩展 import 失败 → 自动试 C++ → 再失败则 Python dict，
  三实现 API 与数值行为完全一致（`tests/test_dynamic_rust.py` 逐项对过）；
- 实测（本机 CPU，10 万 key，**纯 map 操作**）：
  | 实现 | 插入 | 查询均值 | vs python |
  |---|---|---|---|
  | python dict | 0.10s | 0.040s | x1 |
  | C++ | 0.02s | 0.002s | 插入 x6 / 查询 x20 |
  | Rust | 0.014s | 0.003s | 插入 x7 / 查询 x12 |
  （端到端 forward 含 torch.unique/embedding gather 开销时，三实现差距缩小：
  插入 rust 0.08s / cpp 0.10s / python 0.22s；瓶颈不在 map 而在 forward 本身）
- 限制：哈希表本身单线程；训练中途扩容仍需重建优化器（见上）。

### 第六批：DIEN auxiliary loss + 模型导出

DIEN auxiliary loss（对齐原 `tl/deepcxr/models/sequence/dien.py`
`use_negsampling` 语义）：
- 开关：`use_aux_loss`（默认 False，关闭时行为与旧版完全一致）、
  `aux_loss_weight`（默认 1.0）
- 数据约定：schema 中为每个 `sequence_features` 声明同名的负采样
  序列特征（`neg_<seq_name>`，SEQ 类型），数据链路自动解析为
  `batch["seq:neg_<name>"]`，无需改代码
- 机制：兴趣抽取 GRU 的 t 时刻隐状态经 `AuxiliaryNet`
 （MLP[100,50,1]+sigmoid）预测 t+1 时刻正/负样本匹配概率，
  `dien_aux_loss` 监督兴趣表示；forward 返回 `out["aux_loss"]`
- 训练：损失用 `bce_with_aux`（`LOSSES` 注册名），train 循环自动把
  `out["aux_loss"]` 按 `aux_loss_weight` 并入主损失；
  `aux_loss_weight=0` 或无 aux_loss 时退化为普通 BCE

模型导出（`flatwhite_torch/export/`）：
- `export_torchscript(model, sample_batch, path, method="trace"/"script",
  forward_fn=None)`：dict-batch 经 `DictBatchWrapper` 打包成 tuple
  输入；`forward_fn="encode_user"/"encode_item"` 可单独导出双塔
  （离线建 ANN 索引用）
- `export_onnx(..., dynamic_axes=None)`：默认 batch 维动态，序列变长
  通过 `dynamic_axes={"seq:click_seq": {1: "seq_len"}}` 指定；
  trace 会剪掉模型未使用的输入（如 `sparse:*:len`、`label`），
  推理时按 ONNX session 的实际输入名喂数据
- 注意：DIEN 这类有 pack/pad 数据依赖控制流的序列模型，trace
  可能失真，导出建议用 `method="script"` 或直接部署 torch 模型

### 推理加速：TensorRT + Triton

- `export.tensorrt.export_to_tensorrt(model, sample_batch, engine_path,
  fp16=True, min/opt/max_batch=...)`：torch → ONNX → TensorRT engine，
  动态 batch 走 optimization profile 三档；`load_tensorrt_engine(path)`
  返回推理封装（需 pycuda）。GPU 机器执行，`uv sync --extra trt`。
- `export.triton.gen_model_repo(...)`：生成标准 Triton model repository
  （`models/<name>/{config.pbtxt,1/model.onnx|model.plan}`），config.pbtxt
  的 input/output dims/dtype 可从 sample_batch 自动推导
  （`io_from_sample_batch`），backend 二选一 onnxruntime/tensorrt。
  本机 CPU 可生成，无需 server。
- `export.triton.triton_client_example`：tritonclient HTTP/gRPC 推理示例。
- 完整上线流程见 `docs/runbook_triton_deploy.md`（ckpt → 导出 →
  生成 repo → tritonserver 启动 → 压测要点）。

### 推理 / 训练框架：predict + callback + metric + tensorboard

- 推理（`flatwhite_torch/infer/`）：`Predictor.from_checkpoint(model_name,
  ckpt, schema, config)` / `from_model(model, schema)`；`predict(batch)`
  单 batch（自动 device，返回 CPU dict）；`batch_predict(loader)` 流式
  generator，不全量进内存；`predict_proba` 二分类快捷方法；召回模型
  `export_vectors(loader, out_dir)` 分块导出 user/item 向量（npy/parquet）。
  batch 构造复用 `data/dataset.collate_batch`。
- Callback（`flatwhite_torch/train/callbacks.py`）：`Callback` 基类
  （on_train/begin/end、on_epoch/begin/end、on_batch_end，state 透传）；
  内置 `LoggingCallback`、`CheckpointCallback`（best/last）、
  `EarlyStopping`（patience+min_delta）、`LRSchedulerCallback`
  （包 torch scheduler，step 时机 batch/epoch 可配）、
  `TensorBoardCallback`。
- Metric（`flatwhite_torch/train/metrics.py`）：流式 `update/compute/reset`；
  `auc/logloss/accuracy/precision/recall/f1/mse/mae`，走 `METRICS` 注册表
  （`build_metric(name)`，YAML 可配 `metrics: [auc, logloss]`）；
  多任务用 `multitask_metric_sets` 按 `label:<name>` 分别统计。
- TensorBoard：`--tensorboard-dir` 开启，每 epoch 写 loss/lr/各 metric，
  `add_hparams` 记录模型配置；tensorboard 不可用时 warn 跳过不中断。
  安装：`uv sync --extra dev`（tensorboard==2.21.0，只在 dev extra，
  训练本身不依赖）。
- 训练入口新增参数（都不传则行为与旧版一致）：`--metrics auc,logloss`
  `--tensorboard-dir ./runs` `--early-stopping-patience 3`
  `--checkpoint-dir ./ckpts [--checkpoint-best]`。
- 训练+评估+看板完整流程见 `docs/runbook_train_eval.md`。

验证：`python tests/test_dien_auxloss.py`（21 项：aux 前向/反向、
aux_net 与 GRU 梯度、关闭时主干一致性、weight=0 退化、T=1 边界、
缺 neg 特征报错）；`python tests/test_export.py`（14 项：
deepfm/dssm 双塔 TorchScript 导出对结果、ONNX 导出 +
onnxruntime 推理对结果 + 动态 batch）。

### 生成式推荐 P0：TIGER-like 生成式召回（`flatwhite_torch/gen/`）

与 `models/` 的打分-排序范式并列，不破坏现有 registry 约定（独立
`GEN_MODELS` 注册表，构造签名不同，原因见 `docs/design_generative_rec.md`）。

- `semantic_id.py`：`RQVAE`（残差量化 VAE，EMA 码本更新）把 item 内容
  embedding 量化为 semantic ID tuple；`HierarchicalKMeans` 备选（RQ-VAE
  不稳定时用）。token_id = 3 + level*K + code（0=PAD/1=BOS/2=EOS）。
- `tiger.py`：`GenerativeRetrieval`（自研小 encoder-decoder，不依赖
  transformers，CPU 可跑）：输入用户历史 SID 序列，自回归生成下一个
  item 的 SID；`compute_loss` 做 SFT，`generate` 做约束生成。
- `constrained.py`：全部合法 item 的 SID 建 Trie + constrained beam search
 （`prefix_allowed_tokens_fn` 语义），保证生成必为库内 item。
- `train_gen.py`：SFT 训练入口（`GenSFTDataset` + `train_sft`，复用
  `train/callbacks.py` 的 Callback 机制）。
- `lora_utils.py`：`find_all_linear_names`（P2 用）。
- `slm.py`（P2）：`SLMRecModel`（HF 因果 LM + peft LoRA，基座冻结；
  生成式 + 重排式两种用法：`generate` 自回归生成，`score_candidates`
  用 token logprob 给候选打分）；`add_sid_tokens` 把 RQ-VAE codebook
  扩展进词表（新增 embedding 独立 Parameter 可训练，基座词表仍冻结）；
  `SLMRecDataset` / `collate_slm`（只算 target 部分 loss，prompt 置 -100）/
  `SLMRecTrainer`（SFT，复用 Callback 机制；`SimpleTokenizer` 供离线测试）。
- 路线：P0=已落地；P1=DPO 偏好对齐（`gen/dpo.py`，自研 DPOTrainer）；
  P2=SLM LoRA（本期，已实现）。GPU 训练流程见 `docs/runbook_gen_train.md`；
  P1/P2 依赖：`uv sync --extra gen`（transformers/peft/trl，需 GPU）。
- 与 model-fs-chat 的复用映射见 `docs/design_generative_rec.md` §4。

### System-1 单步决策模型（`gen/decision.py`）

范式：state + questions → 一次前向 → 结构化决策，零输出 token。
三种问题原语（与 vllm-sr Decision 3.0 / LiquidAI d1 / laya 的 System One
契约对齐）：`choice`（N 选 1 + 全选项概率分布）、`noul`（P(yes) 校准概率）、
`score`（有序量表的期望等级 + 分布）。调研见 `docs/research_system_one.md`。

- `DecisionModel`：包裹 `SLMRecModel`，选项打分走可导的 logprob 比较
  （零新增参数，LoRA 微调即可训练；推理走 no_grad 单步决策）；
  打分已 batch 化（全部选项拼 batch，单次前向，与逐个打分数学等价）；
- `DecisionHead`：真正的决策头（state pooling + linear，可独立训练，
  unsloth/peft 双路径可挂；对标 unsloth 文档的 Clef-head）；
- `EncoderDecisionModel`（`gen/decision_encoder.py`）：laya 风格——双向
  encoder + `[MASK]` 打分头，单次前向，天然 batch 化；
- 训练 loss 全家桶：`decision_loss`（choice CE）、`rlcd_loss`
  （严格真值评分规则 log/brier，laya 的 RLCD 思想）、`noul_loss`（BCE）、
  `score_loss`（MSE + 可选 KL）；`train_decision_unsloth`（需 GPU）、
  `train_decision_peft`（CPU 可跑）、`dpo_decision_loss`（好/坏决策对）；
- 校准：`TemperatureScaler`（验证集拟合温度）+ `expected_calibration_error`；
- 数据：`gen/decision_data.py`（统一 schema + 校验 + `from_semantic_router`/
  `from_laya`/`from_unsloth` + `UnifiedDecisionDataset` + `mask_decision_labels`）；
- 特殊 token：`gen/special_tokens.py`（`[DECIDE]/[CHOICE]/[SCORE]/[OPT]/[DMASK]`）；
- 模型加载：`gen/model_io.py`（trust_remote_code 风险+许可证提示、
  `load_lfm_text` 文本分支）；
- Serving：`gen/serve_systemone.py`，FastAPI `POST /v1/systemone`
  （`{state, questions}` → `{answers}`；`uv sync --extra serve`）；
- `eval_decision`：action 准确率 / 覆盖率离线评估；
- 依赖：unsloth 只进 `[gen]` extra（`unsloth==2026.10.6`；强依赖 CUDA，
  本机 CPU 不装）。GPU 完整流程见 `docs/runbook_decision_train.md`。

验证：`pytest tests/test_gen.py`（10 项）、`pytest tests/test_gen_dpo.py`（6 项）、
`pytest tests/test_gen_slm.py`（11 项：LoRA 参数占比、手算 mask loss 对齐、
score_candidates、SID 词表扩展、缺依赖报错路径；全离线 tiny Llama）、
`pytest tests/test_gen_decision.py`（8 项：choice/noul/score 决策、SFT loss 下降、
DPO margin 增大、unsloth 缺失报错、eval、注册表；全离线 tiny Llama）、
`pytest tests/test_gen_decision_full.py`（18 项：encoder 三问型、RLCD/校准、
noul/score loss、数据校验+三家转换、mask、特殊 token、DecisionHead、
batch 化一致性、serving 端点、model_io；全离线）。

## TF 数值对齐计划

上线前必做。本节是调研结论（2026-10-15 实测），不是完整对齐报告。

### 原库 TF 版本
- `install_env.sh`：`tensorflow==2.5.1`（TF2 系，Python 3.8）
- `requirements.txt`：TF 2.8 生态（`tensorflow-io==0.25.0`、
  `tensorflow-addons==0.18.0`、`keras==2.8.0` 等）

### 本机实测结论
- TF 2.5.1 在 Python 3.12 下无 wheel，装不上。
- TF 2.21.0 可安装并 `import` 成功（pip 需 `TMPDIR` 绕开 /tmp
  的 512M 限制，下载约 5 分钟）；CPU 可跑，CUDA 不可用。
- 对齐可行性冒烟：同权重 Dense+ReLU 在 TF 2.21 / torch 2.14
  下前向 max diff = 0.0，对齐链路走得通。

### 对齐状态（2026-10-15 已执行，详见 docs/align_report.md）

| 模型 | 状态 | max_diff | 备注 |
|------|------|----------|------|
| deepfm | ✅ 通过 | 4.8e-07 | logit/prob 双检 |
| dcn | ✅ 通过 | 1.1e-06 | logit/prob 双检 |
| xdeepfm | ✅ 通过 | 2.1e-06 | logit/prob 双检 |
| dssm | ✅ 通过 | 3.8e-06 | user_vec/item_vec/score；原库 inner_product 全 batch 求和疑似 bug，未沿用 |
| wdl | ✅ 通过（组件级） | 0.0 | 仅 linear 部分；torch 侧为 WDLV2 变体，端到端不同构 |

工具链：`scripts/align/`。对齐中修复的 torch 侧问题：补 MissValueLayer（dense 逐特征缩放）、DNN 最后一层激活对齐 TF、PredictionLayer 默认 bias。容差 1e-5。

### 建议的对齐方案（逐模型）
1. 环境二选一：
   - 本机 TF 2.21：适合快速验证前向语义一致；
   - Python 3.8 + TF 2.5.1 的 docker（与原版完全一致）：
     做最终上线确认用。
2. 数据：固定种子造合成数据，同一份 numpy batch 同时喂
   TF 侧和 torch 侧，排除数据链路差异。
3. 权重：二选一
   - 写 TF 变量名 -> torch `state_dict` 的映射表，加载同一份权重
     后比前向（推荐，定位准）；
   - 相同随机种子初始化，比相对误差（快，但初始化器实现差异
     会引入噪声）。
4. 粒度：先分层对（embedding 输出 -> 各交互层 -> DNN），再端到端
   对 logit/prob；容差 1e-5（float32 累积误差）。
5. 范围控制：只抽 forward 做对齐，不跑原训练入口——原代码依赖
   `tensorflow-io/addons` 等旧配套库，直接跑全链路要先做 compat 适配。
6. 上线前：数值对齐通过 + 线上 metric 灰度对比，两者缺一不可。
