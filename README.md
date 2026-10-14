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
│   │   └── parquet_parser.py  # pyarrow.dataset：分区裁剪/投列裁剪/谓词下推/按 row group 批读
│   ├── data/          # torch 数据层
│   │   ├── dataset.py     # IterableDataset（多 worker 按 row group 分片）+ collate_batch
│   │   └── transforms.py  # pad_or_trunc / 稀疏 id 哈希（对齐原 base_dataparser 语义）
│   ├── models/        # 模型（nn.Module，统一走 registry.MODELS 注册）
│   │   ├── layers/    # 通用组件（由原 layers.py 单文件升级为包，旧 import 不变）
│   │   │   ├── activation.py   # Dice/PSwish/HSwish/Mish/Gelu2（移植 tl 语义）
│   │   │   ├── core.py         # DNN / SparseEmbedding / PredictionLayer
│   │   │   ├── interaction.py  # FM / CrossNet(vector+matrix) / CIN
│   │   │   ├── normalization.py# LayerNorm
│   │   │   └── sequence.py     # DIN attention 池化（ActivationUnit）
│   │   ├── wdl.py     # Wide & Deep（region gate + bias tower，移植原 wdl_v2.py）
│   │   ├── dssm.py    # 双塔召回（移植原 deepmatch dssm.py）
│   │   ├── rank/      # 排序模型（tl/deepcxr）
│   │   │   ├── base.py    # RankModelBase：linear/embedding栈/DNN输入组装
│   │   │   ├── deepfm.py  # DeepFM（linear + FM + DNN）
│   │   │   ├── dcn.py     # DCN（CrossNet + DNN，可退化单分支）
│   │   │   ├── xdeepfm.py # xDeepFM（CIN + DNN + linear）
│   │   │   ├── autoint.py # AutoInt（自注意力交互 + DNN）
│   │   │   ├── fibinet.py # FiBiNET（SENet + 双线性交互 + DNN）
│   │   │   ├── nfm.py     # NFM（Bi-Interaction + DNN）
│   │   │   ├── pnn.py     # PNN（乘积层 + DNN）
│   │   │   ├── afm.py     # AFM（注意力 FM + linear）
│   │   │   └── difm.py    # DIFM（双路输入感知因子）
│   │   ├── recall/    # 召回模型迁移位（tl/deepmatch：youtubednn/mind/…）
│   │   └── multitask/ # 多任务迁移位（esmm/mmoe/ple/sharedbottom）
│   ├── registry.py    # 注册机制：MODELS / LOSSES / OPTIMIZERS + YAML 驱动构建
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
│   └── rank_difm.yaml       # DIFM 示例配置
└── tests/
    ├── make_synthetic_data.py  # 生成合成 parquet 测试数据
    ├── test_pipeline.py        # 端到端验证脚本（WDL/DSSM）
    └── test_rank_models.py     # 排序模型验证（registry/layers/deepfm/dcn/xdeepfm）
    └── test_rank_models_batch2.py  # 第二批排序模型验证（6 模型+新算子）
```

## registry + YAML 驱动（新增）

搬新模型 = 三步：`models/<x>.py` 实现（构造签名 `(schema, config)`）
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

原 TF 版中尚未迁移的部分：`modular/modelv2/custom` 下的 DIN/DIEN/MTL/多场景模型、
`tl/deepcxr` 的 DeepFM/DCN/xDeepFM 系列、`avro_cypher` 密文特征链路、
在线预估与模型导出（ONNX/TorchScript）。按"一个模型一个 PR"的方式逐个移植，
每个移植都要做数值对齐（前向输出 diff 容差 1e-5）。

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

## 快速开始

```bash
pip install -r requirements.txt

# 1. 生成合成测试数据
python tests/make_synthetic_data.py --out /tmp/fwtest

# 2. 跑端到端验证（parquet -> batch -> WDL/DSSM 前向 -> loss -> 反向）
python tests/test_pipeline.py --data-root /tmp/fwtest
# 2b. 跑排序模型验证（registry/layers/deepfm/dcn/xdeepfm）
python tests/test_rank_models.py --data-root /tmp/fwtest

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

## 已知限制 / 风险

1. 大规模稀疏 embedding（千万级 id）单机内存放不下时，需要上 torchrec / FBGEMM，
   当前 `SparseEmbedding` 是单机版。
2. 密文特征链路（原 `avro_cypher_dataparser`）未迁移：parquet 没有行级加密语义，
   需要单独设计列加密或入库前解密方案。
3. 原 TF 图模式中的 `tf.cond` 等动态逻辑，移植到 torch 时需逐个检查语义。
4. 每个新移植的模型上线前必须做数值对齐和线上 metric 灰度对比。
