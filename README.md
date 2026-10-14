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
│   ├── models/        # 模型（nn.Module）
│   │   ├── layers.py  # DNN / SparseEmbedding / PredictionLayer / l2_normalize
│   │   ├── wdl.py     # Wide & Deep（region gate + bias tower，移植原 wdl_v2.py）
│   │   └── dssm.py    # 双塔召回（移植原 deepmatch dssm.py）
│   ├── losses/        # 损失函数（移植原 loss_util.py 常用损失）
│   └── train/         # 训练入口
│       ├── dataloader.py  # schema -> DataLoader 组装
│       └── train.py       # 训练主循环骨架（含 DDP 说明）
├── configs/
│   └── example_schema.yaml  # 示例特征配置
└── tests/
    ├── make_synthetic_data.py  # 生成合成 parquet 测试数据
    └── test_pipeline.py        # 端到端验证脚本
```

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

## 已知限制 / 风险

1. 大规模稀疏 embedding（千万级 id）单机内存放不下时，需要上 torchrec / FBGEMM，
   当前 `SparseEmbedding` 是单机版。
2. 密文特征链路（原 `avro_cypher_dataparser`）未迁移：parquet 没有行级加密语义，
   需要单独设计列加密或入库前解密方案。
3. 原 TF 图模式中的 `tf.cond` 等动态逻辑，移植到 torch 时需逐个检查语义。
4. 每个新移植的模型上线前必须做数值对齐和线上 metric 灰度对比。
