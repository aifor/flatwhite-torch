# orig_tf 补丁说明

本目录为原库 `aifor/flatwhite` 中数值对齐所需的最小文件子集（`tl/deepcxr`、`tl/deepmatch` 核心文件），2026-10-15 从 GitHub 拉取，未做语义修改。以下补丁仅为让代码在 TF 2.21 / Keras 3 下可导入、可构建，**不改变任何前向数学语义**。

## 补丁列表

1. **`_compute_dtype_object` → `compute_dtype`**：原代码调用的 Keras 2 内部 API 在 Keras 3 已更名。
2. **`add_weight` 位置参数改 keyword**：Keras 3 要求 `name` 等用关键字传参。
3. **`_Add.call` 改 `Add()(inputs)`**：原代码直接调用未构建层的 `call`，Keras 3 下改为经 `__call__` 正确构建。
4. **`inputs.py` 的 BasicEmbedding fallback 改 stub**：原库引用了不存在的类（原库自身 bug），此处用最小 stub 替代（对齐不经过该分支）。
5. **清空两个 `models/__init__.py`**：原库 `__init__` 引用了不存在的类（原库自身 bug），导致 import 失败；清空后按模块路径直接 import。
6. **`deepmatch/layers/__init__` 精简**：原库引用了不存在的 `Similarity` 类，精简为实际存在的导出。
7. **`layers/interaction.py` 新增 `_as_list` 兼容 helper**：Keras 3 下 `Layer.build()` 收到的
   `input_shape` 列表元素可能是普通 tuple（无 `.as_list()`），`AFMLayer` /
   `InnerProductLayer` / `OutterProductLayer` 的形状检查改用该 helper 读取，
   仅做形状读取，不改变任何前向语义。

## 参照方式

对齐只抽取各模型函数的 **forward** 逻辑，不跑原训练入口。DSSM 的 `inner_product` 原库实现为全 batch 求和（疑似 bug），对齐时未沿用，改取 `user_vector` / `item_vector` 做逐样本打分（见 `docs/align_report.md`）。
