# TF 数值对齐报告（第七批）

日期：2026-10-15
参照：原库 `aifor/flatwhite`（TF2 系），本地 TF 2.21.0 + torch 2.14.1，CPU，`TF_ENABLE_ONEDNN_OPTS=0`
方法：固定种子合成 batch → 同一份 numpy 输入 → TF 前向 / torch 前向 → max/mean diff，容差 1e-5
工具链：`scripts/align/`（`common.py` 合成数据、`tf_models.py` TF 参照构建、`torch_models.py` torch 构建、`weight_map.py` 权重映射、`run_align.py` 主驱动）

## 对齐结果

| 模型 | 检查项 | max_diff | mean_diff | 结论 |
|------|--------|----------|-----------|------|
| deepfm | logit | 4.768e-07 | 8.987e-08 | PASS |
| deepfm | prob | 1.192e-07 | 3.363e-08 | PASS |
| dcn | logit | 1.073e-06 | 1.788e-07 | PASS |
| dcn | prob | 2.086e-07 | 3.158e-08 | PASS |
| xdeepfm | logit | 2.146e-06 | 3.939e-07 | PASS |
| xdeepfm | prob | 1.490e-07 | 3.239e-08 | PASS |
| dssm | user_vec | 1.490e-07 | 3.862e-08 | PASS |
| dssm | item_vec | 1.192e-07 | 2.841e-08 | PASS |
| dssm | score | 3.815e-06 | 1.121e-06 | PASS |
| wdl | linear_part | 0.0 | 0.0 | PASS |

10/10 通过。

## 参照方式说明

- deepfm / dcn / xdeepfm：原库 `tl/deepcxr/models/` 完整模型函数直跑（TF 2.21 下打最小 compat 补丁，见 `scripts/align/orig_tf/README_补丁说明.md`），只抽 forward。
- dssm：原库 `tl/deepmatch/models/dssm.py` 完整模型；但原库 `inner_product` 是**全 batch 求和**（`tf.reduce_sum` 无 axis，疑似原库 bug），torch 侧用逐样本打分（正确语义）。对齐时从 TF 子模型取 `user_vector` / `item_vector`，numpy 逐样本打分后比对，未沿用原库 bug 语义。
- wdl：仅组件级对齐。torch 侧 `WideAndDeep` 是 WDLV2 变体（logit 域 region gate），与原 `tl/deepcxr` WDL 及 modular `wdl_v2` 均不同构；对齐项为 `get_linear_logit`（TF）vs `_linear_part`（torch），diff=0.0。端到端不对齐，已如实记录，不虚报。

## 修复记录（torch 侧）

对齐过程中发现并修复的 3 个真实语义差异：

1. **缺 MissValueLayer**（deepfm/dcn/xdeepfm/dssm/wdl）：原 TF 对 dense 特征先过 `MissValueLayer`（逐特征可学习缩放 x·w2，w2 init 1.0）；torch 侧原本直接用原始 dense。已在 `RankModelBase` 加 `miss_w_linear` / `miss_w_dnn`，`DSSM` 加 `miss_w_user` / `miss_w_item`，`WideAndDeep` 加 `miss_w_linear`（均为 `nn.Parameter`，init 1.0，前向恒等，旧权重可加载）。
2. **DNN 最后一层多了一次激活**（dssm）：torch `DNN` 在每个 Linear 后都加 activation，再叠加 `output_activation`；原 TF `DNN` 最后一层的激活**就是** `output_activation`（`output_activation='linear'` 时最后一层无激活）。已修复为最后一层直接用 `output_activation`（None 时同 activation），与 TF 一致。
3. **PredictionLayer 默认 bias**（deepfm/dcn/xdeepfm，上一批已修）：torch 侧 `use_bias=False`，原 TF `PredictionLayer(task)` 默认 `use_bias=True`（global_bias）；已改为 True 对齐。

## 已知差异（未修复，如实记录）

- TF `DNN` 的 BN 顺序是 BN→Linear→Act，torch 侧是 Linear→BN→Act；对齐时 `use_bn=False` 避开。
- TF `swish` = `x·sigmoid(x)`，torch `nn.SiLU` 一致。
- TF 侧 id 语义 `re_index_fn` = clip(x, 0, vocab-1) 无偏移；测试 id 取 [1, vocab-1]，torch 侧 `hash_bucket=vocab+1`，id=0 padding 语义两侧一致（均不计入）。
- 对齐权重幅度取 scale=0.5（贴近 glorot 初始化量级）；std=1.0 的大权重经多层 matmul 会把纯浮点舍入放大到 1e-5 以上，属数值噪声而非语义差异。
- Keras 3 实测坑：模型以 OrderedDict 构建时，调用传普通 dict 会**静默错位**（非报错）；工具链统一用 OrderedDict 按 `model.inputs` 顺序传参。

## 未对齐清单

无。本批五个模型（deepfm/dcn/xdeepfm/dssm/wdl[linear_part]）全部 PASS。wdl 端到端因架构变体不同构，仅做 linear 组件级对齐，已在上表注明。

---

# TF 数值对齐报告（第八批：autoint / fibinet / nfm / pnn / afm）

日期：2026-10-15
参照：原库 `aifor/flatwhite`（TF2 系），本地 TF 2.21.0 + torch 2.14.1，CPU，`TF_ENABLE_ONEDNN_OPTS=0`
方法：固定种子合成 batch → 同一份 numpy 输入 → TF 前向 / torch 前向 → max/mean diff，容差 1e-5
工具链：`scripts/align/`（本次新增 `tf_models.py` / `torch_models.py` / `weight_map.py` / `run_align.py` 中的 5 模型构建与映射；vendor 文件见 `scripts/align/orig_tf/tl/deepcxr/models/{autoint,fibinet,nfm,pnn,afm}.py`）

## 对齐结果

| 模型 | 检查项 | max_diff | mean_diff | 结论 |
|------|--------|----------|-----------|------|
| autoint | logit | 5.722e-06 | 1.020e-06 | PASS |
| autoint | prob | 7.749e-07 | 6.133e-08 | PASS |
| fibinet | logit | 4.768e-07 | 1.021e-07 | PASS |
| fibinet | prob | 1.192e-07 | 3.149e-08 | PASS |
| nfm | logit | 2.384e-07 | 5.797e-08 | PASS |
| nfm | prob | 5.960e-08 | 2.381e-08 | PASS |
| pnn | logit | 3.815e-06 | 4.011e-07 | PASS |
| pnn | prob | 3.874e-07 | 5.460e-08 | PASS |
| afm | logit | 4.768e-07 | 2.736e-08 | PASS |
| afm | prob | 5.960e-08 | 2.477e-08 | PASS |

10/10 通过（初次运行 fibinet/nfm/pnn 因 torch 侧漏 miss 缩放 FAIL，修复后重跑全过，见"修复记录"）。

## 参照方式说明

- 五个模型均调用原库 `tl/deepcxr/models/` 完整模型函数直跑（TF 2.21 下打最小 compat 补丁，见 `scripts/align/orig_tf/README_补丁说明.md` 第 7 条：`layers/interaction.py` 新增 `_as_list` helper，`AFMLayer`/`InnerProductLayer`/`OutterProductLayer` 的 build 形状检查在 Keras 3 下兼容 tuple 形状；只抽 forward，不改变前向数学语义）。
- 对齐配置：`att_layer_num=3, att_embedding_size=8, att_head_num=2, att_res=True`（autoint）；`bilinear_type='interaction', reduction_ratio=3`（fibinet）；`use_inner=True, use_outter=True, kernel_type='mat'`（pnn）；`attention_factor=8`（afm）；DNN 均为 `(16, 8)` + swish + 无 BN/Dropout。
- pnn：原库 `PNN()` 只取 `dnn_feature_columns`，无 linear 部分；TF 侧仅 1 个 MissValueLayer（dnn 路径）。
- afm：原库 `AFM()` 的 `input_from_feature_columns(..., support_dense=False)` 不接受 DenseFeat，TF 侧 dnn_feature_columns 只含 f1/f2；唯一的 MissValueLayer 是 linear 路径的（`input_from_feature_columns` 先于 `get_linear_logit` 调用）。
- torch 侧 5 个模型的 `pred` 已统一为 `PredictionLayer(use_bias=True)`（与第七批 deepfm/dcn/xdeepfm 一致，对齐原库 `PredictionLayer(task)` 默认行为）；difm 同步改为 True。对齐时 TF 侧与 torch 侧均设非零随机 global_bias，验证 bias 链路真实连通。

## 根因分析（fibinet / nfm / pnn 初次 FAIL，已修复并重跑通过）

**torch 侧 forward 漏了 dnn 路径的 `miss_w_dnn` 缩放**（真实语义差异，已修复）：

- 原库 TF：`get_dense_input()` 对每个 DenseFeat 包一层 `MissValueLayer`（可学习逐特征缩放 `x·w2`，w2 init 1.0），dnn 路径的 dense 输入恒经过它。
- torch 基类 `RankModelBase._dnn_input()` 会乘 `miss_w_dnn`，deepfm/dcn/xdeepfm/autoint 均经此路径，对齐通过。
- 但 `fibinet.py` / `nfm.py` / `pnn.py` 的 forward 自建 `parts` 列表，直接 `parts.append(batch["dense"][:, idx])`，**没有乘 `miss_w_dnn`**。`miss_w_dnn` 参数在基类构造了却从未被使用。
- 证据：诊断脚本 `scripts/align/debug_miss.py` 将 TF 侧 dnn 路径 MissValueLayer 的 w2 置 1（恒等）后，三模型其余部分全部对齐——fibinet logit max_diff=1.431e-06、nfm=2.384e-07、pnn=3.815e-06，均 PASS。说明除 miss 缩放外无其他语义差异。

## 修复记录

1. **对齐工具链自身的权重映射 bug**（`scripts/align/weight_map.py::_set_outer_product_mat`，已修复）：PNN `OutterProductLayer('mat')` TF kernel 形状为 `(D, P, D)`，torch 为 `(P, D, D)`。由前向展开得 `torch[k,d2,d1] = TF[d1,k,d2]`，正确转置是 `(1,2,0)`；初版误写成 `(1,0,2)`，诊断时发现并修正。转置推导过程见该函数 docstring。
2. **torch 侧 miss 缩放遗漏**（已修复，重跑 10/10 通过）：
   - **文件**：`flatwhite_torch/models/rank/fibinet.py`（`FiBiNET.forward`）、`flatwhite_torch/models/rank/nfm.py`（`NFM.forward`）、`flatwhite_torch/models/rank/pnn.py`（`PNN.forward`）。
   - **位置**：三处 `parts.append(batch["dense"][:, idx])`。
   - **问题**：dnn 路径的 dense 输入未乘 `self.miss_w_dnn`，与原库 `MissValueLayer` 语义不一致（基类 `_dnn_input` 有乘，属移植遗漏）。
   - **改法**：`d = batch["dense"][:, idx]; if self.miss_w_dnn is not None: d = d * self.miss_w_dnn; parts.append(d)`（与基类 `_dnn_input_excluding` 一致）。
   - 另：5 个模型 + difm 的 `pred` 由 `use_bias=False` 统一改为 `use_bias=True`（对齐原库默认行为，与第七批 deepfm/dcn/xdeepfm 一致）；对齐脚本 `weight_map.py` 同步改为双侧设非零 bias。
   - 另：torch `SENETLayer` 的 `fc1/fc2` 由带 bias 改为 `bias=False`（原库 TF `SENETLayer` 只有 W_1/W_2，无 bias）；对齐脚本 `_set_senet` 同步去掉 bias 映射。
   - 顺带修复：`flatwhite_torch/models/rank/difm.py:79` 自建 `linear_dense_w(batch["dense"][:, idx])` 同样未乘 `miss_w_linear`，已补上（与基类 `_linear_part` 一致）。

## 已知差异（未修复，如实记录）

- torch `InteractingLayer` / `AFMLayer` 参数为 lazy 构建（首个 forward 时按输入 dim 建表），对齐时先 dry-run 一次再写权重；TF 侧在 build 时确定形状。数学语义一致（Q/K/V 投影、head 切分顺序、残差、ReLU 均逐项核对）。
- `BilinearInteraction('interaction')`：TF `W_list` 与 torch `W_list` 均为 `itertools.combinations` 顺序，`(D,D)` 直拷。
- `InnerProductLayer`：TF `(B,P,1)`→Flatten 得 `(B,P)`，torch 直接 cat `(B,1)` 得 `(B,P)`，一致。
- 对齐权重幅度 scale=0.5（同第七批）。

## 未对齐清单

（无）第八批 5 个模型全部对齐通过。
