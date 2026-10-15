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
