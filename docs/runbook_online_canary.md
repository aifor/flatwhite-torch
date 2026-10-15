# 线上 metric 灰度对比方案（TF 老模型 → torch 新模型）

> 目标：把 torch 迁移模型安全推到线上，用数据证明"与 TF 老模型一致"再全量。
> 三个阶段顺序执行，前一阶段不达标不进入下一阶段。

## 阶段一：离线对打分（前向一致性）

用 `scripts/align/` 工具链做 TF 老模型 vs torch 新模型前向对比。

**已对齐模型清单**：见 `docs/align_report.md`（第七批：deepfm / dcn / xdeepfm / dssm / wdl[linear_part]，10/10 通过；第八批：autoint / fibinet / nfm / pnn / afm，10/10 通过；容差均为 1e-5）。只有该清单里的模型允许进入阶段二；清单外的模型先补对齐。

操作步骤：

```bash
cd scripts/align
~/workspace/tf-venv/bin/python run_align.py deepfm dcn xdeepfm dssm wdl
```

- 结果落盘为 JSON（`_tmp/` 下），汇总打印 max/mean diff。
- 合格线：`max_diff < 1e-5`（logit），与对齐报告一致。
- 注意对齐报告里的已知差异：BN 顺序不同（对齐时 `use_bn=False` 避开）、dssm 不沿用原库 `inner_product` 的全 batch 求和 bug、wdl 只对齐了 linear 组件——灰度前确认线上用到的正是这些语义。

阶段一产出：各模型的 JSON 对齐结果 + 明确的"可灰度模型清单"。

## 阶段二：影子流量（torch 只打分不决策）

部署 torch 模型与 TF 老模型并行：线上请求同时走两套打分，**决策仍用 TF 分数**，只记录 torch 分数做对比。

记录字段（每条请求）：
- `score_tf`、`score_torch`、`abs_diff`、`rel_diff`（相对 diff = abs_diff / max(|score_tf|, 1e-6)）
- 请求时间、模型名、特征版本号

分差分布监控（按小时聚合）：
- `p50 / p95 / p99 / max(abs_diff)`、`mean(abs_diff)`
- `rel_diff > 1%` 的请求占比

**告警阈值**（任一触发即告警，暂停进入阶段三）：
- `p99(abs_diff) > 1e-3`，连续 3 个小时
- `rel_diff > 1%` 的请求占比 `> 0.5%`，连续 3 个小时
- `max(abs_diff) > 0.1`（单个请求离谱偏离，立即告警）
- 出现 NaN / 推理异常（超时、报错）任意 1 次即告警

**最小时长**：覆盖完整业务周期（至少 7 天，含周末高峰/低谷），且累计请求量 ≥ 1000 万条。量不够就延长，不要按天数硬卡。

阶段二产出：分差分布日报 + 告警记录（零告警才能进阶段三）。

## 阶段三：小流量 A/B（torch 参与决策）

分组：按用户 id（或请求 id）hash 分桶，TF 组 95% / torch 组 5%。分桶 key 一旦确定全程不变，中途不许重分。

metric 对比清单（torch 组 vs TF 组，按天聚合，至少看 7 天）：

| metric | 口径 | 合格线 |
|--------|------|--------|
| CTR/CVR 预估偏差 | `mean(score_torch - score_tf)` / `mean(score_tf)`，同分布流量下 | 绝对值 `< 1%` |
| AUC | torch 组实际 label vs torch 打分 | 与 TF 组 AUC 差 `< 0.001`（双向） |
| LogLoss | 同上 | 与 TF 组差 `< 0.002`（双向） |
| 延迟 P99 | 推理耗时（不含网络） | torch P99 ≤ TF P99 × 1.2 |
| 吞吐 | 单实例 QPS（同机型同并发） | torch ≥ TF × 0.8 |
| 错误率 | 推理异常/超时占比 | torch ≤ 0.01%，且不高于 TF 组 |

**最小运行时长**：7 天（覆盖周中+周末），且 torch 组累计曝光 ≥ 500 万。业务量小就按曝光量卡，时间往后延。

**显著性**：AUC/LogLoss 用 DeLong 或 bootstrap 给 95% 置信区间；只看点估计不看区间的不算数。

## 回滚条件（任一触发立即回滚到 100% TF）

量化触发阈值：

1. `rel_diff > 1%` 请求占比 `> 1%`，持续 1 小时
2. torch 组 AUC 比 TF 组低 `> 0.002`，连续 2 天
3. torch 组 LogLoss 比 TF 组高 `> 0.005`，连续 2 天
4. torch 组 P99 延迟 `> TF 组 × 1.5`，持续 30 分钟
5. torch 组错误率 `> 0.1%`，持续 10 分钟
6. 任意线上推理 NaN / 模型加载失败 / 权重版本错配，立即回滚
7. 业务方反馈排序/推荐结果明显异常，经确认与模型切换相关，立即回滚

回滚动作：流量配比切回 TF 100%，保留 torch 实例只打分（退回阶段二模式）以便定位问题，不要直接下线实例。

## 上线检查清单

全量前逐项打勾，缺一不可：

- [ ] 阶段一：对齐 JSON 全部 `passed`，模型在 `docs/align_report.md` 清单内
- [ ] 阶段二：连续 7 天零告警，分差分布日报已归档
- [ ] 阶段三：7 天 A/B，AUC/LogLoss/延迟/吞吐/错误率全部达线，置信区间已计算
- [ ] 权重版本：线上 torch 权重与对齐时权重一致（md5 校验），特征 schema 与 TF 侧一致
- [ ] 回滚预案：流量配比切换命令已演练，回滚负责人已指定，on-call 已知晓阈值
- [ ] 监控看板：分差分布、A/B metric、延迟、错误率四块看板已建好并有人值守
- [ ] torchrec（如用）：已按 `docs/runbook_torchrec_gpu.md` 完成 GPU 验证，5 项交付物齐全
- [ ] 量化（如用 int8/fp16）：精度抽查相对误差 `< 5%`，记录在案

## 全量节奏

检查清单全勾 → torch 50% 观察 3 天 → 指标稳定 → 100%。50% 阶段沿用阶段三的回滚条件，阈值不变。
