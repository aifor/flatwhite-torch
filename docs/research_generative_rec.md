# 生成式推荐 / 生成式召回 / 生成式广告与竞价 调研综述

> 日期：2026-10-16 ｜ 用途：flatwhite-torch 引入 SLM/LLM 生成式推荐架构的前期调研
> 说明：本节内容基于公开论文与项目文档的多轮检索整理；检索无法证实的内容标注"待验证"，不做推断性陈述。

## 0. 背景

flatwhite-torch 已有 26 个传统推荐模型（排序/召回/多任务），均为"打分-排序"范式：embedding 查表 → 特征交互 → 输出 logit/prob，召回侧走双塔 + ANN。生成式推荐把"检索/排序"改写为"序列生成"问题：模型自回归地生成目标 item 的离散标识（semantic ID），Transformer 参数本身承担索引作用，天然支持冷启动与跨域泛化。本调研覆盖五个方向，为后续架构选型提供依据。

---

## 1. 生成式召回 / 生成式推荐

核心范式（三件套）：

1. **Semantic ID 构建**：RQ-VAE（Residual-Quantized VAE，Lee et al. CVPR 2022，原用于图像自回归生成）把 item 的内容 embedding 逐级残差量化为 codeword tuple；相似 item 共享前缀 token，天然编码语义层次；embedding 表大小不再随 item 量线性增长。替代方案：hierarchical k-means（DSI 式，RQ-VAE 不稳定时的选择）、RK-Means（QARM 的确定性残差 k-means）、VQ-VAE（TIGER ablation 试过，效果相近但失去层级性）、OPQ（VQ-Rec 的扁平 PQ，跨域可迁移）、LC-Rec 的均匀语义映射学习式 VQ、LETTER（RQ-VAE + 语义/协同/多样性正则）。
2. **Seq2seq 生成式检索**：用户历史交互转写为 semantic ID 序列，encoder-decoder Transformer（如 T5）自回归生成下一个 item 的 semantic ID。
3. **合法性保证**：constrained beam search / 前缀树（Trie）约束解码——对全部合法 item 的 SID 建 Trie，beam search 每步只允许延续合法前缀的 token（`prefix_allowed_tokens_fn`），保证输出必为库内真实 item。具名工作：《Beyond Fixed Depths and Widths: Optimizing Textual Decoding Tries in LLM-based Generative Recommendation》（ACM 2026，DOI 10.1145/3773078.3831786）指出 trie 结构本身（早期过度分支等）直接影响解码质量。

### 代表性工作

- **TIGER: Recommender Systems with Generative Retrieval**（2023，NeurIPS 2023，arXiv:2305.05065，Google DeepMind）：首次把"检索下一个 item"改写为"生成下一个 item 的 Semantic ID"；SID 用 RQ-VAE 对 SentenceT5 内容嵌入做层级残差量化；Amazon 数据集上相对 SASRec 约 +17% Recall@5、+29% NDCG@5（引自次级综述转述论文 Table 2，写正式报告建议核对原表）；冷启动 item 检索明显更好。官方未开源；社区复现：datawhalechina/torch-rechub（含 TIGER + RQ-VAE + Trie 约束解码）、lucasgroot/grid、EdoardoBotta/RQ-VAE 系 fork。
- **HSTU / Generative Recommenders: Actions Speak Louder than Words**（2024，ICML 2024，arXiv:2402.17152，Meta）：把排序/召回重构为纯序列转导任务，DLRM 的异构特征统一为单一时间序列，做单阶段生成式训练；HSTU = 无 softmax 的逐点聚合注意力 + 门控；Stochastic Length 概率截断长序列。首次证明推荐系统的神经 scaling law（3 个数量级幂律）；DLRM 在 ~200B 参数处质量饱和，GR 持续扩展到 1.5T；线上 A/B +12.4%。代码：facebookresearch/generative-recommenders（Apache 2.0）。
- **OneRec: Unifying Retrieve and Rank with Generative Recommender**（2025，快手，arXiv:2502.18965；第三方整理如 modern-recsys-papers 标注 venue 为 KDD 2025，但原论文 ACM 模板中会议名为占位符，以 arXiv 版本为准）：首个在真实场景显著超越复杂级联系统的端到端生成式推荐模型——统一模型同时做召回+排序+重排；encoder-decoder + 稀疏 MoE；session-wise 一次生成有序列表；Iterative Preference Alignment 用 DPO 对齐用户偏好。快手主场景上线：watch time +1.6%，OPEX 仅为传统级联链路的 10.6%，承载 25% QPS。代码：Kuaishou-OneRec/OpenOneRec。
- **LC-Rec**（2024，ICDE 2024，arXiv:2311.09049）：指出 TIGER 的 SID 只编码内容不编码协同信号，设计带均匀语义映射的学习式 VQ 构建 item index，再加 alignment-tuning 任务弥合"语言语义↔协同语义"鸿沟；相对最强基线 Instruments 上 +16.1% HR@5，Games 上 +68.6% HR@1。代码：RUCAIBox/LC-Rec。
- **STAR: A Simple Training-free Approach for Recommendations using LLMs**（2024，arXiv:2410.16458，Google DeepMind）：注意它**不是**生成式 SID 检索，而是免训练两阶段框架——检索阶段用 LLM 语义嵌入+协同信息召回候选（无需微调），排序阶段用 LLM 做 pairwise 重排；Amazon 上相对最强监督模型 Hits@10 最高 +37.5%。
- **GENRE**：推荐领域无同名工作——已证实：GENRE 即 De Cao 等 ICLR 2021《Autoregressive Entity Retrieval》（NLP 实体链接/检索，facebookresearch/GENRE），生成式检索范式的先驱之一；注意与推荐场景区分。

**与传统双塔召回的对比**：

| 维度 | 双塔 + ANN（DSSM/YouTubeDNN） | 生成式检索（TIGER-like） |
|---|---|---|
| 索引 | 需单独构建向量索引，随 item 量增长 | 参数即索引，无外部索引 |
| 冷启动 | 新 item 无 embedding，难召回 | 有内容 embedding 即可生成 SID（TIGER 冷启动明显更好） |
| 计算形态 | 打分与候选集规模相关 | 生成代价与 beam 宽 × ID 长度相关，与库规模解耦 |
| 效果 | — | TIGER +17% Recall@5 / +29% NDCG@5 vs SASRec；HSTU 线上 +12.4% vs DLRM 系 SOTA |
| 约束 | — | 需前缀树约束保证合法；SID 构建质量决定上限 |

---

## 2. 生成式广告 / 竞价

### 2.1 生成式出价（Generative Bidding）

- **AIGB: Generative Auto-bidding via Diffusion Modeling**（2024，KDD 2024，arXiv:2405.16141，阿里/PKU）：把自动出价从 RL+MDP 范式改成生成式范式，用条件扩散模型（DiffBid）直接建模"回报与整条出价轨迹"的关联，避免长周期误差传播；阿里广告平台在线 A/B：GMV +2.81%，ROI +3.36%。后续：AIGB-Pearl（arXiv:2509.15927，2025，加离线 reward 评估与策略搜索实现数据外泛化）、Generative Bid Shading in Real-Time Bidding（arXiv:2508.06550，2025）。
- **RTBAgent: A LLM-based Agent System for Real-Time Bidding**（2025，arXiv:2502.00792）：首个 LLM 驱动的 RTB agent，集成 CTR 预估、专家策略知识、每日反思，两阶段决策 + 多记忆检索，在仿真竞价环境中做推理出价。
- 字节系 "GBM bidding" 未找到代表性论文（待验证，保留）。已证实：AIGB（Guo et al., KDD 2024，阿里）是生成式自动出价的代表性工作（条件扩散建模），后续有 AIGB-Pearl（2025）、AIGB-R1（2025）等跟进。

### 2.2 广告创意的 LLM 生成与优化

- **HLLM-Creator: Hierarchical LLM-based Personalized Creative Generation**（2025，arXiv:2508.18118）：分层 LLM 生成个性化创意，CoT 构造个性化数据 + 聚类剪枝降本，抖音搜索广告场景上线 A/B 显著提升。
- **RELATE: A Reinforcement Learning-Enhanced LLM Framework for Advertising Text Generation**（2026，arXiv:2602.11780）：端到端 RL 把业务约束（语义相关、合规、转化）写进生成目标，token 级 credit assignment；上线 CTCVR +9.19%。
- **LLM-Generated Ads: From Personalization Parity to Persuasion Superiority**（2025，arXiv:2512.03373）：实证 LLM 生成广告在个性化上与人类持平、引入说服原则后显著胜出（59.1% vs 40.9%）。

### 2.3 拍卖机制 × LLM

- **Mechanism Design for Large Language Models**（2023，arXiv:2310.10826 → WWW 2024 Best Paper，Google Research）：以广告创意生成为动机，研究 AI 生成内容的拍卖机制——token-by-token 拍卖格式，LLM agent 通过单维出价影响内容生成，证明激励性质等价于聚合单调性，可做二价规则设计。这是拍卖理论 × LLM 最硬的代表作。
- **Learning from Synthetic Labs: Language Models as Auction Participants**（2025，arXiv:2507.09083，MIT/Harvard）：用 LLM 模拟竞标者跑拍卖实验（CoT 下行为接近风险厌恶人类、会陷入 winner's curse），1000+ 场拍卖成本 <$400，比真人实验便宜三个量级——LLM 作为机制设计实验工具。

**与传统方案的对比**：传统自动出价是 RL/MDP（状态→动作值函数），长周期信用分配困难；生成式出价直接建模整条轨迹分布，把"出价"变成条件生成问题，离线数据利用率更高。创意侧传统是模板/检索式，人力维护；LLM 生成带来个性化与多样性，但需要 RL 约束对齐业务指标。

---

## 3. SLM/LLM 做推荐的架构

### 3.1 代表性工作

- **P5: Recommendation as Language Processing**（2022，RecSys 2022，arXiv:2203.13366）：把评分/序列/解释等 5 大推荐任务统一成"个性化 prompt → 文本生成"多任务范式，T5 backbone；支持对新 item/domain/prompt 的 zero-shot 迁移。
- **TALLRec: An Effective and Efficient Tuning Framework to Align LLM with Recommendation**（2023，RecSys 2023 short，arXiv:2305.00447）：LLM + LoRA 指令微调做序列/二分类推荐，<100 样本即有效；16-shot 下 movie AUC 67.24 vs SASRec 50.43（×100 计），单张 RTX 3090 可跑 LLaMA-7B。
- **RecFormer: Text Is All You Need**（2023，KDD 2023，arXiv:2305.13731）：item 展平为"句子"（key-value 属性文本），用户序列即句子序列，用类 Longformer 双向 Transformer 学语言表示做下一 item 检索；跨 domain 可泛化。
- **GenRec: Large Language Model for Generative Recommendation**（2023，arXiv:2307.00457）：不逐个打分排序、直接让 LLaMA 微调生成目标 item（文本到文本）；2026 年京东 GenRec（arXiv:2604.14878）已上线：点击 +9.5%、成交 +8.7%。
- **TransRec: A Multi-facet Paradigm to Bridge LLM and Recommendation**（2023，arXiv:2310.06491）：多面范式桥接 LLM 与推荐，BART-large + LLaMA-7B 双 backbone。

### 3.2 范式三分（Wu et al. 综述）

**A Survey on Large Language Models for Recommendation**（2023 首发 arXiv:2305.19860 → v5 2024-06 修订）：(1) LLM Embeddings + RS——LLM 作特征抽取器（两阶段/特征增强）；(2) LLM Tokens + RS——LLM 生成中间信号喂给下游推荐模型；(3) LLM as RS——端到端 LLM 直接生成推荐。二级分类：DLLM4Rec（判别式，BERT 系）vs GLLM4Rec（生成式，GPT 系）。

### 3.3 两阶段 vs 端到端：latency 是分水岭

- **LlamaRec**（2023，arXiv:2311.02089）：两阶段代表——传统召回 + LLaMA-2 只做精排（重排小候选集）。
- RefRank（arXiv:2506.11452）实测：pointwise 重排 100 候选 1.9s/query，pairwise/listwise 高达 ~115s（60×）；EMNLP 2025 Findings 附录实测：候选直接塞 prompt 的端到端做法 latency 随候选池线性增长（>1 万候选不可部署），而"LLM 生成查询 + 解耦检索"保持常数延迟（0.72s/user）——这是两阶段在工业落地的核心理由。

### 3.4 SLM 可行性

- **SLMRec**（2025，arXiv:2405.17890）：工业数据实证 LLM 中间层大多冗余，知识蒸馏把 LLM 压缩成小模型做序列推荐——仅用 13% 参数达到最佳性能，训练加速 6.6×、推理加速 8.0×。
- 公开基准（非推荐专用）：Qwen0.5B 级 llama.cpp 移动端约 5–15 tok/s；Apple M5 上小模型 26–61 tok/s（2026-08）。Qwen2-0.5B/Llama-3.2-1B 在推荐重排任务上的具身 ms/query 数字未见论文级报告（待验证）。
- 结论：SLM（0.5B–1.5B）+ LoRA 微调做生成式召回/重排在算力上可行；在线 latency 需用 vLLM/SGLang + prefix caching + 量化压到 SLO 内，0.5B 级别单卡可跑，7B 级别需要多卡或激进量化。

---

## 4. 训练栈

各组件的分工与组合关系（基于 HuggingFace / ModelScope 官方文档检索）：

| 组件 | 解决的问题 | 在推荐场景的常用位置 |
|---|---|---|
| **transformers** | 模型定义/分词/训练循环基座（Trainer） | SLM 骨干（Qwen2-0.5B/1.5B、Llama-3.2-1B）的载体 |
| **peft**（LoRA/QLoRA） | 参数高效微调：冻结主干，只训练低秩适配器；QLoRA 再加 4-bit 量化，单卡可调 7B 级 | 生成式召回 SFT 的标配，大幅降低显存 |
| **trl** | 后训练（post-training）：SFTTrainer / DPOTrainer / GRPOTrainer / RewardTrainer 等；CLI（`trl sft/dpo/grpo`）+ 原生支持 accelerate 多卡/DeepSpeed | SFT 起步；偏好对齐（点击 vs 未点击）可用 DPO；GRPO 适用于可验证 reward 的场景 |
| **swift**（ModelScope, ms-swift） | 全流程框架：`swift sft/pt/rlhf/infer/deploy/eval/export` 一条龙；支持 600+ LLM；集成 Megatron 并行（TP/PP/CP/EP）、GRPO 家族、vLLM/SGLang 推理加速、AWQ/GPTQ/FP8 量化 | 国内团队开箱即用的推荐 LLM 微调+部署流水线；Megatron-SWIFT 用于大规模预训练/ MoE |
| **accelerate** | 分布式训练抽象（DDP/FSDP/DeepSpeed 一套 API），`accelerate launch` 屏蔽多卡/多机差异 | TRL/SWIFT 底座；单机多卡 SFT 直接用 |
| **deepspeed**（ZeRO） | 显存优化：ZeRO-1 切优化器状态、ZeRO-2 加切梯度、ZeRO-3 连参数也切并支持 CPU/NVMe offload | LoRA 微调一般不需要（FSDP/DDP 足够）；全参数微调大模型或显存吃紧时启用 |
| **megatron-lm** | 张量并行/流水线并行等模型并行，从零预训练大模型的标准栈 | 只有"从头预训练推荐大模型"才需要；微调场景用不上 |

**推荐场景常用组合**：
- P0（起步）：`transformers + peft(LoRA) + trl(SFT)`，单机单卡/多卡 DDP，Qwen2-0.5B/1.5B 级别做 TIGER-like 生成式召回。
- P1（对齐）：SFT 之后加 `trl(DPO)`，用"点击 vs 曝光未点击"构造偏好对，做排序偏好对齐。
- P2（规模）：数据/模型放大后切 `swift` 全流程或 `accelerate + deepspeed ZeRO`。

---

## 5. 推理部署

生成式推荐在线服务的 latency 优化手段（基于 vLLM/SGLang/llama.cpp/TensorRT-LLM 公开文档检索）：

| 引擎 | 定位 | 关键优化手段 | 适合生成式推荐的场景 |
|---|---|---|---|
| **vLLM** | 吞吐优先的通用 serving 引擎 | PagedAttention（KV cache 块式管理，近零碎片）、continuous batching、prefix caching、speculative decoding（EAGLE/Medusa）、多 LoRA batching | 生成式召回主力 serving：高 QPS、多租户 LoRA |
| **SGLang** | 前缀复用 + 结构化生成 | RadixAttention（radix 树自动前缀复用，常开）、约束/JSON 解码原生支持、speculative decoding（EAGLE/EAGLE3） | prompt 前缀高度重复的场景（如固定 instruction + 用户历史）；constrained decoding 保证生成合法 SID |
| **TensorRT-LLM** | NVIDIA 生产级最低延迟 | 算子融合、FP8/INT4 量化、KV cache 优化 | 单请求延迟 SLO 极严、NVIDIA-only 部署 |
| **llama.cpp** | 纯 C/C++、全硬件 | GGUF 量化（2–8bit K-quants）、CPU/Metal/CUDA 混合 offload、OpenAI 兼容 server | 边缘/离线评估、无 GPU 环境的生成式召回验证 |

**生成式推荐在线 latency 优化手段小结**：speculative decoding（小 draft 模型提议、大模型一次验证，加速比取决于接受率）、prefix caching（用户历史/instruction 前缀复用 KV，SGLang RadixAttention 常开、vLLM 需 `--enable-prefix-caching`）、constrained decoding（logits processor / 前缀树约束，保证只生成合法 semantic ID，同时剪掉非法分支）、量化（FP8/INT4/AWQ/GPTQ 降显存提吞吐）、continuous batching（请求级动态批）。

---

## 6. 现有资产借鉴：aifor/model-fs-chat

该仓库（FastChat 基座，Vicuna 时代 LLM 聊天服务，分支 p_main，2025-03 仍在更新）与生成式推荐可复用的部分：

| 目录/文件 | 内容 | 可借鉴点 |
|---|---|---|
| `scripts/train_lora.sh`、`train_vicuna_7b/13b.sh`、`accelerate_tpl_demo.sh` | LoRA/全参数训练脚本、accelerate 分布式模板 | 生成式召回 SFT 的训练脚本起点 |
| `scripts/rlft/` | RL 微调相关脚本 | DPO/GRPO 偏好对齐阶段的参考 |
| `tools/merge_lora_weight.py`、`merge_model_weights.py` | LoRA 合并、权重合并 | 微调后权重合并进主干的流程 |
| `tools/shard_datasets.py` | 数据集分片 | 大规模行为日志预处理参考 |
| `deploy/` + `docs/awq.md`、`gptq.md`、`exllama_v2.md`、`lightllm_integration.md` | 部署文档与量化集成 | 推理量化选型（AWQ/GPTQ）已有内部 know-how |
| `docs/openai_api.md`、`server_arch.md` | FastChat OpenAI 兼容 API 服务架构 | 生成式召回服务可直接套用 OpenAI 兼容接口形态 |
| `config/model_path.yaml`、`models_config.py` | 模型配置管理 | 多模型/多 LoRA 适配器配置管理模式 |

注意：该仓库是 2023–2024 年技术栈（FastChat + Vicuna + 早期 RL），vLLM/SGLang/GRPO 等新组件需按第 4、5 节的新栈补齐，不建议直接沿用其 serving 层。

---

## 7. 落到 flatwhite-torch 的建议（分阶段）

**P0（起步，1–2 人月）**：TIGER-like 生成式召回 + LoRA 微调
- 新增 `flatwhite_torch/models/recall/tiger.py`（待实现）：RQ-VAE 训练脚本（`scripts/gen_sid.py`，对 item 内容 embedding 做残差量化产出 semantic ID）+ encoder-decoder 生成模型（T5-small 或 Qwen2-0.5B + LoRA）；解码侧前缀树约束（Trie）保证合法 item。
- 训练走 `transformers + peft + trl(SFT)`，复用现有 `train/` 的 callback/metric 框架（加生成式 metric：Recall@K/NDCG@K）。
- 数据：复用现有 parquet/TFRecord/Avro 链路，用户行为序列即天然训练样本。
- 评估：与现有 DSSM/双塔召回在同一离线集上对比 Recall@K。

**P1（对齐与服务，2–3 人月）**：
- SFT 后加 DPO：用"点击 vs 曝光未点击"构造偏好对，做排序偏好对齐（`trl DPOTrainer`）。
- 推理部署：vLLM serving + prefix caching（用户历史前缀复用）+ constrained decoding；`export/triton/` 已有框架，可扩展支持 LLM backend。
- 广告侧试点：HLLM-Creator-like 创意生成（小流量 A/B）。

**P2（规模化，待验证）**：
- 生成式出价（AIGB-like 扩散模型）需要 MDP/RL 仿真环境，投入大，待 P0/P1 验证收益后再立项。
- 大规模预训练推荐 foundation model（HSTU-like）需要 Megatron 级 infra，当前不建议。

---

## 参考文献

**生成式召回/推荐**
- Rajput et al., Recommender Systems with Generative Retrieval (TIGER), NeurIPS 2023, arXiv:2305.05065. https://arxiv.org/abs/2305.05065
- Lee et al., Autoregressive Image Generation using Residual Quantization (RQ-VAE), CVPR 2022, arXiv:2203.01941.（semantic ID 的量化基础）
- Zhai et al., Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU), ICML 2024, arXiv:2402.17152. https://arxiv.org/abs/2402.17152
- OneRec: Unifying Retrieve and Rank with Generative Recommender, 快手, arXiv:2502.18965 (2025). https://arxiv.org/abs/2502.18965
- Zheng et al., Adapting LLMs by Integrating Collaborative Semantics for Recommendation (LC-Rec), ICDE 2024, arXiv:2311.09049. https://arxiv.org/abs/2311.09049
- Lee et al., STAR: A Simple Training-free Approach for Recommendations using LLMs, arXiv:2410.16458. https://arxiv.org/abs/2410.16458
- Beyond Fixed Depths and Widths: Optimizing Textual Decoding Tries in LLM-based Generative Recommendation, ACM 2026, DOI 10.1145/3773078.3831786.（Trie 约束解码优化）
- Geng et al., Recommendation as Language Processing (P5), RecSys 2022, arXiv:2203.13366. https://arxiv.org/abs/2203.13366
- Bao et al., TALLRec, RecSys 2023, arXiv:2305.00447. https://arxiv.org/abs/2305.00447
- Li et al., Text Is All You Need (RecFormer), KDD 2023, arXiv:2305.13731. https://arxiv.org/abs/2305.13731
- Ji et al., GenRec, arXiv:2307.00457. https://arxiv.org/abs/2307.00457
- Wu et al., A Survey on Large Language Models for Recommendation, arXiv:2305.19860 (v5 2024-06). https://arxiv.org/abs/2305.19860
- LlamaRec: Two-Stage Recommendation using LLMs for Ranking, arXiv:2311.02089. https://arxiv.org/abs/2311.02089
- SLMRec: Distilling Large Language Models into Small for Sequential Recommendation, arXiv:2405.17890. https://arxiv.org/abs/2405.17890

**生成式广告/竞价**
- AIGB: Generative Auto-bidding via Diffusion Modeling, KDD 2024, arXiv:2405.16141. https://arxiv.org/abs/2405.16141
- RTBAgent: A LLM-based Agent System for Real-Time Bidding, arXiv:2502.00792. https://arxiv.org/abs/2502.00792
- HLLM-Creator: Hierarchical LLM-based Personalized Creative Generation, arXiv:2508.18118. https://arxiv.org/abs/2508.18118
- Mechanism Design for Large Language Models, WWW 2024 Best Paper, arXiv:2310.10826. https://arxiv.org/abs/2310.10826

**训练栈**
- TRL 官方文档（SFT/DPO/GRPO CLI）. https://huggingface.co/docs/trl/main/en/clis
- ms-swift (ModelScope). https://github.com/modelscope/ms-swift
- DeepSpeed ZeRO 论文：Rajbhandari et al., ZeRO, SC 2020.

**推理部署**
- vLLM vs SGLang 对比（RedHat, 2026-10）. https://developers.redhat.com/articles/2026/10/14/vllm-vs-sglang-choosing-the-right-inference-engine-for-your-workload
- SGLang (LMSYS, 2024). https://github.com/sgl-project/sglang
- llama.cpp / GGUF. https://github.com/ggml-org/llama.cpp