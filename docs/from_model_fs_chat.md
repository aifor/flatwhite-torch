# model-fs-chat 可借鉴组件清单

> 日期：2026-10-16 ｜ 用途：flatwhite-torch 引入 SLM/LLM 生成式推荐架构时，复用 aifor/model-fs-chat 的现有能力
> 说明：基于对仓库的只读分析整理；未逐行审计全部实现，搬运前请再核对目标文件。

## 0. 仓库定位

`aifor/model-fs-chat` 是 FastChat 的 fork（README 注明 "inherited from FastChat"），定位是 chat LLM 的训练 / 服务 / 评估平台。

**技术栈**（requirements.txt）：transformers、peft、trl、accelerate、deepspeed、bitsandbytes、vllm / sglang / lightllm（推理 worker）、AWQ / GPTQ / exllama（量化）、gradio、fastapi。

**明确没有**：megatron、swift；`trl` 只用到了 DPO，`PPO / PPOv2 / KTO / RLOO` 目录是空 stub（仅 `__init__.py`），没有 GRPO。

**目录骨架**：`fastchat/train/`（sft / pt / rlft / dataloader / config）、`fastchat/serve/`（inference + 各类 worker + openai_api_server）、`fastchat/model/`（model_adapter 等）、`fastchat/llm_judge/`（评估）、`fastchat/protocol/`（API 协议）、`fastchat/modules/`（量化）、`fastchat/data/`（数据处理脚本）、`scripts/`（训练/RL 启动脚本）、`deploy/`。

## 1. 组件清单

| # | 文件路径 | 一句话功能 | 复用方式 | 优先级 |
|---|---|---|---|---|
| 1 | `fastchat/train/rlft/dpo/`（train_dpo.py、trainer.py、callback.py SyncRefModelCallback） | 基于 trl+deepspeed+peft 的 DPO 偏好对齐训练，含 reference model 同步回调 | 改写：pair 数据管线适配推荐偏好对（曝光未点 vs 点击） | 高 |
| 2 | `fastchat/train/rlft/rm/`（train_reward.py、trainer.py、rm_utils.py valuehead、metric.py） | pairwise reward model 训练 + value head 挂载/修复工具 | 改写：广告/竞价场景的 reward 建模 | 高 |
| 3 | `fastchat/train/training_utils.py` | find_all_linear_names（LoRA target 自动发现）、save_deepspeed_model/lora、trainer_save_model_safe、galore/loraplus optimizer | 直接搬部分函数 | 高 |
| 4 | `fastchat/train/config/`（ds_z2.json、ds_z3.json、ds_z2_adam_rl.json 等） | deepspeed ZeRO-2/3、offload、RL 专用配置模板 | 直接搬 | 高 |
| 5 | `fastchat/train/train_lora.py` + `scripts/train_lora.sh` | deepspeed + LoRA SFT 训练入口（含分布式初始化、rope/tokenizer patch 流程） | 改写为生成式推荐 SFT 入口 | 高 |
| 6 | `fastchat/protocol/openai_api_protocol.py` | OpenAI 兼容的 chat/completions/embeddings 请求响应协议定义 | 直接搬（去 vision 相关） | 高 |
| 7 | `fastchat/serve/vllm_worker.py` + `openai_api_server.py` | vLLM 推理 worker + OpenAI 兼容 serving 服务 | 协议直接用，worker 借鉴思路 | 高 |
| 8 | `fastchat/train/sft/trainer_callback.py`（PeftSavingCallback） | 正确保存 PEFT adapter 而非全量模型 | 直接搬 | 中 |
| 9 | `fastchat/train/training_args.py`（TrainArguments、AlignmentArguments） | 训练参数体系（含对齐任务专用参数） | 借鉴思路 | 中 |
| 10 | `fastchat/serve/inference.py`（generate_stream、prepare_logits_processor） | 流式生成 + temperature/top_p/top_k/repetition_penalty 采样器组装 | 借鉴思路 | 中 |
| 11 | `fastchat/serve/trt_worker.py` | TensorRT-LLM 推理 worker 封装 | 借鉴（flatwhite-torch 已有 TRT 导出） | 中 |
| 12 | `fastchat/train/rlft/data_util/`（collactor.py 等） | DPO pair 数据 collator | 改写 | 中 |
| 13 | `fastchat/llm_judge/`（common.py、gen_judgment.py） | LLM-as-judge 评估框架 | 借鉴思路（生成式推荐离线评估） | 中 |
| 14 | `fastchat/train/dataloader/load_data.py` | load_file/parquet/arrow datasets、多数据混合、缓存路径 | 借鉴（flatwhite-torch 已有自有 parser 体系） | 中 |
| 15 | `fastchat/model/model_adapter.py` | 多模型加载注册表 | 只借鉴思路（flatwhite-torch 已有 registry） | 低 |
| 16 | `fastchat/modules/`（awq.py、gptq.py、exllama.py） | 量化模型加载 | 暂不需要（vllm 已覆盖） | 低 |
| 17 | `fastchat/data/`（clean_sharegpt.py、merge_datasets.py 等） | 对话数据清洗/合并/分片脚本 | 思路借鉴 | 低 |

## 2. 关键结论

真正有代码价值的是 **DPO 和 RM 两条 RL 管线 + deepspeed 配置 + LoRA 训练入口 + vLLM serving**；PPO/GRPO 指望不上（空目录）。

建议生成式推荐落地三步走：

1. **SFT**：改写 `train_lora.py` 为生成式推荐 SFT 入口（semantic ID 序列生成）
2. **DPO**：改写 `rlft/dpo`，偏好对 = 曝光未点 vs 点击
3. **Serving**：`protocol/openai_api_protocol.py` 直接搬，vLLM worker 借鉴思路
