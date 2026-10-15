# Triton 部署 runbook：ckpt → 导出 → 上线

本机（CPU）只能做到第 3 步；第 4 步起需要在 GPU 机器上执行。

## 0. 环境

```bash
uv sync --extra serve   # tritonclient（CPU 可装）
# GPU 机器另需：uv sync --extra trt   # TensorRT 导出用
# tritonserver 用官方 docker 镜像，无需本地安装
docker pull nvcr.io/nvidia/tritonserver:24.08-py3
```

## 1. 训练 ckpt → ONNX

```bash
python - <<'EOF'
import torch
from flatwhite_torch.models.registry import build_model
from flatwhite_torch.features.config import schema_from_yaml
from flatwhite_torch.export.export import export_onnx

schema = schema_from_yaml("configs/example_schema.yaml")
model = build_model("wdl", schema, {"embedding_dim": 8})
model.load_state_dict(torch.load("checkpoints/wdl_e2.pt", map_location="cpu"))

# sample_batch：key 顺序即 Triton input 名，shape 决定静态维
sample_batch = {
    "sparse:user_id": torch.zeros(32, 4, dtype=torch.long),
    "sparse:item_id": torch.zeros(32, 4, dtype=torch.long),
    "dense": torch.zeros(32, 3),
    "label": torch.zeros(32),
}
export_onnx(model, sample_batch, "artifacts/wdl.onnx")
EOF
```

ONNX 版 backend 用 `onnxruntime`。要 TensorRT 加速（GPU 机器）：

```bash
python - <<'EOF'
import torch
from flatwhite_torch.export.tensorrt import export_to_tensorrt
# model / sample_batch 同上
export_to_tensorrt(model, sample_batch, "artifacts/wdl.plan",
                   fp16=True, min_batch=1, opt_batch=64, max_batch=256)
EOF
```

## 2. 生成 model repository

```bash
python - <<'EOF'
import torch
from flatwhite_torch.export.triton import gen_model_repo, io_from_sample_batch

sample_batch = { ... }  # 同上
inputs, outputs = io_from_sample_batch(sample_batch, out_names=["prob"])
gen_model_repo("wdl", "./model_repo", "artifacts/wdl.onnx",
               backend="onnxruntime", inputs=inputs, outputs=outputs,
               max_batch_size=1024, preferred_batch_size=[16, 64])
# 产物：model_repo/models/wdl/{config.pbtxt,1/model.onnx}
EOF
```

backend=tensorrt 时把 `artifacts/wdl.plan` 传进去即可（config.pbtxt 自动写 `backend: "tensorrt"`）。

## 3. 本地校验（CPU 可做）

```bash
cat model_repo/models/wdl/config.pbtxt   # 检查 input/output 名、dims、dtype
python -m pytest tests/test_triton_repo.py -q
```

## 4. 启动 tritonserver（GPU 机器）

```bash
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 \
  -v $PWD/model_repo:/models \
  nvcr.io/nvidia/tritonserver:24.08-py3 \
  tritonserver --model-repository=/models
# 日志出现 "Started GRPCInferenceService at 0.0.0.0:8001" 即就绪
```

## 5. 客户端验证

```bash
python -m flatwhite_torch.export.triton.triton_client_example \
  --url localhost:8000 --model wdl --schema configs/example_schema.yaml
```

## 6. 压测要点

```bash
# perf_analyzer 在 tritonserver 镜像内自带（另起容器或 exec 进去）
perf_analyzer -m wdl --concurrency-range 1:64 -b 64 -f perf.csv
```

- 先看 P99 latency 是否达标，再看吞吐；dynamic_batching 的
  preferred_batch_size 按线上真实 batch 分布调。
- TRT engine 的 min/opt/max batch 要覆盖压测的 batch 范围，
  否则会出现"超出 profile max"报错，需重建 engine。
- 召回双塔：user/item tower 分开导出、分别部署（forward_fn="encode_user"），
  离线算好 item 向量进向量库，在线只走 user tower。
