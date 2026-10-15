# 训练 + 评估 + TensorBoard 看板 runbook

## 1. 训练（带 metric / callback / tensorboard）

```bash
uv sync --extra dev   # 含 pytest + tensorboard

python -m flatwhite_torch.train.train \
  --schema configs/example_schema.yaml \
  --data-root /data/train \
  --train-config configs/example_model.yaml \
  --epochs 10 --batch-size 4096 \
  --metrics auc,logloss \
  --tensorboard-dir ./runs/exp1 \
  --early-stopping-patience 3 \
  --checkpoint-dir ./ckpts/exp1 --checkpoint-best
```

参数说明：
- `--metrics`：逗号分隔，走 `train/metrics.py` 的 `METRICS` 注册表
  （auc/logloss/accuracy/precision/recall/f1/mse/mae）。
- `--tensorboard-dir`：每 epoch 写 `train/loss`、`train/<metric>`、
  `train/lr`，并 `add_hparams` 记录模型配置。
- `--early-stopping-patience`：monitor=train loss，`patience` 个 epoch
  无改善即停（可在代码里换 monitor 为某个 metric）。
- `--checkpoint-dir`：存 `last.pt`（每 epoch）；加 `--checkpoint-best`
  再按最优 monitor 存 `best.pt`（含 optimizer 可配 `save_optimizer`）。
- 以上全不传：行为与旧版一致（打印 loss + 每 epoch 存 `--save-dir`）。

看板：

```bash
tensorboard --logdir ./runs --port 6006
```

## 2. 离线评估（打分）

```python
from flatwhite_torch.infer import Predictor
from flatwhite_torch.train.dataloader import build_dataloader
from flatwhite_torch.train.metrics import build_metric

p = Predictor.from_checkpoint("wdl", "./ckpts/exp1/best.pt",
                              "configs/example_schema.yaml",
                              {"task": "binary", "embedding_dim": 8, ...})
loader = build_dataloader("configs/example_schema.yaml",
                          "/data/eval", batch_size=4096)

auc, ll = build_metric("auc"), build_metric("logloss")
for batch in loader:
    out = p.predict(batch)   # forward 输出无 label，从 batch 取
    auc.update(batch["label"], out["prob"])
    ll.update(batch["label"], out["prob"])
print("AUC:", auc.compute(), "LogLoss:", ll.compute())
```

注意：模型 forward 输出不含 label；`batch_predict(loader)` 是纯打分
流（输出 dict 的 generator），要算 metric 请用 `p.predict(batch)` 并从
batch 取 label，如上例。

## 3. 召回向量导出（双塔）

```python
paths = p.export_vectors(loader, "./vec_out", chunk_batches=50, fmt="parquet")
# 每块一个 parquet：user_vec / item_vec（list<float> 列）
```

## 4. 代码里直接用 callback/metric

```python
from flatwhite_torch.train.callbacks import (
    CallbackList, CheckpointCallback, EarlyStopping,
    LRSchedulerCallback, TensorBoardCallback)
from flatwhite_torch.train.metrics import build_metric
from flatwhite_torch.train.train import train_one_epoch

cbs = [EarlyStopping(patience=3),
       CheckpointCallback("./ckpts", save_best=True),
       LRSchedulerCallback(lambda opt: torch.optim.lr_scheduler.StepLR(
           opt, step_size=1, gamma=0.9)),
       TensorBoardCallback("./runs/exp1", hparams={"model": "wdl"})]
metrics = {"auc": build_metric("auc"), "logloss": build_metric("logloss")}
for epoch in range(10):
    avg, state = train_one_epoch(model, loader, opt, device,
                                 "binary_ce", {}, epoch=epoch,
                                 callbacks=cbs, metrics=metrics)
    if state["stop_training"]:
        break
```

多任务：在 `metrics` 传 `{label_name: MetricSet}`（见
`train/metrics.py:multitask_metric_sets`），state["metrics"] 的 key 为
`<label>/<metric>`。
