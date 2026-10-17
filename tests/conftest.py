"""pytest 共享 fixture。

说明：rank/export 系列测试同时支持两种运行方式——
  1. 原生方式：python tests/test_rank_models.py --data-root <dir>（走 main()，读真实 parquet）
  2. pytest 方式：本文件提供 schema/loader fixture，loader 用合成 batch（不依赖数据文件）
"""
import pytest

from flatwhite_torch.features.config import schema_from_yaml


@pytest.fixture(scope="session")
def schema():
    return schema_from_yaml("configs/example_schema.yaml")


@pytest.fixture()
def loader(schema):
    """合成 batch 的极简 loader（测试只取 next(iter(loader))）。"""
    from test_rank_models_batch3 import make_batch
    # bsz=256：与原生 main() 的 build_from_schema(batch_size=256) 一致，
    # _forward_ok 硬编码检查 logit 形状 (256, 1)
    return [make_batch(schema, bsz=256, seed=42)]
