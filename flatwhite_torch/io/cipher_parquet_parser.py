# -*- coding: utf-8 -*-
"""密文列 parquet 解析器。

``CipherParquetParser`` 继承 ``ParquetParser``，在投列读取之后、
batch 组装之前对密文列做 AES-GCM 解密。用法上是 ParquetParser 的
直接替换（data.Dataset 无需改动）。

密文列约定（写入侧）：
    - parquet 里密文列为 binary 类型，单值为
      ``nonce(12B) || ciphertext || tag(16B)``（见 cipher.encrypt_value）；
    - 同一列可用同一 key_id，也可按列配置不同 key_id；
    - 解密出的字节按列配置解码（默认 utf8 转 str，raw 保留 bytes）。

限制（必须读）：
    1. 密文列不支持谓词下推按明文过滤——filter 只能作用在明文列上，
       对密文列写 filter 会按密文比较，结果无意义；
    2. 这是列值级加密，与原库 avro_cypher 的"列名前缀 + 数仓层解密"
       语义不同，迁移需要数据侧重写，见 README 迁移指南。
"""

from __future__ import annotations

import logging
from typing import Dict, Iterator, List, Optional, Tuple

from .cipher import KeyProvider, decrypt_value
from .parquet_parser import ParquetParser

log = logging.getLogger("flatwhite-cipher")

#: 解密失败处理策略
_ON_ERROR_CHOICES = ("raise", "skip", "null")


class CipherParquetParser(ParquetParser):
    """带列值解密的 parquet 解析器。"""

    def __init__(self, schema, data_root: str, partitioning: str = "hive",
                 cipher_columns: Optional[Dict[str, Dict]] = None,
                 key_provider: Optional[KeyProvider] = None,
                 default_key_id: Optional[str] = None,
                 on_decrypt_error: str = "raise"):
        """
        Args:
            cipher_columns: ``{列名: {"key_id": ..., "decode": "utf8"|"raw"}}``；
                key_id 缺省时用 default_key_id，decode 缺省 "utf8"。
            key_provider: 密钥提供者；cipher_columns 非空时必填。
            default_key_id: 默认 key_id。
            on_decrypt_error: 解密失败策略：
                - "raise"：直接抛异常（默认）；
                - "skip"：丢弃该行；
                - "null"：该值置 None。
        """
        super().__init__(schema, data_root, partitioning)
        self.cipher_columns = dict(cipher_columns or {})
        if on_decrypt_error not in _ON_ERROR_CHOICES:
            raise ValueError(
                f"on_decrypt_error 须为 {_ON_ERROR_CHOICES} 之一")
        self.on_decrypt_error = on_decrypt_error
        self.default_key_id = default_key_id
        self.key_provider = key_provider
        if self.cipher_columns and key_provider is None:
            raise ValueError("配置了密文列但未提供 key_provider")
        # key_id -> key bytes 缓存，避免每行重复读取
        self._key_cache: Dict[str, bytes] = {}

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _key_for(self, key_id: str) -> bytes:
        if key_id not in self._key_cache:
            # KeyProvider 内部保证不泄露密钥内容
            self._key_cache[key_id] = self.key_provider.get_key(key_id)
        return self._key_cache[key_id]

    def _decrypt_one(self, col: str, value):
        """解密单个值；返回 (ok, 解密后值)。"""
        cfg = self.cipher_columns[col]
        key_id = cfg.get("key_id") or self.default_key_id
        if not key_id:
            raise ValueError(f"密文列 {col!r} 未配置 key_id")
        if value is None:
            return True, None
        if not isinstance(value, (bytes, bytearray)):
            raise TypeError(
                f"密文列 {col!r} 期望 binary 类型，实际 {type(value).__name__}")
        plain = decrypt_value(bytes(value), self._key_for(key_id))
        decode = cfg.get("decode", "utf8")
        if decode == "raw":
            return True, plain
        if decode == "utf8":
            return True, plain.decode("utf-8")
        raise ValueError(f"密文列 {col!r} 不支持的 decode: {decode!r}")

    def _decrypt_batch(self, raw: Dict[str, list]) -> Optional[Dict[str, list]]:
        """对一个原始 batch 的密文列解密；skip 策略下可能返回 None。"""
        if not self.cipher_columns:
            return raw
        bad_rows = set()
        for col in self.cipher_columns:
            if col not in raw:
                continue
            vals = raw[col]
            for i, v in enumerate(vals):
                try:
                    ok, new_v = self._decrypt_one(col, v)
                except Exception as e:
                    # 只记录列名和行号，不记录密钥与密文内容
                    log.warning("解密失败 列=%s 行=%d 原因=%s",
                                col, i, type(e).__name__)
                    if self.on_decrypt_error == "raise":
                        raise RuntimeError(
                            f"密文列 {col!r} 第 {i} 行解密失败 "
                            f"({type(e).__name__})") from e
                    if self.on_decrypt_error == "null":
                        vals[i] = None
                        continue
                    # skip
                    bad_rows.add(i)
                    continue
                vals[i] = new_v
        if bad_rows and self.on_decrypt_error == "skip":
            keep = [i for i in range(len(next(iter(raw.values()))))
                    if i not in bad_rows]
            if not keep:
                return None
            return {k: [v[i] for i in keep] for k, v in raw.items()}
        return raw

    # ------------------------------------------------------------------
    # 覆盖父类批读：在产出前解密
    # ------------------------------------------------------------------
    def _iter_plan(self, plan: List[Tuple[str, List[int]]],
                   batch_rows: int = 4096) -> Iterator[Dict[str, list]]:
        for raw in super()._iter_plan(plan, batch_rows):
            out = self._decrypt_batch(raw)
            if out is not None:
                yield out
