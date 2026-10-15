# -*- coding: utf-8 -*-
"""密文列加解密基础：密钥提供者抽象 + AES-GCM 列值加解密。

设计说明（对应原库 data_io/avro_cypher_dataparser.py 的语义）：
    原库的 "cipher" 本质是列名级映射：开启 cipher 时，Hive 表里的特征列
    名为 ``cipher_prefix + 原列名``（label 列不加密）；真正的加解密发生在
    Hive/数仓层，parser 里没有任何密码学代码，只是把带前缀的列名映射回
    原特征名（trans_info）。

    torch 版改为显式的列值级加密：parquet 里密文列存 AES-GCM 密文
    （binary 类型），读取时在本模块解密。注意这是语义变更——原库的行级/
    表级加密语义 parquet 无法直接表达，迁移需要数据侧配合重写，
    详见 README 的"密文链路迁移指南"。

安全要求：
    - 密钥绝不出现在代码、日志、异常信息里；
    - KeyProvider 只在内存中持有密钥字节，不落盘、不打印。
"""

from __future__ import annotations

import base64
import logging
import os
from abc import ABC, abstractmethod
from typing import Dict, Optional

log = logging.getLogger("flatwhite-cipher")

#: AES-GCM nonce 长度（字节）
_NONCE_LEN = 12


class KeyProvider(ABC):
    """密钥提供者抽象：按 key_id 返回原始密钥字节。"""

    @abstractmethod
    def get_key(self, key_id: str) -> bytes:
        """返回 key_id 对应的密钥（AES-128/192/256，即 16/24/32 字节）。"""


class EnvKeyProvider(KeyProvider):
    """从环境变量读取密钥。

    变量名规则：``{prefix}{KEY_ID}``，默认前缀 ``FLATWHITE_CIPHER_KEY_``，
    key_id 会转大写。变量值为 base64 编码的密钥字节。
    """

    def __init__(self, prefix: str = "FLATWHITE_CIPHER_KEY_"):
        self.prefix = prefix

    def get_key(self, key_id: str) -> bytes:
        name = self.prefix + key_id.upper()
        raw = os.environ.get(name)
        if not raw:
            # 不在异常里带出 key_id 以外的内容，更不带密钥
            raise KeyError(f"环境变量 {name} 未设置")
        try:
            key = base64.b64decode(raw.strip())
        except Exception as e:
            raise ValueError(f"环境变量 {name} 不是合法 base64") from e
        _check_key_len(key, name)
        return key


class FileKeyProvider(KeyProvider):
    """从文件读取密钥：key_id -> 文件路径的映射。

    文件内容为 base64 编码的密钥（首行），文件权限建议 600。
    """

    def __init__(self, key_files: Dict[str, str]):
        self.key_files = dict(key_files)

    def get_key(self, key_id: str) -> bytes:
        path = self.key_files.get(key_id)
        if not path:
            raise KeyError(f"key_id {key_id!r} 没有配置文件路径")
        with open(path, "r", encoding="utf-8") as f:
            raw = f.readline().strip()
        try:
            key = base64.b64decode(raw)
        except Exception as e:
            raise ValueError(f"密钥文件 {path} 内容不是合法 base64") from e
        _check_key_len(key, path)
        return key


class DictKeyProvider(KeyProvider):
    """内存字典密钥源，主要用于测试。生产环境不要用。"""

    def __init__(self, keys: Dict[str, bytes]):
        self._keys = {k: bytes(v) for k, v in keys.items()}

    def get_key(self, key_id: str) -> bytes:
        try:
            return self._keys[key_id]
        except KeyError:
            raise KeyError(f"key_id {key_id!r} 不存在") from None


def _check_key_len(key: bytes, where: str) -> None:
    if len(key) not in (16, 24, 32):
        raise ValueError(
            f"{where} 的密钥长度为 {len(key)} 字节，"
            "AES 要求 16/24/32 字节")


def generate_key(bits: int = 256) -> bytes:
    """生成随机 AES 密钥（测试/初始化用），返回原始字节。"""
    if bits not in (128, 192, 256):
        raise ValueError("bits 须为 128/192/256")
    return os.urandom(bits // 8)


def encrypt_value(plaintext: bytes, key: bytes) -> bytes:
    """AES-GCM 加密单值。

    输出格式：``nonce(12B) || ciphertext || tag(16B)``，可直接存 parquet
    binary 列。每次调用 nonce 随机，保证同明文密文不同。
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    _check_key_len(key, "encrypt_value")
    nonce = os.urandom(_NONCE_LEN)
    ct = AESGCM(key).encrypt(nonce, plaintext, None)
    return nonce + ct


def decrypt_value(blob: bytes, key: bytes) -> bytes:
    """AES-GCM 解密单值，blob 格式同 encrypt_value 输出。

    密钥错误或数据被篡改时抛出异常（cryptography 的 InvalidTag），
    调用方按 on_decrypt_error 策略处理。
    """
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    _check_key_len(key, "decrypt_value")
    if len(blob) < _NONCE_LEN + 16:
        raise ValueError("密文长度非法（过短）")
    nonce, ct = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
    return AESGCM(key).decrypt(nonce, ct, None)
