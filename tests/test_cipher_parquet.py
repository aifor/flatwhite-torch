# -*- coding: utf-8 -*-
"""密文列 parquet 解析测试。

安全说明：全部密钥均为测试内临时生成（os.urandom），绝不使用真实密钥；
密钥不写文件、不进日志。parquet 测试数据写 /tmp，跑完即删。
"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyarrow as pa
import pyarrow.parquet as pq

from flatwhite_torch.features.schema import (
    FeatureSchema,
    FeatureSpec,
    FeatureType,
    LabelSpec,
    ValueType,
)
from flatwhite_torch.io import (
    CipherParquetParser,
    DictKeyProvider,
    EnvKeyProvider,
    FileKeyProvider,
    decrypt_value,
    encrypt_value,
    generate_key,
)

PASS = []
FAIL = []


def check(name, cond):
    (PASS if cond else FAIL).append(name)
    print(("PASS " if cond else "FAIL ") + name)


N = 200


def make_schema():
    return FeatureSchema(
        features=[
            FeatureSpec(name="f1", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.STRING),
            FeatureSpec(name="secret", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.STRING),
            FeatureSpec(name="secret_raw", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.STRING),
        ],
        label=LabelSpec(name="label", value_type=ValueType.FLOAT32),
    )


def write_data(root, key):
    """写合成 parquet：f1 明文、secret/secret_raw 为 AES-GCM 密文列。"""
    f1_vals = [f"cate_{i % 17}" for i in range(N)]
    secret_vals = [f"user_phone_{i:05d}" for i in range(N)]
    raw_vals = [f"raw_token_{i}".encode() for i in range(N)]
    enc = [encrypt_value(s.encode("utf-8"), key) for s in secret_vals]
    enc_raw = [encrypt_value(b, key) for b in raw_vals]
    labels = [float(i % 2) for i in range(N)]
    t = pa.table({
        "f1": pa.array(f1_vals, type=pa.string()),
        "secret": pa.array(enc, type=pa.binary()),
        "secret_raw": pa.array(enc_raw, type=pa.binary()),
        "label": pa.array(labels, type=pa.float32()),
    })
    os.makedirs(root, exist_ok=True)
    pq.write_table(t, os.path.join(root, "part-0.parquet"))
    return secret_vals, raw_vals, f1_vals


def collect(parser):
    out = {}
    for b in parser.iter_batches(batch_rows=64):
        for k, v in b.items():
            out.setdefault(k, []).extend(v)
    return out


# ---------- 1. 正常加解密 ----------
key = generate_key(256)
root = tempfile.mkdtemp(prefix="cipher_test_")
secret_vals, raw_vals, f1_vals = write_data(root, key)
schema = make_schema()
kp = DictKeyProvider({"k1": key})
parser = CipherParquetParser(
    schema, root,
    cipher_columns={"secret": {"key_id": "k1"},
                    "secret_raw": {"key_id": "k1", "decode": "raw"}},
    key_provider=kp,
)
data = collect(parser)
check("行数正确", len(data["secret"]) == N)
check("密文列解密与原文一致", data["secret"] == secret_vals)
check("raw 解码保留 bytes", data["secret_raw"] == raw_vals
      and all(isinstance(v, bytes) for v in data["secret_raw"]))
check("明文列不受影响", data["f1"] == f1_vals)
check("label 列不受影响", data["label"] == [float(i % 2) for i in range(N)])

# ---------- 2. 密钥错误时的三种策略 ----------
wrong_kp = DictKeyProvider({"k1": generate_key(256)})

# raise
p_raise = CipherParquetParser(
    schema, root, cipher_columns={"secret": {"key_id": "k1"}},
    key_provider=wrong_kp, on_decrypt_error="raise")
try:
    collect(p_raise)
    check("raise 策略抛异常", False)
except RuntimeError as e:
    check("raise 策略抛异常", True)
    # 异常信息不得包含密钥材料（密钥是随机字节，hex 不应出现在消息里）
    check("异常不泄露密钥", key.hex() not in str(e))

# null
p_null = CipherParquetParser(
    schema, root, cipher_columns={"secret": {"key_id": "k1"}},
    key_provider=wrong_kp, on_decrypt_error="null")
d_null = collect(p_null)
check("null 策略行数不变", len(d_null["secret"]) == N)
check("null 策略失败值置 None", all(v is None for v in d_null["secret"]))
check("null 策略明文列仍正常", d_null["f1"] == f1_vals)

# skip
p_skip = CipherParquetParser(
    schema, root, cipher_columns={"secret": {"key_id": "k1"}},
    key_provider=wrong_kp, on_decrypt_error="skip")
d_skip = collect(p_skip)
check("skip 策略丢弃坏行", len(d_skip.get("secret", [])) == 0)
check("skip 策略各列等长", len(set(len(v) for v in d_skip.values())) == 1
      if d_skip else True)

# ---------- 3. KeyProvider ----------
import base64
os.environ["FLATWHITE_CIPHER_KEY_K2"] = base64.b64encode(key).decode()
env_kp = EnvKeyProvider()
check("EnvKeyProvider 读取", env_kp.get_key("k2") == key)
check("EnvKeyProvider 大小写不敏感", env_kp.get_key("K2") == key)
del os.environ["FLATWHITE_CIPHER_KEY_K2"]

kf = tempfile.NamedTemporaryFile(
    mode="w", suffix=".key", delete=False, dir="/tmp")
kf.write(base64.b64encode(key).decode() + "\n")
kf.close()
file_kp = FileKeyProvider({"k3": kf.name})
check("FileKeyProvider 读取", file_kp.get_key("k3") == key)
os.unlink(kf.name)

# ---------- 4. 加解密原语 ----------
check("同明文每次密文不同（随机 nonce）",
      encrypt_value(b"abc", key) != encrypt_value(b"abc", key))
check("加解密往返", decrypt_value(encrypt_value(b"hello", key), key) == b"hello")
try:
    decrypt_value(encrypt_value(b"hello", key), generate_key(256))
    check("错密钥解密失败", False)
except Exception:
    check("错密钥解密失败", True)
try:
    decrypt_value(b"too-short", key)
    check("过短密文报错", False)
except ValueError:
    check("过短密文报错", True)

shutil.rmtree(root, ignore_errors=True)

print(f"\n共 {len(PASS)} 通过，{len(FAIL)} 失败")
if FAIL:
    print("失败项:", FAIL)
    sys.exit(1)
