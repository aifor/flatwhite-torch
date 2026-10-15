# -*- coding: utf-8 -*-
"""构建动态 embedding 的 C++ 扩展（DynamicHashMap）。

用法：
    cd <repo> && python setup.py build_ext --inplace

产物为 flatwhite_torch/embedding/_dyn_emb*.so。
扩展是可选的：dynamic.py 在 import 失败时自动降级为纯 Python dict 实现。
"""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name="flatwhite_torch_dyn_emb",
    version="0.1.0",
    packages=[],  # 只构建 C++ 扩展，不打包 Python 包，避免自动发现报错
    ext_modules=[
        CppExtension(
            "flatwhite_torch.embedding._dyn_emb",
            sources=[
                "flatwhite_torch/embedding/csrc/hash_map.cpp",
                "flatwhite_torch/embedding/csrc/dyn_emb.cpp",
            ],
            extra_compile_args=["-O2", "-std=c++20"],  # torch>=2.4 头文件要求 C++20
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
