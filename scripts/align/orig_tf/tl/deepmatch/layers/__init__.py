# -*- coding: utf-8 -*-
# 对齐工具链补丁：原库 tl/deepmatch/layers/__init__.py 引用了 core.py 中不存在的
# 类（Similarity 等），原库自身导入即报错；此处仅导出对齐需要的符号。
from .core import InBatchSoftmaxLayer
