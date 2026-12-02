import cuda.tile as ct

from .matmul import linear
from .matmul import matmul
from .matmul import matmul_split_k

ct.set_backend("xpu")

__all__ = ["linear", "matmul", "matmul_split_k"]
