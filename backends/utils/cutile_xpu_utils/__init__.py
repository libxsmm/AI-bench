import cuda.tile as ct

from .matmul import linear
from .matmul import matmul

ct.set_backend("xpu")

__all__ = ["linear", "matmul"]
