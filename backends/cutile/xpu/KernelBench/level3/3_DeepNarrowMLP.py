from cutile_xpu_utils.mlp import MLP


class Model(MLP):
    autotune_narrow_prefetch = True
