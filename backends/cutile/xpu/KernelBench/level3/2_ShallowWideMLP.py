from backends.utils.cutile_xpu_utils.mlp import MLP


class Model(MLP):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super().__init__(input_size, hidden_layer_sizes, output_size)
