import torch
import torch.nn as nn


class DeepDensityClassifier(nn.Module):
    def __init__(self, input_dim, args):
        """
        AUSSIE Step 1 Classifier.
        A straightforward MLP operating on raw coordinates [dependents..., angles...].
        Outputs RAW LOGITS (no sigmoid) so exp(logit) = p_data(x) / p_sim(x).
        """
        super().__init__()
        hidden_units = getattr(args, "dnn_hidden_units", [512, 256, 128, 64])
        act_str = getattr(args, "dnn_activation", "relu").lower()
        drop_1 = getattr(args, "dnn_dropout_1", 0.1)
        drop_2 = getattr(args, "dnn_dropout_2", 0.1)
        use_batchnorm = getattr(args, "dnn_use_batchnorm", True)

        act_map = {
            "silu": nn.SiLU,
            "swish": nn.SiLU,
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }
        act_layer = act_map.get(act_str, nn.SiLU)

        layers = []
        current_dim = input_dim

        for idx, units in enumerate(hidden_units):
            layers.append(nn.Linear(current_dim, units))
            layers.append(act_layer())

            if idx < 2:
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(units))
                drop_rate = drop_1 if idx == 0 else drop_2
                if drop_rate > 0:
                    layers.append(nn.Dropout(drop_rate))

            current_dim = units

        # Final linear layer outputs raw logit (no sigmoid activation)
        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
