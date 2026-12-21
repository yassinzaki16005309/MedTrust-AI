"""DenseNet121 for multi-label chest X-ray classification, with MC-Dropout support."""
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.densenet import _DenseLayer


class MedDenseNet(nn.Module):
    """DenseNet121 backbone + dropout + linear head producing raw logits.

    block_drop: dropout inside every dense layer (torchvision's `drop_rate`).
    head_drop : dropout right before the final linear layer.
    The head returns LOGITS; apply sigmoid for probabilities (one per finding).
    """

    def __init__(self, n_outputs=3, pretrained=True, block_drop=0.1, head_drop=0.3):
        super().__init__()
        weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.densenet121(weights=weights, drop_rate=block_drop)
        self.features = net.features                      # ends with BatchNorm (norm5)
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(1024, n_outputs))

    def embed(self, x):
        """Pooled 1024-d features (everything before the dropout + linear head)."""
        f = F.relu(self.features(x))
        return F.adaptive_avg_pool2d(f, 1).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))

    def enable_mc_dropout(self):
        """Eval mode (BatchNorm uses running statistics) but dropout stays ACTIVE.

        torchvision applies the in-block dropout with F.dropout(training=self.training)
        inside _DenseLayer, so there is no nn.Dropout module to switch on. We flip the
        flag on the layer object itself and deliberately do NOT recurse into its children,
        which keeps their BatchNorm layers in eval mode.
        Call model.eval() afterwards to turn dropout off again.
        """
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.training = True
            elif isinstance(m, _DenseLayer):
                m.training = True
        return self
