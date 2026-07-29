import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

class MobileNetV3FeatureExtractor(nn.Module):
    """MobileNetV3 for static sign language frame feature extraction."""
    def __init__(self, num_classes: int = 26, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.model = mobilenet_v3_small(weights=weights)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        return self.model(x)
