import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ResNet50FeatureExtractor(nn.Module):
    """ResNet50 for static sign language frame feature extraction."""
    def __init__(self, num_classes: int = 26, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.model = resnet50(weights=weights)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        
    def forward(self, x):
        return self.model(x)
