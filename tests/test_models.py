import pytest
import torch
from signbridge.models.static.mobilenetv3 import MobileNetV3FeatureExtractor
from signbridge.models.dynamic.bilstm import BiLSTMDecoder

def test_mobilenetv3_forward():
    model = MobileNetV3FeatureExtractor(num_classes=10, pretrained=False)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    assert output.shape == (2, 10)

def test_bilstm_forward():
    model = BiLSTMDecoder(input_dim=128, hidden_dim=256, num_classes=50, num_layers=1)
    dummy_input = torch.randn(2, 30, 128) # Batch, Seq, Feat
    output = model(dummy_input)
    assert output.shape == (2, 50)
