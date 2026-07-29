import torch.nn as nn
import torch

class TransformerEncoderDecoder(nn.Module):
    """Transformer Encoder for dynamic sequence modeling."""
    def __init__(self, input_dim: int, num_classes: int, nhead: int = 8, num_layers: int = 4, dim_feedforward: int = 512):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 256)
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.embedding(x)
        out = self.transformer(x)
        out = out.mean(dim=1) # Global average pooling
        return self.fc(out)
