import torch.nn as nn

class BiLSTMDecoder(nn.Module):
    """BiLSTM for dynamic sequence modeling."""
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Take last hidden state
        return self.fc(out)
