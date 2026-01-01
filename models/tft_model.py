import torch import torch.nn as nn

class TemporalForexTransformer(nn.Module): def init(self, input_dim, hidden_dim, n_heads): super(TemporalForexTransformer, self).init() self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True) self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=n_heads) self.classifier = nn.Sequential( nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 3) # [Sell, Hold, Buy] )

def forward(self, x):
    lstm_out, _ = self.lstm(x)
    # Context-aware attention over temporal features
    attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
    logits = self.classifier(attn_out[:, -1, :])
    return torch.softmax(logits, dim=1)