import torch.nn as nn

class SimpleLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate=0.2):
        super(SimpleLSTMModel, self).__init__()

        # No dropout inside / between LSTM layers
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            # no dropout argument here
        )

        # Dropout only after LSTM, before the final fully connected layer
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)          # out shape: (batch, seq_len, hidden_size)
        out = out[:, -1, :]            # take last timestep
        out = self.dropout(out)        # apply dropout on final LSTM representation
        return self.fc(out)