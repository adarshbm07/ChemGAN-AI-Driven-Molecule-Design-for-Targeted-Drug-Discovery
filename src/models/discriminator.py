import torch
import torch.nn as nn

class Discriminator(nn.Module):

    def __init__(
        self,
        seq_len,
        vocab_size,
        hidden_dim=256
    ):
        super().__init__()

        input_dim = seq_len * vocab_size

        self.model = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.LeakyReLU(0.2),

            nn.Dropout(0.3),

            nn.Linear(
                hidden_dim,
                hidden_dim // 2
            ),

            nn.LeakyReLU(0.2),

            nn.Dropout(0.3),

            nn.Linear(
                hidden_dim // 2,
                1
            )
        )

    def forward(self, x):

        x = x.view(
            x.size(0),
            -1
        )

        logits = self.model(x)

        return logits