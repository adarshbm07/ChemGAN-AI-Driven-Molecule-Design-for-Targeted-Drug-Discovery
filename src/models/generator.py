import torch
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):

    def __init__(
        self,
        latent_dim,
        seq_len,
        vocab_size,
        hidden_dim=256,
        temperature=0.8
    ):
        super().__init__()

        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.temperature = temperature

        self.network = nn.Sequential(

            nn.Linear(latent_dim, hidden_dim),

            nn.BatchNorm1d(hidden_dim),

            nn.LeakyReLU(0.2),

            nn.Linear(
                hidden_dim,
                hidden_dim * 2
            ),

            nn.BatchNorm1d(
                hidden_dim * 2
            ),

            nn.LeakyReLU(0.2),

            nn.Linear(
                hidden_dim * 2,
                seq_len * vocab_size
            )
        )

    def forward(self, z):

        logits = self.network(z)

        logits = logits.view(
            -1,
            self.seq_len,
            self.vocab_size
        )

        return logits

    def sample(self, z):

        logits = self.forward(z)

        probs = F.gumbel_softmax(
            logits,
            tau=self.temperature,
            hard=False,
            dim=-1
        )

        return probs