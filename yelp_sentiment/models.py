"""The three networks trained from scratch."""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class ReviewMLP(nn.Module):
    """TF-IDF vector -> ReLU layers -> logits.

    The first layer is Linear(input_dim, hidden[0]) computed as a weighted sum of embedding
    rows, so the 100,000-wide input never has to be made dense.
    """

    def __init__(self, input_dim, n_classes, hidden=(512,), dropout=0.3):
        super().__init__()
        bound = input_dim ** -0.5  # nn.Linear's default range
        self.input_layer = nn.EmbeddingBag(input_dim, hidden[0], mode="sum")
        self.input_bias = nn.Parameter(torch.empty(hidden[0]))
        nn.init.uniform_(self.input_layer.weight, -bound, bound)
        nn.init.uniform_(self.input_bias, -bound, bound)
        layers = [nn.ReLU(), nn.Dropout(dropout)]
        for a, b in zip(hidden, hidden[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.head = nn.Sequential(*layers, nn.Linear(hidden[-1], n_classes))

    def forward(self, feature_ids, offsets, values):
        return self.head(self.input_layer(feature_ids, offsets, per_sample_weights=values) + self.input_bias)


class ReviewCNN(nn.Module):
    """Kim (2014) text CNN; windows that start in the padding are masked before pooling."""

    def __init__(self, vocab_size, n_classes, kernels=(3, 4, 5), dropout=0.3, embed_dim=100, n_filters=128,
                 embed_dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(embed_dropout)
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, n_filters, k) for k in kernels)
        self.output_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernels), n_classes)

    def forward(self, ids, lengths):
        width = max(int(lengths.max()), max(c.kernel_size[0] for c in self.convs))
        x = self.embed_dropout(self.embedding(ids[:, :width])).transpose(1, 2)
        positions = torch.arange(width, device=ids.device)
        pooled = []
        for conv in self.convs:
            features = torch.relu(conv(x))
            windows = (lengths - conv.kernel_size[0] + 1).clamp(min=1)
            valid = positions[:features.shape[2]] < windows[:, None]
            pooled.append((features * valid[:, None]).amax(2))
        return self.fc(self.output_dropout(torch.cat(pooled, 1)))


class ReviewLSTM(nn.Module):
    """One bidirectional LSTM layer; packing keeps padding out of the recurrence."""

    def __init__(self, vocab_size, n_classes, dropout=0.2, embed_dim=100, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.output_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, n_classes)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embed_dropout(self.embedding(ids)), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.fc(self.output_dropout(torch.cat((hidden[-2], hidden[-1]), 1)))
