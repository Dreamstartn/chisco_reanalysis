"""The Chisco authors' published architecture, transcribed from their release.

Source: github.com/zhangzihan-is-good/Chisco, files eegcnn.py and EEGclassify.py,
MIT License, Copyright (c) 2024 Zihan Zhang, Yi Zhao, Harbin Institute of
Technology. Transcribed here unchanged in structure and defaults so that a
reproduction measures their model and not a paraphrase of it.

Shapes for the released imagined-speech epochs (122 channels, 1,651 samples at
500 Hz): EEGcnn pools by P1=2 then P2=5, so the feature sequence is 165 steps of
F2=64 channels, and the classifier head is Linear(165*64 = 10560, n_classes).

Note on `layer`: the released argparse default is 0, i.e. NO transformer
encoder, while Fig. 9 of the descriptor shows EEGNet followed by a Transformer
Encoder. The published runs therefore used a value the release does not pin
down. Both layer=0 and layer=1 are run here and reported separately.
"""
import math
import torch
import torch.nn as nn


class EEGcnn(nn.Module):
    def __init__(self, Chans=64, dropoutRate=0.5, kernLength1=100, kernLength2=50,
                 F1=8, D=2, F2=16, P1=2, P2=5, dropoutType="Dropout"):
        super().__init__()
        self.F1, self.F2 = F1, F2
        drop = nn.Dropout if dropoutType == "Dropout" else nn.Dropout2d
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernLength1), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, D * F1, (Chans, 1), groups=F1, bias=False),
            nn.BatchNorm2d(D * F1),
            nn.ELU(),
            nn.AvgPool2d((1, P1)),
            drop(dropoutRate))
        self.block2 = nn.Sequential(
            nn.Conv2d(D * F1, D * F1, (1, kernLength2), groups=D * F1, padding="same", bias=False),
            nn.Conv2d(D * F1, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, P2)),
            drop(dropoutRate))

    def forward(self, x):                      # (N, Chans, Samples)
        x = torch.unsqueeze(x, dim=1)
        x = self.block1(x)
        x = self.block2(x)
        return torch.squeeze(x, dim=2)         # (N, F2, Samples // 10)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=1500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[: x.size(1)])


class EEGclassification(nn.Module):
    def __init__(self, chans=122, timestamp=165, cls=3, dropout1=0.1, dropout2=0.1,
                 layer=0, pooling=None, size1=8, size2=8, feel1=125, feel2=25):
        super().__init__()
        self.eegcnn = EEGcnn(Chans=chans, kernLength1=feel1, kernLength2=feel2,
                             F1=size1, D=size2, F2=size1 * size2, P1=2, P2=5,
                             dropoutRate=dropout1)
        self.linear = nn.Linear(timestamp * size1 * size2 if pooling is None else size1 * size2, cls)
        self.layer, self.pooling = layer, pooling
        if self.layer > 0:
            self.poscode = PositionalEncoding(size1 * size2, dropout=dropout2, max_len=timestamp)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=size1 * size2, nhead=size1 * size2 // 8,
                                           dim_feedforward=4 * size1 * size2,
                                           batch_first=True, dropout=dropout2),
                num_layers=self.layer)

    def forward(self, inputs, mask):
        hidden = self.eegcnn(inputs).permute(0, 2, 1)
        if self.layer > 0:
            hidden = self.poscode(hidden)
            hidden = self.encoder(hidden, src_key_padding_mask=(mask.bool() == False))
        if self.pooling is None:
            hidden = torch.flatten(hidden, start_dim=1)
        elif self.pooling == "mean":
            hidden = torch.sum(hidden * mask.unsqueeze(2), 1) / torch.sum(mask, 1).unsqueeze(1)
        elif self.pooling == "sums":
            hidden = torch.sum(hidden * mask.unsqueeze(2), 1)
        elif self.pooling == "tops":
            hidden = hidden[:, 0, :]
        return self.linear(hidden)


# their argparse defaults, as released
DEFAULTS = dict(seed=42, lr1=1e-3, wd1=0.01, tau=0.0, warmup_ratio=0.1, epoch=10,
                batch=16, evals_log=100, chans=122, timestamp=165, pooling=None,
                size1=8, size2=8, feel1=125, feel2=25, layer=0,
                dropout1=0.1, dropout2=0.1)
