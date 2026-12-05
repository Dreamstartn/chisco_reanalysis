"""nets.py - the three neural candidates for Stage 1. Input (B, C=122, T=826) at 250 Hz, output (B, n_out).

  eegnet     EEGNet-8,2 (Lawhern et al. 2018), kernel lengths scaled to 250 Hz. Reference baseline.
  convtrans  Conv-Transformer: spatial + temporal convolution front end, 3 Transformer layers, mean pooling.
  hybrid     DV-EEGFormer (this project): EEGNet-style separable filters at three temporal scales,
             tokenised in two views (waveform and log-power), 2 Transformer layers, attention pooling.

All three are small (about 20k-100k weights before the output layer). `n_out` is 39 for Task A and the
PCA dimension of the sentence embedding for Task B.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- EEGNet
class EEGNet(nn.Module):
    def __init__(self, n_ch=122, n_t=826, n_out=39, F1=8, D=2, F2=16, k1=125, k2=32, p=0.5):
        super().__init__()
        self.temporal = nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.spatial = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)   # depthwise, max-norm 1
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4)); self.drop1 = nn.Dropout(p)
        self.sep_dw = nn.Conv2d(F1 * D, F1 * D, (1, k2), padding=(0, k2 // 2), groups=F1 * D, bias=False)
        self.sep_pw = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8)); self.drop2 = nn.Dropout(p)
        with torch.no_grad():
            n_feat = self._features(torch.zeros(1, n_ch, n_t)).shape[1]
        self.head = nn.Linear(n_feat, n_out)

    def _features(self, x):
        x = self.bn1(self.temporal(x.unsqueeze(1)))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.spatial(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        return x.flatten(1)

    def forward(self, x):
        return self.head(self._features(x))

    @torch.no_grad()
    def apply_constraints(self):
        self.spatial.weight.copy_(torch.renorm(self.spatial.weight, p=2, dim=0, maxnorm=1.0))
        self.head.weight.copy_(torch.renorm(self.head.weight, p=2, dim=0, maxnorm=0.25))


class EEGNetFast(EEGNet):
    """The same function as `EEGNet`, same parameters, same training dynamics, at about a tenth of the
    cost on 122 channels. Block 1 of EEGNet is temporal conv -> BatchNorm -> depthwise spatial conv, with
    no non-linearity in between, so for temporal filter f and spatial filter (f, d):

        y_fd = (g_f / sd_f) * (w_f * u_fd) + (b_f - g_f * mu_f / sd_f) * sum_c s_fdc,   u_fd = sum_c s_fdc x_c

    The spatial sum is taken first (16 virtual channels instead of 8 x 122 feature maps). The batch-norm
    statistics mu_f and sd_f of the temporally filtered signals are obtained exactly from the batch's
    windowed mean A and second-moment matrix G (zero padding included):  mu_f = w_f . A,
    E[z^2] = w_f' G w_f.  tests/test_eegnet_equivalence.py checks outputs, gradients and running
    statistics against the reference implementation.
    """
    def _moments(self, x):
        B, C, T = x.shape; k = self.temporal.kernel_size[1]; pad = self.temporal.padding[1]
        xp = F.pad(x.reshape(B * C, T), (pad, pad)).double(); n = xp.shape[1]; N = B * C * T
        c = F.pad(xp.sum(0).cumsum(0), (1, 0)); tau = torch.arange(k)
        A = (c[tau + T] - c[tau]) / N
        Xf = torch.fft.rfft(xp, n=2 * n)
        r = torch.fft.irfft((Xf.conj() * Xf).sum(0), n=2 * n)[:k]                 # full lag sums, lags 0..k-1
        def edge(sig):                                                            # Hc[m, lag] = sum_{j<m} sig[j] sig[j+lag]
            P = sig[:, : k - 1].T @ sig[:, : 2 * (k - 1)]
            j = torch.arange(k - 1)[:, None]; lag = torch.arange(k)[None, :]
            H = P[j, (j + lag).clamp(max=2 * (k - 1) - 1)] * ((j + lag) < 2 * (k - 1))
            return F.pad(H.cumsum(0), (0, 0, 1, 0))
        Hc, Hr = edge(xp), edge(xp.flip(1))
        t1 = tau[:, None]; t2 = tau[None, :]; lo = torch.minimum(t1, t2); lag = (t1 - t2).abs()
        G = (r[lag] - Hc[lo, lag] - Hr[(k - 1 - lag - lo).clamp(min=0), lag]) / N
        return A, G, N

    def _features(self, x):
        w = self.temporal.weight[:, 0, 0, :]                                      # (F1, k)
        F1, k = w.shape; s = self.spatial.weight[:, 0, :, 0]                      # (F1*D, C)
        D = s.shape[0] // F1; bn = self.bn1
        if self.training:
            A, G, N = self._moments(x)
            wd = w.double(); mu = wd @ A; var = ((wd @ G) * wd).sum(1) - mu ** 2
            mu, var = mu.to(x.dtype), var.to(x.dtype)
            with torch.no_grad():
                m = bn.momentum
                bn.running_mean.mul_(1 - m).add_(m * mu); bn.running_var.mul_(1 - m).add_(m * var * N / (N - 1))
                bn.num_batches_tracked += 1
        else:
            mu, var = bn.running_mean, bn.running_var
        scale = bn.weight / torch.sqrt(var + bn.eps); shift = bn.bias - mu * scale
        u = torch.einsum("fc,bct->bft", s, x)
        z = F.conv1d(u, w.repeat_interleave(D, 0).unsqueeze(1), padding=self.temporal.padding[1], groups=F1 * D)
        z = z * scale.repeat_interleave(D)[None, :, None] + (shift.repeat_interleave(D) * s.sum(1))[None, :, None]
        x = z.unsqueeze(2)
        x = self.drop1(self.pool1(F.elu(self.bn2(x))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        return x.flatten(1)


# --------------------------------------------------------------------------- shared Transformer block
class Encoder(nn.Module):
    def __init__(self, d, n_layers, n_heads, ff_mult=2, p=0.3):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, n_heads, d * ff_mult, dropout=p, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, tok):
        return self.norm(self.enc(tok))


# --------------------------------------------------------------------------- Conv-Transformer
class ConvTransformer(nn.Module):
    """Spatial conv (122 -> 40 virtual channels), temporal conv (40 -> 40, 25 taps = 100 ms), BN, ELU,
    average pooling 75/15 samples (ShallowConvNet / EEG-Conformer style), 3 pre-norm Transformer layers,
    mean pooling. The spatial conv is applied first: with no non-linearity between the two convolutions
    this spans the same rank-40 family of spatio-temporal filters as temporal-then-spatial at about a
    seventh of the cost on 122 channels."""
    def __init__(self, n_ch=122, n_t=826, n_out=39, d=40, k=25, n_layers=3, n_heads=4, p_conv=0.5, p=0.3):
        super().__init__()
        self.spatial = nn.Conv1d(n_ch, d, 1, bias=False)
        self.temporal = nn.Conv1d(d, d, k, bias=False)
        self.bn = nn.BatchNorm1d(d)
        self.pool = nn.AvgPool1d(75, 15); self.drop = nn.Dropout(p_conv)
        self.proj = nn.Conv1d(d, d, 1)
        n_tok = (n_t - k + 1 - 75) // 15 + 1
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = Encoder(d, n_layers, n_heads, 4, p)
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        x = F.elu(self.bn(self.temporal(self.spatial(x))))
        tok = self.proj(self.drop(self.pool(x))).transpose(1, 2) + self.pos
        return self.head(self.enc(tok).mean(1))

    def apply_constraints(self):
        pass


# --------------------------------------------------------------------------- hybrid (DV-EEGFormer)
class DVEEGFormer(nn.Module):
    """Dual-view EEGNet-Transformer hybrid.

    1. Per-trial, per-channel standardisation (no statistic shared across trials): removes the
       session-level amplitude drift measured in the audit before any learned layer sees the data.
    2. EEGNet-style separable filtering: K learned spatial filters, then a depthwise temporal bank at
       three scales (100, 250, 500 ms) on every virtual channel, mixed by a pointwise convolution.
       The bank reads the 250 Hz input and is sampled at 125 Hz (stride 2).
    3. Two token views over the same 256-ms windows (stride 64 ms):
         waveform view  ELU -> average pool        (phase-locked activity, as in EEGNet)
         power view     square -> average pool -> log   (induced band power, as in FBCSP / ShallowConvNet)
       The two views are concatenated per window and projected to d dimensions.
    4. Two pre-norm Transformer layers with learned positions, then attention pooling (one learned query)
       instead of flattening, so the head does not depend on absolute sample position.
    """
    def __init__(self, n_ch=122, n_t=826, n_out=39, K=32, scales=(25, 63, 125), n_feat=48, d=64,
                 n_layers=2, n_heads=4, win=32, hop=8, p_conv=0.3, p=0.3):
        super().__init__()
        self.spatial = nn.Conv1d(n_ch, K, 1, bias=False)
        self.bank = nn.ModuleList([nn.Conv1d(K, K, k, padding=k // 2, stride=2, groups=K, bias=False) for k in scales])
        self.mix = nn.Conv1d(K * len(scales), n_feat, 1, bias=False)
        self.bn = nn.BatchNorm1d(n_feat)
        self.pool = nn.AvgPool1d(win, hop)
        self.bn_w = nn.BatchNorm1d(n_feat); self.bn_p = nn.BatchNorm1d(n_feat)
        self.drop = nn.Dropout(p_conv)
        self.proj = nn.Linear(2 * n_feat, d)
        n_tok = ((n_t + 1) // 2 - win) // hop + 1
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.enc = Encoder(d, n_layers, n_heads, 2, p)
        self.query = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=p, batch_first=True)
        self.head = nn.Linear(d, n_out)

    def tokens(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)      # per-trial standardisation
        s = self.spatial(x)
        z = self.bn(self.mix(torch.cat([b(s) for b in self.bank], 1)))            # 125 Hz feature rate
        wave = self.bn_w(self.pool(F.elu(z)))
        power = self.bn_p(torch.log(self.pool(z * z) + 1e-6))
        return self.proj(self.drop(torch.cat([wave, power], 1)).transpose(1, 2)) + self.pos

    def forward(self, x):
        h = self.enc(self.tokens(x))
        q = self.query.expand(len(h), -1, -1)
        pooled, _ = self.attn(q, h, h, need_weights=False)
        return self.head(pooled.squeeze(1))

    @torch.no_grad()
    def apply_constraints(self):
        self.spatial.weight.copy_(torch.renorm(self.spatial.weight, p=2, dim=0, maxnorm=1.0))


MODELS = dict(eegnet=EEGNetFast, convtrans=ConvTransformer, hybrid=DVEEGFormer)
REFERENCE = dict(eegnet_ref=EEGNet)


def build(name, n_out, n_ch=122, n_t=826):
    return MODELS[name](n_ch=n_ch, n_t=n_t, n_out=n_out)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
