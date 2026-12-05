
"""test_eegnet_equivalence.py - EEGNetFast must equal the reference EEGNet: outputs, gradients, running stats."""
import os, sys, copy, torch
_H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(_H, "..", "src", "models"), _H]; import nets
torch.manual_seed(0); torch.set_num_threads(4)
ref = nets.EEGNet(n_ch=122, n_t=826, n_out=39); fast = nets.EEGNetFast(n_ch=122, n_t=826, n_out=39)
with torch.no_grad():                      # non-trivial BN parameters so the test exercises them
    ref.bn1.weight.uniform_(0.5, 1.5); ref.bn1.bias.uniform_(-0.5, 0.5)
fast.load_state_dict(copy.deepcopy(ref.state_dict()))
for m in (ref, fast):
    m.drop1.p = 0.0; m.drop2.p = 0.0       # dropout masks are random; the rest must match
x = torch.randn(16, 122, 826) * 1.3 + 0.2; y = torch.randint(0, 39, (16,))
out = {}
for name, m in (("ref", ref), ("fast", fast)):
    m.train(); o = m(x); loss = torch.nn.functional.cross_entropy(o, y); loss.backward()
    out[name] = dict(o=o.detach(), g_t=m.temporal.weight.grad.clone(), g_s=m.spatial.weight.grad.clone(),
                     g_bw=m.bn1.weight.grad.clone(), g_bb=m.bn1.bias.grad.clone(), g_h=m.head.weight.grad.clone(),
                     rm=m.bn1.running_mean.clone(), rv=m.bn1.running_var.clone())
    m.eval(); out[name]["o_eval"] = m(x).detach()
scale = float(out["ref"]["g_t"].abs().max())          # gradient scale of a weight that matters
rel = lambda a, b: float((a - b).abs().max() / (b.abs().max() + 1e-12))
absd = lambda a, b: float((a - b).abs().max())
res = {k: rel(out["fast"][k], out["ref"][k]) for k in out["ref"] if k not in ("g_bw", "g_bb")}
# BN1 scale/offset are cancelled by BN2 in training mode, so their gradients are ~0 in both models:
# compare them on an absolute scale relative to the temporal-weight gradient instead.
small = {k: (float(out["ref"][k].abs().max()) / scale, absd(out["fast"][k], out["ref"][k]) / scale) for k in ("g_bw", "g_bb")}
print({k: f"{v:.2e}" for k, v in res.items()})
print("BN1 scale/offset gradients (|ref|/scale, |diff|/scale):", {k: (f"{a:.1e}", f"{b:.1e}") for k, (a, b) in small.items()})
assert all(v < 1e-4 for v in res.values()), res
assert all(b < 1e-4 for _, b in small.values()), small
print("EQUIVALENT: max relative difference", f"{max(res.values()):.2e}")
