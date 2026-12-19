"""Times one step of MVSep Mega 53 / BS-RoFormer SW on its own in Core ML: the iSTFT overlap-add as a 1-D transposed
convolution (as released) and as a matrix multiply plus overlap-add (the replacement). Same sizes, same output.
Slow cases stop early: a case is skipped once a smaller one of the same kind took more than 15 s.

usage: python step_bench.py [make-only]"""
import sys, time
import numpy as np, torch, coremltools as ct
from compute_plan import summarise

K, HOP, CH = 2048, 512, 2048
torch.manual_seed(0)
W = torch.randn(CH, 1, K) * 0.01


class Original(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.ConvTranspose1d(CH, 1, K, stride=HOP, bias=False)
        self.c.weight.data.copy_(W)

    def forward(self, x):
        return self.c(x)


class Replaced(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", W.reshape(CH, K))

    def forward(self, x):
        b, _, f = x.shape
        r = K // HOP
        y = torch.matmul(x.transpose(1, 2), self.w).reshape(b, f, r, HOP)
        y = sum(torch.nn.functional.pad(y[:, :, j], (0, 0, j, r - 1 - j)) for j in range(r))
        return y.reshape(b, 1, (f + r - 1) * HOP)


def build(kind, b, f):
    x = torch.randn(b, CH, f) * 0.1
    net = kind().eval()
    with torch.no_grad():
        ref = net(x).numpy()
        m = ct.convert(torch.jit.trace(net, x), inputs=[ct.TensorType(name="x", shape=x.shape, dtype=np.float32)],
                       outputs=[ct.TensorType(name="y", dtype=np.float32)], convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.macOS13,
                       skip_model_load=True)
    path = f"/tmp/step_{kind.__name__}_{b}_{f}.mlpackage"
    m.save(path)
    return path, x.numpy(), ref


slow = set()
for b, f in ((1, 8), (1, 64), (1, 257), (4, 257), (106, 257)):
    for kind in (Original, Replaced):
        path, x, ref = build(kind, b, f)
        if "make-only" in sys.argv:
            print(path, ref.shape, flush=True)
            continue
        if f == 257:
            print("   chips:", {k[0] + " on " + k[1]: n for k, n in summarise(path)[0].items()}, flush=True)
        for label, units in (("GPU", ct.ComputeUnit.CPU_AND_GPU), ("CPU", ct.ComputeUnit.CPU_ONLY)):
            if (kind, label) in slow:
                print(f"{b:3d} signals {f:3d} frames {kind.__name__:8s} {label}: skipped, already too slow", flush=True)
                continue
            m = ct.models.MLModel(path, compute_units=units)
            t = []
            for _ in range(3):
                s = time.perf_counter(); y = m.predict({"x": x})["y"]; t.append(time.perf_counter() - s)
                if t[-1] > 15: break
            err = np.abs(y.reshape(ref.shape) - ref).max() / np.abs(ref).max()
            if min(t) > 15: slow.add((kind, label))
            print(f"{b:3d} signals {f:3d} frames {kind.__name__:8s} {label}: {min(t):9.4f} s  (difference {err:.1e})", flush=True)
