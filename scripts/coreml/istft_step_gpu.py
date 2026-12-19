"""Times the iSTFT step straight on a Mac's GPU through PyTorch (Apple's MPSGraph, which Core ML's GPU path uses too).
Core ML offers no GPU on GitHub's virtual Macs, but Metal may be there. Stops growing a case after 10 s."""
import time, torch

K, HOP, CH = 2048, 512, 2048
print("torch", torch.__version__, "Metal available:", torch.backends.mps.is_available(), flush=True)
W = torch.randn(CH, 1, K) * 0.01


def original(x, w):
    return torch.nn.functional.conv_transpose1d(x, w, stride=HOP)


def replaced(x, w):
    b, _, f = x.shape
    r = K // HOP
    y = torch.matmul(x.transpose(1, 2), w.reshape(CH, K)).reshape(b, f, r, HOP)
    y = sum(torch.nn.functional.pad(y[:, :, j], (0, 0, j, r - 1 - j)) for j in range(r))
    return y.reshape(b, 1, (f + r - 1) * HOP)


slow = set()
for b, f in ((1, 8), (1, 64), (1, 257), (4, 257), (12, 257), (106, 257)):
    x = torch.randn(b, CH, f) * 0.1
    ref = replaced(x, W)
    for name, fn in (("original", original), ("replaced", replaced)):
        for dev in ("cpu", "mps"):
            if (name, dev) in slow or (dev == "mps" and not torch.backends.mps.is_available()):
                continue
            try:
                xd, wd, t = x.to(dev), W.to(dev), []
                for _ in range(3):
                    s = time.perf_counter(); y = fn(xd, wd).cpu(); t.append(time.perf_counter() - s)
                    if t[-1] > 10: slow.add((name, dev)); break
                print(f"{b:3d} signals {f:3d} frames {name} on {'GPU' if dev == 'mps' else 'CPU'}: {min(t):8.4f} s  (difference {float((y - ref).abs().max() / ref.abs().max()):.1e})", flush=True)
            except Exception as e:
                slow.add((name, dev)); print(f"{b:3d} signals {f:3d} frames {name} on {dev}: {type(e).__name__} {str(e)[:160]}", flush=True)
