"""thinkv.press.phi_win256_mid(실제 함수)에 합성 q, k 를 넣어 로짓 크기와 KV 묶음 크기(질의 헤드 수/KV 헤드 수)에 대한 민감도를 본다."""
import sys, math, torch
sys.path.insert(0, "~/dev/thinkv-kvpress")
from thinkv.press import phi_win256_mid
d, Hkv, n = 128, 8, 2000
scaling = d ** -0.5
def phi(sigma, G, trials=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(trials):
        k = torch.randn(1, Hkv, n, d, generator=g)
        q = torch.randn(1, Hkv * G, 1, d, generator=g)
        q = q / q.norm(dim=-1, keepdim=True) * (sigma / scaling)      # 로짓 = q·k*scaling ~ N(0, sigma^2)
        out.append(phi_win256_mid(q, k, scaling).item())
    return sum(out) / len(out)
print("theta = (0.2955, 0.4932)  -> E < 0.2955 <= R < 0.4932 <= T")
print("sigma   G=4(8B: 32/8)   G=2(Qwen3-1.7B: 16/8)")
for s in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
    a, b = phi(s, 4), phi(s, 2)
    lab = lambda x: "E" if x < 0.2955 else "R" if x < 0.4932 else "T"
    print(f"{s:4.1f}    {a:.3f} ({lab(a)})        {b:.3f} ({lab(b)})")
