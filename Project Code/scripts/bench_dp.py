"""Can per-sample gradients (needed for record-level DP-SGD) be computed in one batched pass?
Trick: replicate weights per sample (parameter broadcasting); grad of summed loss w.r.t. the
replicated tensor = per-sample gradients. Verified against a per-sample loop."""
import time, torch, pennylane as qml
torch.manual_seed(0)
Q, K, L = 4, 16, 3
B = K // Q
dev = qml.device('default.qubit', wires=Q)

@qml.qnode(dev, interface='torch', diff_method='backprop')
def circ(x, w):
    for b in range(B):
        qml.AngleEmbedding(x[..., b * Q:(b + 1) * Q], wires=range(Q), rotation='Y')
        qml.StronglyEntanglingLayers(w[..., b, :, :, :], wires=range(Q))
    return qml.expval(qml.PauliZ(0))

def loss_fn(out, y):
    p = torch.sigmoid(out)
    return torch.nn.functional.binary_cross_entropy(p, y.to(p.dtype), reduction='none')

n = 64
w = 0.1 * torch.randn(B, L, Q, 3, dtype=torch.float64)
x = torch.rand(n, K, dtype=torch.float64) * torch.pi
y = torch.randint(0, 2, (n,))

# batched per-sample grads
t = time.perf_counter()
wb = w.unsqueeze(0).repeat(n, 1, 1, 1, 1).requires_grad_()
loss_fn(circ(x, wb), y).sum().backward()
g_batched = wb.grad.clone()
t_b = time.perf_counter() - t

# reference: loop
t = time.perf_counter()
g_loop = []
for i in range(n):
    wi = w.clone().requires_grad_()
    loss_fn(circ(x[i:i + 1], wi), y[i:i + 1]).sum().backward()
    g_loop.append(wi.grad.clone())
g_loop = torch.stack(g_loop)
t_l = time.perf_counter() - t
print('per-sample grads match loop:', torch.allclose(g_batched, g_loop, atol=1e-10), ' max abs diff', (g_batched - g_loop).abs().max().item())
print(f'batched: {n / t_b:.0f} samples/s   loop: {n / t_l:.0f} samples/s   speedup x{t_l / t_b:.1f}')
