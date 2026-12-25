import struct, time, sys
import numpy as np
import torch

in_path = sys.argv[1]
out_path = sys.argv[2]
K = int(sys.argv[3]) if len(sys.argv) > 3 else 512
iters = int(sys.argv[4]) if len(sys.argv) > 4 else 40

t0 = time.time()
with open(in_path, "rb") as f:
    V, D = struct.unpack("<ii", f.read(8))
    ng = D // 64
    q_np = np.frombuffer(f.read(V * D), dtype=np.int8).reshape(V, D)
    e_np = np.frombuffer(f.read(V * ng * 4), dtype=np.float32).reshape(V, ng)
print(f"Loaded head S8: V={V} D={D} ({time.time()-t0:.2f}s)", flush=True)

device = torch.device("cuda:0")
W_unit = torch.empty((V, D), dtype=torch.float16, device=device)
W_norm = torch.empty(V, dtype=torch.float32, device=device)
chunk = 32768
for i in range(0, V, chunk):
    j = min(V, i + chunk)
    qt = torch.from_numpy(q_np[i:j].copy()).to(device=device, dtype=torch.float32)
    et = torch.from_numpy(e_np[i:j].copy()).to(device=device, dtype=torch.float32)
    w = (qt.view(-1, ng, 64) * et.unsqueeze(-1)).view(-1, D)
    n = w.norm(dim=-1).clamp(min=1e-8)
    W_norm[i:j] = n
    W_unit[i:j] = (w / n.unsqueeze(-1)).to(torch.float16)
torch.cuda.synchronize()
print(f"Normalized W on GPU: norm min={W_norm.min().item():.3f} p50={W_norm.median().item():.3f} p99={torch.quantile(W_norm, 0.99).item():.3f} max={W_norm.max().item():.3f} ({time.time()-t0:.2f}s)", flush=True)

# Farthest-point / k-means++ style init on a 32K subsample for great coverage
torch.manual_seed(123)
sub_idx = torch.randperm(V, device=device)[:32768]
W_sub = W_unit[sub_idx]
C = torch.empty((K, D), dtype=torch.float32, device=device)
C[0] = W_sub[0].float()
min_dist = torch.full((32768,), 2.0, dtype=torch.float32, device=device)
for k in range(1, K):
    sim = (W_sub @ C[k - 1].to(torch.float16)).float()
    d = 1.0 - sim
    min_dist = torch.minimum(min_dist, d)
    # pick farthest point (deterministic, high coverage, avoids huge collapse clusters)
    pick = torch.argmax(min_dist).item()
    C[k] = W_sub[pick].float()
C = C / C.norm(dim=-1, keepdim=True).clamp(min=1e-8)
print(f"Farthest-point init done ({time.time()-t0:.2f}s)", flush=True)

assign = torch.empty(V, dtype=torch.int32, device=device)
for it in range(iters):
    C_h = C.to(torch.float16)
    C_sum = torch.zeros((K, D), dtype=torch.float32, device=device)
    counts = torch.zeros(K, dtype=torch.int64, device=device)
    total_sim = 0.0
    for i in range(0, V, chunk):
        j = min(V, i + chunk)
        wb = W_unit[i:j]
        sims = wb @ C_h.t()
        mv, idx = sims.max(dim=1)
        assign[i:j] = idx.to(torch.int32)
        total_sim += mv.float().sum().item()
        C_sum.index_add_(0, idx, wb.float())
        counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
    empty = (counts == 0).nonzero(as_tuple=False).view(-1)
    if empty.numel() > 0:
        ridx = torch.randint(0, V, (empty.numel(),), device=device)
        C_sum[empty] = W_unit[ridx].float()
    C = C_sum / C_sum.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    if (it + 1) % 10 == 0 or it == 0 or it == iters - 1:
        print(f"iter {it+1:2d}/{iters}: mean_cos={total_sim/V:.5f}, min_cnt={counts.min().item()}, max_cnt={counts.max().item()} ({time.time()-t0:.2f}s)", flush=True)

# MIPS-optimal centroid scaling: scale each unit centroid by the 95th-percentile row norm in its cluster
assign_np = assign.cpu().numpy()
wn_np = W_norm.cpu().numpy()
order = np.argsort(assign_np, kind="stable").astype(np.int32)
sorted_a = assign_np[order]
counts_np = np.bincount(sorted_a, minlength=K).astype(np.int32)
off = np.zeros(K + 1, dtype=np.int32)
np.cumsum(counts_np, out=off[1:])

C_np = C.cpu().numpy()
for c in range(K):
    r0, r1 = off[c], off[c + 1]
    if r1 > r0:
        scale_c = float(np.percentile(wn_np[order[r0:r1]], 95))
        C_np[c] *= scale_c

# Quantize centroids to S8_64
C_np = C_np.reshape(K, ng, 64)
amax = np.max(np.abs(C_np), axis=-1)
cent_ep = (amax / 127.0).astype(np.float32)
inv = np.where(amax > 0, 127.0 / amax, 0.0)[..., None]
cent_q = np.clip(np.rint(C_np * inv), -127, 127).astype(np.int8).reshape(K, D)

with open(out_path, "wb") as f:
    f.write(struct.pack("<5i", 0x46483031, V, D, K, 0))
    f.write(cent_q.tobytes())
    f.write(cent_ep.tobytes())
    f.write(off.tobytes())
    f.write(order.tobytes())
print(f"Wrote {out_path} ({time.time()-t0:.2f}s)", flush=True)
