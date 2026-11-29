"""
Paper C deep-learning check: train an 81-configuration grid (3 learning rates x 3 weight decays x
3 widths x 3 epoch budgets) of small residual CNNs on the CIFAR-10 training set (50k) and record
each configuration's per-example correctness on the 10k test pool. Output (in /kaggle/working):
  cifar10.npy  int8 (81, 10000) correctness matrix, read by paperC_* as PAPERC_DATA=cifar10
  cifar10_configs.json  the configurations and their pool accuracies
Runs on one Kaggle GPU in about an hour.
"""
import itertools, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision

dev = 'cuda'; torch.backends.cudnn.benchmark = True
OUT = '/kaggle/working'

def load():
    root = '/kaggle/tmp/cifar'; os.makedirs(root, exist_ok=True)
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    f = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).float().div(255)
    Xtr, Xte = f(tr), f(te); mu = Xtr.mean((0, 2, 3), keepdim=True); sd = Xtr.std((0, 2, 3), keepdim=True)
    return ((Xtr - mu) / sd).to(dev), torch.tensor(tr.targets).to(dev), ((Xte - mu) / sd).to(dev), torch.tensor(te.targets).to(dev)

def augment(x):
    B = x.shape[0]; p = F.pad(x, (4, 4, 4, 4), mode='reflect')
    i = torch.randint(0, 9, (B,), device=dev); j = torch.randint(0, 9, (B,), device=dev)
    a = torch.arange(32, device=dev); r = (i[:, None] + a)[:, :, None]; c = (j[:, None] + a)[:, None, :]
    out = p[torch.arange(B, device=dev)[:, None, None], :, r, c].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)

def block(ci, co): return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

class Res(nn.Module):
    def __init__(self, c): super().__init__(); self.a = block(c, c); self.b = block(c, c)
    def forward(self, x): return x + self.b(self.a(x))

def net(w):
    return nn.Sequential(block(3, w), block(w, 2 * w), nn.MaxPool2d(2), Res(2 * w),
                         block(2 * w, 4 * w), nn.MaxPool2d(2), block(4 * w, 8 * w), nn.MaxPool2d(2), Res(8 * w),
                         nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(8 * w, 10))

def train(cfg, data, seed):
    Xtr, ytr, Xte, yte = data; torch.manual_seed(seed)
    lr, wd, w, ep = cfg; m = net(w).to(dev).to(memory_format=torch.channels_last); bs = 512
    steps = ep * (len(Xtr) // bs)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.25)
    scaler = torch.cuda.amp.GradScaler(); m.train()
    for e in range(ep):
        perm = torch.randperm(len(Xtr), device=dev)
        for s in range(len(Xtr) // bs):
            idx = perm[s * bs:(s + 1) * bs]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.cross_entropy(m(augment(Xtr[idx]).contiguous(memory_format=torch.channels_last)), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    m.eval(); pred = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for s in range(0, len(Xte), 1000):
            x = Xte[s:s + 1000].contiguous(memory_format=torch.channels_last)
            pred.append(((m(x) + m(x.flip(3))).argmax(1)))
    return (torch.cat(pred) == yte).to(torch.int8).cpu().numpy()

if __name__ == '__main__':
    t0 = time.time(); data = load(); print('loaded', time.time() - t0, flush=True)
    grid = list(itertools.product([0.02, 0.05, 0.15], [5e-5, 5e-4, 5e-3], [8, 16, 32], [3, 6, 12]))
    C, meta = [], []
    for n, cfg in enumerate(grid):
        t = time.time(); c = train(cfg, data, 1000 + n); C.append(c)
        meta.append(dict(lr=cfg[0], wd=cfg[1], width=cfg[2], epochs=cfg[3], acc=float(c.mean())))
        print(n, cfg, f'acc {c.mean():.4f}', f'{time.time()-t:.0f}s', f'total {time.time()-t0:.0f}s', flush=True)
        np.save(f'{OUT}/cifar10.npy', np.array(C, dtype=np.int8)); json.dump(meta, open(f'{OUT}/cifar10_configs.json', 'w'), indent=1)
    print('done', time.time() - t0, flush=True)
