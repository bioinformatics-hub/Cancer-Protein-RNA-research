"""Neural baselines and adaptations. Only scTranslator uses upstream weights."""

from .io import *
import torch, pickle
from torch import nn
import torch.nn.functional as F


class Paired(nn.Module):
    """Contrastive encoders with a shared protein decoder, trained from scratch."""

    def __init__(self, a, b, k):
        super().__init__()

        def encoder(n):
            return nn.Sequential(
                nn.Linear(n, k), nn.LayerNorm(k), nn.GELU(), nn.Linear(k, k)
            )

        self.rna = encoder(a)
        self.prot = encoder(2 * b)
        self.dec = nn.Sequential(nn.Linear(k, k), nn.GELU(), nn.Linear(k, b))

    def forward(self, x):
        return self.dec(self.rna(x))

    def align(self, x, y, mask):
        a = self.rna(x)
        b = self.prot(torch.cat((y, mask.float()), dim=1))
        sim = F.normalize(a) @ F.normalize(b).T / 0.1
        idx = torch.arange(len(a), device=x.device)
        return (F.cross_entropy(sim, idx) + F.cross_entropy(sim.T, idx)) / 2, self.dec(
            b
        )


def neural(a, b, z, w, model, genes, proteins, cfg, d):
    torch.manual_seed(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.get("require_cuda") and dev != "cuda":
        raise RuntimeError("No CUDA device")
    if model.startswith("sct"):
        return translator(a, b, z, w, model, genes, proteins, cfg, d, dev)
    k = cfg.get("hidden", 128)
    n = a.shape[1]
    m = z.shape[1]
    if model == "mlp":
        net = nn.Sequential(
            nn.Linear(n, k),
            nn.LayerNorm(k),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(k, m),
        )
    elif model == "deep":
        # CNN adaptation. Column order fixed by training manifest, not an exact DeepGxP replica.
        net = nn.Sequential(
            nn.Unflatten(1, (1, n)),
            nn.Conv1d(1, 16, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(min(64, n)),
            nn.Flatten(),
            nn.Linear(16 * min(n, 64), k),
            nn.GELU(),
            nn.Linear(k, m),
        )
    elif model == "t2p":
        net = Paired(n, m, k)
    else:
        raise ValueError(model)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 0.001))
    x, y, weight = [
        torch.as_tensor(v, dtype=torch.float32, device=dev)
        for v in (a, np.nan_to_num(z), w)
    ]
    valid = torch.where(weight.sum(1) > 0)[0]
    bs = cfg.get("batch", 32)
    for epoch in range(cfg["epochs"]):
        for ix in valid[torch.randperm(len(valid), device=dev)].split(bs):
            u, v, q = x[ix], y[ix], weight[ix]

            def loss(pred):
                return (q * (pred - v).square()).sum() / q.sum().clamp_min(1e-10)

            score = loss(net(u))
            if model == "t2p":
                contrast, reconstruction = net.align(u, v, q > 0)
                score = score + loss(reconstruction) + 0.1 * contrast
            opt.zero_grad()
            score.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
    net.eval()
    with torch.no_grad():
        out = net(torch.as_tensor(b, device=dev)).cpu().numpy()
    check(np.isfinite(out).all(), "Invalid neural output")
    out[:, w.sum(0) == 0] = np.nan
    return out


def translator(a, b, z, w, model, genes, proteins, cfg, d, dev):
    # Same 20K/1K positional layout as stage 06. Only trusted, hash-pinned local artifacts.
    ext = d / "sct"
    base = ext / "code/model"
    sys.path.insert(0, str(base))
    check((ext / "CHECKSUMS.json").exists(), "Missing vetted local scTranslator files")
    for file, h in read(ext / "CHECKSUMS.json").items():
        check(sha(ext / file) == h, "Changed checkpoint or code")
    import performer_enc_dec

    dic = base / "ID_dic"

    def get(f):
        with open(dic / f, "rb") as h:
            return pickle.load(h)

    h2e = get("hgs_to_EntrezID.pkl")
    e2m = get("EntrezID_to_myID.pkl")

    def ids(s):
        return np.array([int(e2m.get(h2e.get(k)) or 0) for k in s])

    gi = ids(genes)
    pi = ids(proteins)
    take = np.flatnonzero(gi)
    target = np.flatnonzero(pi)
    check(
        0 < len(take) <= 20000 and len(target) > 0,
        "Unusable scTranslator layout. Lock the CCLE gene panel.",
    )
    net = torch.load(ext / "10K.pt", map_location=dev, weights_only=False)
    for par in net.enc.parameters():
        par.requires_grad_(False)
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=cfg.get("sct_lr", 1e-5)
    )
    bs = cfg.get("sct_batch", 2)

    def encode(mat):
        v = mat[:, take]
        v = (v - v.min(1, keepdims=True)) / np.maximum(
            np.ptp(v, axis=1, keepdims=True), 1e-8
        ) * (1 - 1e-8) + 1e-8
        tx = torch.zeros((len(v), 20000), device=dev)
        tx[:, : len(take)] = torch.tensor(v, device=dev)
        g = torch.zeros_like(tx, dtype=torch.long)
        g[:, : len(take)] = torch.tensor(gi[take], device=dev)
        with torch.no_grad():
            enc = net.enc(tx, g, return_encodings=True, mask=g > 0)
        return (
            net.translator(enc.transpose(1, 2).contiguous())
            .transpose(1, 2)
            .contiguous()
        )

    def decode(h, ch):
        pr = torch.zeros((len(h), 1000), dtype=torch.long, device=dev)
        pr[:, : len(ch)] = torch.tensor(pi[ch], device=dev)
        return net.dec(h.clone(), pr, mask=pr > 0).reshape(len(h), -1)[:, : len(ch)]

    chunks = [target[j : j + 1000] for j in range(0, len(target), 1000)]
    rng = np.random.default_rng(cfg["seed"])
    if model == "sct":
        net.train()
        net.enc.eval()
        for ep in range(cfg["epochs"]):
            ix = rng.permutation(len(a))
            for j in range(0, len(ix), bs):
                rows = ix[j : j + bs]
                for ch in chunks:
                    q = torch.tensor(
                        w[np.ix_(rows, ch)], device=dev, dtype=torch.float32
                    )
                    if not q.sum():
                        continue
                    yy = torch.tensor(
                        np.nan_to_num(z[np.ix_(rows, ch)]),
                        device=dev,
                        dtype=torch.float32,
                    )
                    opt.zero_grad()
                    loss = (
                        (decode(encode(a[rows]), ch) - yy).square() * q
                    ).sum() / q.sum()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                    opt.step()
    net.eval()
    out = np.full((len(b), len(proteins)), np.nan, np.float32)
    with torch.no_grad():
        for j in range(0, len(b), bs):
            h = encode(b[j : j + bs])
            for ch in chunks:
                out[j : j + bs, ch] = decode(h, ch).cpu().numpy()
    check(np.isfinite(out[:, target]).all(), "Invalid scTranslator output")
    if model == "sct":
        out[:, w.sum(0) == 0] = np.nan
    return out
