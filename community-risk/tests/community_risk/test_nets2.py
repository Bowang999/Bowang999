# -*- coding: utf-8 -*-
import sys; from pathlib import Path
import numpy as np, pytest
torch = pytest.importorskip("torch"); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/community_risk"))
import c07_nets as n


def test_ple_equals_dense():
    r = np.random.default_rng(0); X = r.normal(size=(50, 3)).astype(np.float32); X[0, 0] = np.nan; b = n.ple_bins(X, np.arange(30), 8); i, f, nb = n.ple(X, b); e = n.Enc(3, nb, 4, 5, 0.).to(n.DEV); D = np.zeros((50, 3, nb), np.float32)
    for j, q in enumerate(b): D[:, j, :len(q) - 1] = np.nan_to_num(np.clip((X[:, j][:, None] - q[:-1]) / (q[1:] - q[:-1]), 0, 1))
    want = e.o(torch.relu(torch.einsum("nfb,fbd->nfd", torch.from_numpy(D).to(n.DEV), e.w) + e.b).flatten(1)); assert torch.allclose(e((i, f)), want, atol=1e-5)


def test_gnn_without_edges_is_mlp():
    c = dict(h=8, layers=2, de=4, bins=8, drop=0.); X = np.random.default_rng(1).normal(size=(20, 3)).astype(np.float32); *z, nb = n.ple(X, n.ple_bins(X, np.arange(20), 8)); g = n.GNN(3, nb, c, ()).to(n.DEV); assert g(z, None).shape == (20,)
