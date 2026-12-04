import numpy as np

from shot.nn import CNN, GRU, LSTM, MLP, T, Transformer, bce_logits


def numgrad(f, p, eps=1e-6):
    g = np.zeros_like(p.v)
    for i in np.ndindex(p.v.shape):
        o = p.v[i]; p.v[i] = o + eps; a = f(); p.v[i] = o - eps; b = f(); p.v[i] = o
        g[i] = (a - b) / (2 * eps)
    return g


def test_backprop_matches_finite_differences_for_every_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 5, 4)); y = rng.integers(0, 2, 6)[:, None].astype(float)
    for M in (MLP, CNN, LSTM, GRU, Transformer):
        m = M(4, 5, 8) if M is not MLP else M(4, 5, 8)
        loss = lambda: float(bce_logits(m(X), y).v)
        L = bce_logits(m(X), y); L.backward()
        for p in m.params()[:3]:
            assert np.allclose(p.g, numgrad(loss, p), atol=1e-5), M.__name__
            p.g = None


def test_softmax_rows_sum_to_one():
    s = T(np.random.default_rng(1).normal(size=(2, 3, 4))).softmax().v
    assert np.allclose(s.sum(-1), 1)
