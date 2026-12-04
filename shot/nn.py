"""A very small reverse-mode autodiff on NumPy arrays: enough for an MLP, a 1-D CNN, an LSTM, a GRU and a
one-head transformer encoder, trained with Adam. No frameworks, so every gradient is visible."""
from __future__ import annotations

import numpy as np


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class T:
    def __init__(self, v, parents=(), back=None, param=False):
        self.v = np.asarray(v, dtype=np.float64)
        self.g = None
        self.parents, self.back, self.param = parents, back, param

    # ------------------------------------------------ ops
    def __add__(self, o):
        o = o if isinstance(o, T) else T(o)
        return T(self.v + o.v, (self, o), lambda g: (_unbroadcast(g, self.v.shape), _unbroadcast(g, o.v.shape)))

    def __mul__(self, o):
        o = o if isinstance(o, T) else T(o)
        return T(self.v * o.v, (self, o), lambda g: (_unbroadcast(g * o.v, self.v.shape), _unbroadcast(g * self.v, o.v.shape)))

    def __sub__(self, o):
        return self + (o * -1.0 if isinstance(o, T) else T(-np.asarray(o)))

    def __rsub__(self, o):
        return T(o) + self * -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __matmul__(self, o):
        a, b = self.v, o.v

        def back(g):
            ga = g @ np.swapaxes(b, -1, -2)
            gb = np.swapaxes(a, -1, -2) @ g
            return _unbroadcast(ga, a.shape), _unbroadcast(gb, b.shape)
        return T(a @ b, (self, o), back)

    def sigmoid(self):
        s = 1 / (1 + np.exp(-np.clip(self.v, -30, 30)))
        return T(s, (self,), lambda g: (g * s * (1 - s),))

    def tanh(self):
        t = np.tanh(self.v)
        return T(t, (self,), lambda g: (g * (1 - t ** 2),))

    def relu(self):
        m = self.v > 0
        return T(self.v * m, (self,), lambda g: (g * m,))

    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.v.shape).copy(),)
        return T(self.v.sum(axis=axis, keepdims=keepdims), (self,), back)

    def mean(self, axis=None):
        n = self.v.size if axis is None else self.v.shape[axis]
        return self.sum(axis) * (1.0 / n)

    def swap(self):
        return T(np.swapaxes(self.v, -1, -2), (self,), lambda g: (np.swapaxes(g, -1, -2),))

    def softmax(self):
        e = np.exp(self.v - self.v.max(-1, keepdims=True)); s = e / e.sum(-1, keepdims=True)

        def back(g):
            return (s * (g - (g * s).sum(-1, keepdims=True)),)
        return T(s, (self,), back)

    def step(self, t):
        """x[:, t, :] for a (B, T, d) tensor."""
        def back(g):
            out = np.zeros_like(self.v); out[:, t, :] = g; return (out,)
        return T(self.v[:, t, :], (self,), back)

    # ------------------------------------------------ backprop
    def backward(self, g=None):
        order, seen = [], set()

        def topo(n):
            if id(n) in seen:
                return
            seen.add(id(n))
            for p in n.parents:
                topo(p)
            order.append(n)
        topo(self)
        self.g = np.ones_like(self.v) if g is None else g
        for n in reversed(order):
            if n.back is None or n.g is None:
                continue
            for p, gp in zip(n.parents, n.back(n.g)):
                p.g = gp if p.g is None else p.g + gp


def bce_logits(z: T, y):
    """Mean binary cross-entropy from logits, numerically stable."""
    v = z.v
    loss = np.mean(np.maximum(v, 0) - v * y + np.log1p(np.exp(-np.abs(v))))
    s = 1 / (1 + np.exp(-np.clip(v, -30, 30)))
    out = T(loss, (z,), lambda g: (g * (s - y) / len(y),))
    return out


class Adam:
    def __init__(self, params, lr=2e-3, b1=.9, b2=.999, eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p.v) for p in params]; self.s = [np.zeros_like(p.v) for p in params]; self.t = 0

    def step(self):
        self.t += 1
        for i, p in enumerate(self.p):
            if p.g is None:
                continue
            g = p.g + self.wd * p.v
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.s[i] = self.b2 * self.s[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t); sh = self.s[i] / (1 - self.b2 ** self.t)
            p.v -= self.lr * mh / (np.sqrt(sh) + self.eps)
            p.g = None


def P(*shape, rng, scale=None):
    scale = scale or 1 / np.sqrt(shape[0])
    return T(rng.normal(0, scale, shape), param=True)


# ---------------------------------------------------------------- the models (input: X (B, T, d))
class MLP:
    def __init__(self, d, Tn, h=64, seed=0):
        r = np.random.default_rng(seed)
        self.W1, self.b1, self.W2, self.b2 = P(d * Tn, h, rng=r), P(1, h, rng=r, scale=.01), P(h, 1, rng=r), P(1, 1, rng=r, scale=.01)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def __call__(self, X):
        x = T(X.reshape(len(X), -1))
        return ((x @ self.W1 + self.b1).relu() @ self.W2 + self.b2)


class CNN:
    """Kernel-3 convolution over time (as a matmul on unfolded windows), ReLU, mean-pool, linear."""

    def __init__(self, d, Tn, c=32, seed=0):
        r = np.random.default_rng(seed)
        self.W, self.b, self.Wo, self.bo = P(3 * d, c, rng=r), P(1, 1, c, rng=r, scale=.01), P(c, 1, rng=r), P(1, 1, rng=r, scale=.01)

    def params(self):
        return [self.W, self.b, self.Wo, self.bo]

    def __call__(self, X):
        U = np.concatenate([X[:, :-2], X[:, 1:-1], X[:, 2:]], axis=2)        # (B, T-2, 3d)
        h = (T(U) @ self.W + self.b).relu()                                     # (B, T-2, c)
        return h.mean(1) @ self.Wo + self.bo


class LSTM:
    def __init__(self, d, Tn, h=32, seed=0):
        r = np.random.default_rng(seed); self.h = h
        self.W = {k: P(d, h, rng=r) for k in "ifoc"}; self.U = {k: P(h, h, rng=r) for k in "ifoc"}
        self.b = {k: P(1, h, rng=r, scale=.01) for k in "ifoc"}; self.b["f"].v += 1.0          # remember by default
        self.Wo, self.bo = P(h, 1, rng=r), P(1, 1, rng=r, scale=.01)

    def params(self):
        return [*self.W.values(), *self.U.values(), *self.b.values(), self.Wo, self.bo]

    def __call__(self, X):
        x = T(X); B, Tn, _ = X.shape
        h = T(np.zeros((B, self.h))); c = T(np.zeros((B, self.h)))
        for t in range(Tn):
            xt = x.step(t)
            g = {k: xt @ self.W[k] + h @ self.U[k] + self.b[k] for k in "ifoc"}
            i, f, o, cc = g["i"].sigmoid(), g["f"].sigmoid(), g["o"].sigmoid(), g["c"].tanh()
            c = f * c + i * cc
            h = o * c.tanh()
        return h @ self.Wo + self.bo


class GRU:
    def __init__(self, d, Tn, h=32, seed=0):
        r = np.random.default_rng(seed); self.h = h
        self.W = {k: P(d, h, rng=r) for k in "zrn"}; self.U = {k: P(h, h, rng=r) for k in "zrn"}
        self.b = {k: P(1, h, rng=r, scale=.01) for k in "zrn"}
        self.Wo, self.bo = P(h, 1, rng=r), P(1, 1, rng=r, scale=.01)

    def params(self):
        return [*self.W.values(), *self.U.values(), *self.b.values(), self.Wo, self.bo]

    def __call__(self, X):
        x = T(X); B, Tn, _ = X.shape
        h = T(np.zeros((B, self.h)))
        for t in range(Tn):
            xt = x.step(t)
            z = (xt @ self.W["z"] + h @ self.U["z"] + self.b["z"]).sigmoid()
            r = (xt @ self.W["r"] + h @ self.U["r"] + self.b["r"]).sigmoid()
            n = (xt @ self.W["n"] + (r * h) @ self.U["n"] + self.b["n"]).tanh()
            h = (1.0 - z) * n + z * h
        return h @ self.Wo + self.bo


class Transformer:
    """One encoder block: learnt positions, single-head self-attention, residual, ReLU feed-forward, mean-pool."""

    def __init__(self, d, Tn, m=32, seed=0):
        r = np.random.default_rng(seed); self.m = m
        self.E, self.pos = P(d, m, rng=r), P(1, Tn, m, rng=r, scale=.1)
        self.Wq, self.Wk, self.Wv = P(m, m, rng=r), P(m, m, rng=r), P(m, m, rng=r)
        self.F1, self.f1, self.F2 = P(m, m, rng=r), P(1, 1, m, rng=r, scale=.01), P(m, m, rng=r)
        self.Wo, self.bo = P(m, 1, rng=r), P(1, 1, rng=r, scale=.01)

    def params(self):
        return [self.E, self.pos, self.Wq, self.Wk, self.Wv, self.F1, self.f1, self.F2, self.Wo, self.bo]

    def __call__(self, X):
        h = T(X) @ self.E + self.pos
        q, k, v = h @ self.Wq, h @ self.Wk, h @ self.Wv
        a = ((q @ k.swap()) * (1 / np.sqrt(self.m))).softmax()
        h = h + a @ v
        h = h + (h @ self.F1 + self.f1).relu() @ self.F2
        return h.mean(1) @ self.Wo + self.bo


def train(model, X, y, Xv, yv, epochs=4, batch=512, lr=2e-3, seed=0, log=None):
    """Mini-batch Adam; keeps the epoch with the best validation loss."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params(), lr=lr, wd=1e-5)
    best, best_state = np.inf, None
    for ep in range(epochs):
        idx = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            b = idx[s:s + batch]
            loss = bce_logits(model(X[b]), y[b][:, None])
            loss.backward(); opt.step()
        vl = float(bce_logits(predict_logits(model, Xv), yv[:, None]).v)
        if log is not None:
            log.append(vl)
        if vl < best:
            best, best_state = vl, [p.v.copy() for p in model.params()]
    for p, v in zip(model.params(), best_state):
        p.v = v
    return model


def predict_logits(model, X, batch=4096):
    return T(np.concatenate([model(X[s:s + batch]).v for s in range(0, len(X), batch)]))


def predict(model, X):
    return 1 / (1 + np.exp(-predict_logits(model, X).v.ravel()))
