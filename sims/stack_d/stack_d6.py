# stack_d6.py
#
# Stage 5b: leo's "1 to 100" pyramid (2026-12-12).
#
#   * NEURON = capacitor + 100 switches, ONE switch per input (on/off), so every
#     neuron hears exactly 100 inputs. Grading comes from many neurons sharing a job.
#   * TILE = 100 neurons with one drain group. The first `k_win` neurons to fire in a
#     tile win (leo's "first few win"); then the drain bursts and the tile is done.
#   * LAYOUT (1,000 tiles = 10M switches):
#       bottom: 899 tiles, each looking at a 10 x 10 patch of the picture
#               (all 100 neurons of a tile share the patch);
#       middle: 100 tiles; each middle tile is wired to ~9 bottom tiles spread over
#               the picture, and each of its neurons hears 100 of those tiles' outputs;
#       answer: 1 tile of 100 neurons, 10 per digit; answer neuron j hears the 100
#               neurons of middle tile j.
#     The chip's answer = the digit with the most answer-tile winners.
#   * LEARNING: rule 1 with "one on, one off", one coin per neuron (boosted after a
#     right answer), learned-balance drain, short-term threshold.
#     Answer tile [ADDED, flag for leo]: during training a TEACHER line drains the
#     answer neurons of the wrong digits, so only right-digit neurons can win, and the
#     winners learn rule 1. (At test time there is no teacher.)
#   * ROUTING: bottom tiles that hardly ever win become spares and are re-placed on
#     the patch of the busiest bottom tile (slow coin). Middle/answer wiring is fixed
#     for now (each answer neuron is tied 1:1 to a middle tile).

import time
import numpy as np

NPT = 100


def default_settings():
    return dict(
        tiles=(899, 100), patch=10, labels=10,
        mid_from=9,                 # bottom tiles wired into each middle tile
        k_win=(10, 10, 10),         # winners per tile: bottom, middle, answer
        steps=4, leak=0.95, grace=2,
        on_share=0.25,
        max_flip=25,
        p_feat=0.3, boost=1.5,
        th=(4.0, 2.0, 2.0),         # base threshold (switch packets) per layer
        th_plus=0.3, th_keep=0.8,
        drain_unit=(0.1, 0.05, 0.05), m_init=13, m_cap=100, burst=20, p_bal_up=0.3,
        teach=True,
        route=True, route_every=2000, p_move=0.3, idle_use=0.05,
        batch=16, seed=0,
    )


class StackD6:

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        np.random.seed(s["seed"])
        P = s["patch"]
        nb, nm = s["tiles"]
        self.nt = [nb, nm, 1]
        # bottom: shared patch per tile; W[t, source, neuron]
        self.corner = rng.integers(0, 28 - P + 1, (nb, 2))
        self.src0 = np.stack([self._patch(c) for c in self.corner])          # (nb, 100)
        self.W0 = (rng.random((nb, P * P, NPT)) < s["on_share"])
        # middle: each tile gets mid_from bottom tiles spread over the picture,
        # each neuron hears 100 of their outputs; src1[t, neuron, input]
        self.src1 = np.zeros((nm, NPT, NPT), np.int64)
        for t in range(nm):
            tiles = rng.choice(nb, s["mid_from"], replace=False)
            pool = (tiles[:, None] * NPT + np.arange(NPT)[None, :]).ravel()
            for j in range(NPT):
                self.src1[t, j] = rng.choice(pool, NPT, replace=False)
        self.W1 = rng.random((nm, NPT, NPT)) < s["on_share"]
        # answer: neuron j hears middle tile j
        self.src2 = (np.arange(NPT)[:, None] * NPT + np.arange(NPT)[None, :])[None]   # (1, 100, 100)
        self.W2 = rng.random((1, NPT, NPT)) < s["on_share"]
        self.label = np.arange(NPT) % s["labels"]
        self.m = [np.full((n, NPT), s["m_init"], np.int16) for n in self.nt]
        self.theta = [np.zeros((n, NPT), np.float32) for n in self.nt]
        self.alive0 = np.ones(nb, bool)
        self.won0 = np.zeros((nb, NPT), np.int32)
        self.age0 = np.zeros(nb, np.int64)
        self.spares = []
        self.seen = 0
        self.run_correct = []
        self.flips = 0
        self.moves = dict(idle=0, replace=0)
        self.next_route = s["route_every"]

    def _patch(self, c):
        P = self.s["patch"]
        ys, xs = np.mgrid[c[0]:c[0] + P, c[1]:c[1] + P]
        return (ys * 28 + xs).ravel()

    # -- one batch ------------------------------------------------------------------

    def _wta(self, d, k, over):
        """Fire up to k - (already fired) over-threshold neurons per tile, best ratio first."""
        ok = (over >= 1.0) & (d["first"] < 0) & ~d["done"][:, :, None]
        key = np.where(ok, over + 1e-4 * np.random.random(over.shape), -np.inf)
        rank = np.argsort(np.argsort(-key, 2), 2)
        spk = ok & (rank < (k - d["count"])[:, :, None])
        return spk

    def run(self, x, y=None):
        s = self.s
        T = s["steps"]
        n = len(x)
        t_in = np.minimum(np.floor((1.0 - x) * T), T).astype(np.int16)
        teach = y is not None and s["teach"]
        # layer states (answer twice when teaching: free run for the answer, taught run for learning)
        names = [0, 1, 2] + ([3] if teach else [])
        st = []
        for q in names:
            li = min(q, 2)
            th = s["th"][li] + self.theta[li]
            if li == 0:
                th = th + np.where(self.alive0, 0, np.inf)[:, None]
            th = np.broadcast_to(th, (n,) + th.shape).copy()
            if q == 3:
                th[self.label[None, None, :] != y[:, None, None]] = np.inf      # teacher drains wrong digits
            st.append(dict(th=th.astype(np.float32), dr=self.m[li].astype(np.float32) * s["drain_unit"][li],
                           v=np.zeros((n, self.nt[li], NPT), np.float32),
                           first=np.full((n, self.nt[li], NPT), -1, np.int16),
                           count=np.zeros((n, self.nt[li]), np.int16),
                           done=np.zeros((n, self.nt[li]), bool)))
        W0 = self.W0.astype(np.float32)
        for t in range(T):
            spikes = None
            for q in names:
                li = min(q, 2)
                d = st[q]
                if li == 0:
                    X = (t_in == t).astype(np.float32)[:, self.src0]              # (n, nb, 100)
                    I = np.einsum("nts,tsk->ntk", X, W0)
                else:
                    src, W = (self.src1, self.W1) if li == 1 else (self.src2, self.W2)
                    I = (spikes[li - 1][:, src] & W[None]).sum(-1).astype(np.float32)
                if t == 0:
                    I -= d["dr"][None]
                I -= d["done"][:, :, None] * d["dr"][None] * s["burst"]
                d["v"] = s["leak"] * d["v"] + I
                spk = self._wta(d, s["k_win"][li], d["v"] / d["th"])
                d["v"][spk] = 0.0
                d["first"][spk] = t
                d["count"] += spk.sum(2).astype(np.int16)
                d["done"] |= d["count"] >= s["k_win"][li]
                if q < 2:
                    spikes = (spikes or []) + [spk.reshape(n, -1)]
        fa = st[2]["first"][:, 0]                                                  # free answer run
        votes = np.zeros((n, s["labels"]))
        for c in range(s["labels"]):
            sel = fa[:, self.label == c]
            votes[:, c] = (sel >= 0).sum(1) + 1e-3 * np.where(sel >= 0, T - sel, 0).sum(1)
        votes += 1e-6 * np.random.random(votes.shape)
        firsts = [st[0]["first"], st[1]["first"], st[3]["first"] if teach else st[2]["first"]]
        return dict(t_in=t_in, first=firsts, answer=votes.argmax(1), voted=(fa >= 0).sum(1))

    # -- learning --------------------------------------------------------------------

    def _rule1(self, li, b, t, j, tf, tsrc):
        s, rng = self.s, self.rng
        W = [self.W0, self.W1, self.W2][li]
        before = (tsrc <= tf[:, None] + s["grace"]) & (tsrc < s["steps"])
        old = W[t, :, j] if li == 0 else W[t, j, :]
        on = before & ~old
        off = ~before & old
        mm = np.minimum(np.minimum(on.sum(1), off.sum(1)), s["max_flip"])[:, None]
        r_on = np.argsort(np.argsort(np.where(on, rng.random(on.shape), 2.0), 1), 1)
        r_off = np.argsort(np.argsort(np.where(off, rng.random(on.shape), 2.0), 1), 1)
        new = (old | (on & (r_on < mm))) & ~(off & (r_off < mm))
        self.flips += int(2 * mm.sum())
        if li == 0:
            W[t, :, j] = new
        else:
            W[t, j, :] = new

    def learn(self, x, y, feat=True):
        s, rng = self.s, self.rng
        n = len(x)
        r = self.run(x, y)
        right = r["answer"] == y
        self.run_correct.extend(right.astype(float).tolist())
        layers = [0, 1, 2] if feat else [2]
        for li in layers:
            f = r["first"][li]
            fired = f >= 0
            k = s["k_win"][li]
            up = (rng.random(fired.shape) < s["p_bal_up"]) & fired
            pdn = s["p_bal_up"] * (k / NPT) / (1 - k / NPT)
            down = (rng.random(fired.shape) < pdn) & ~fired
            self.m[li] = np.clip(self.m[li] + up.sum(0) - down.sum(0), 0, s["m_cap"]).astype(np.int16)
            self.theta[li] = self.theta[li] * s["th_keep"] ** n + s["th_plus"] * fired.sum(0)
            if li == 0:
                self.won0 += fired.sum(0)
                self.age0 += n
            b, t, j = np.nonzero(fired)
            boost = np.where(right[b], s["boost"], 1.0) if li < 2 else s["boost"]
            keep = rng.random(len(b)) < s["p_feat"] * boost
            b, t, j = b[keep], t[keep], j[keep]
            if not len(b):
                continue
            if li == 0:
                tsrc = r["t_in"][b[:, None], self.src0[t]]
            else:
                below = r["first"][li - 1].reshape(n, -1)
                src = self.src1 if li == 1 else self.src2
                tsrc = below[b[:, None], src[t, j]]
                tsrc = np.where(tsrc < 0, s["steps"], tsrc)
            self._rule1(li, b, t, j, f[b, t, j], tsrc)
        self.seen += n
        if feat and s["route"] and self.seen >= self.next_route:
            self.next_route += s["route_every"]
            self._route()
        return r

    def _route(self):
        s, rng = self.s, self.rng
        use = (self.won0 > 0).mean(1)
        for t in np.nonzero(self.alive0 & (use < s["idle_use"]) & (self.age0 > s["route_every"]))[0]:
            if rng.random() < s["p_move"]:
                self.alive0[t] = False
                self.spares.append(t)
                self.moves["idle"] += 1
        # spares go to the patch of the busiest bottom tile (nudged)
        while self.spares and rng.random() < s["p_move"]:
            t = self.spares.pop(0)
            busiest = np.argmax(np.where(self.alive0, self.won0.sum(1), -1))
            c = np.clip(self.corner[busiest] + rng.integers(-2, 3, 2), 0, 28 - s["patch"])
            self.corner[t] = c
            self.src0[t] = self._patch(c)
            self.W0[t] = rng.random(self.W0[t].shape) < s["on_share"]
            self.m[0][t] = s["m_init"]
            self.theta[0][t] = 0
            self.alive0[t] = True
            self.age0[t] = 0
            self.moves["replace"] += 1
        self.won0[:] = 0

    def measure(self, x, batch=250):
        return np.concatenate([self.run(x[i:i + batch])["answer"] for i in range(0, len(x), batch)])

    def report(self):
        return dict(bottom_tiles=int(self.alive0.sum()), spares=len(self.spares), moves=dict(self.moves))


def experiment(name, s, passes, data, log_every=20000, n_test=None):
    x_tr, y_tr, x_te, y_te = data
    if n_test:
        x_te, y_te = x_te[:n_test], y_te[:n_test]
    print(f"\n=== {name} ===", flush=True)
    net = StackD6(s)
    B = s["batch"]
    t0 = time.time()
    rng = np.random.default_rng(s["seed"] + 1)
    for p in range(passes):
        order = rng.permutation(len(x_tr))
        start = net.seen
        for i in range(0, len(order), B):
            net.learn(x_tr[order[i:i + B]], y_tr[order[i:i + B]])
            if (net.seen - start) % log_every < B:
                print(f"    pass {p + 1}: {net.seen - start:6d} pictures, right on last 2000: "
                      f"{100 * np.mean(net.run_correct[-2000:]):5.1f}%  {net.report()}  ({time.time() - t0:.0f} s)",
                      flush=True)
    acc = float((net.measure(x_te) == y_te).mean())
    res = dict(name=name, acc_dopa=acc, secs=time.time() - t0, flips_per_switch=net.flips / 1e7,
               pictures=net.seen, **net.report())
    print(f"    RESULT ({res['secs']:.0f} s): chip answers {100 * acc:.2f}% of {len(y_te):,} test digits right; "
          f"{net.report()}; switch flips per switch {res['flips_per_switch']:.2f}", flush=True)
    return net, res
