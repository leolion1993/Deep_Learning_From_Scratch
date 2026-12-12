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
        tiles=(99,), patch=10, labels=10, ans_tiles=10, ans_cover=True,   # SPEC_V5: 99 feature, 10 answer (+10 no-go); tiles=(a, b) = old pyramid
        mid_from=9,                 # bottom tiles wired into each middle tile
        k_win=(10, 10, 10),         # winners per tile: bottom, middle, answer
        steps=4, leak=0.95, grace=2,
        on_share=0.25,
        max_flip=1,                 # LOCKED (leo): at most 1 on + 1 off per neuron per event
        p_feat=0.3, boost=1.5,
        th=(4.0, 2.0, 2.0),         # base threshold (switch packets) per layer
        th_plus=0.3, th_keep=0.8,
        drain_unit=(0.1, 0.05, 0.05), m_init=13, m_cap=100, burst=20, p_bal_up=0.3,
        teach=False,                # teacher line (NOT in spec; off by default)
        nogo_drain=True,            # spec: each answer neuron has its own no-go drain neuron (same 100 inputs)
        th_ng=4.0, p_ng=0.3, ng_step=1,        # no-go threshold; no-go coin floor (boosted x1.5 after a wrong answer)
        flip_wrong=False, ans_on_error=False,   # old experiments (not in spec), off
        route=True, route_every=2000, p_move=0.3, idle_use=0.05,
        batch=16, seed=0,
    )


class StackD6:

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        np.random.seed(s["seed"])
        P = s["patch"]
        nb, nm = (tuple(s["tiles"]) + (0,))[:2]
        self.flat = nm == 0                     # flat: features feed the answer tile directly
        self.nt = [nb, nm, s["ans_tiles"]]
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
        if self.flat:
            # answer: each answer neuron hears one random neuron from each of 100 random feature tiles
            na = s["ans_tiles"]
            self.src2 = np.zeros((na, NPT, NPT), np.int64)
            if s["ans_cover"]:
                # leo's widen: each digit's answer neurons together hear every feature output once
                for c in range(s["labels"]):
                    who = [(a, j) for a in range(na) for j in range(NPT) if j % s["labels"] == c]
                    outs = rng.permutation(nb * NPT)
                    need = len(who) * NPT
                    outs = np.concatenate([outs, rng.choice(nb * NPT, max(0, need - len(outs)), replace=False)])
                    for i, (a, j) in enumerate(who):
                        self.src2[a, j] = outs[i * NPT:(i + 1) * NPT]
            else:
                for a in range(na):
                    for j in range(NPT):
                        tiles = rng.choice(nb, NPT, replace=nb < NPT)
                        self.src2[a, j] = tiles * NPT + rng.integers(0, NPT, NPT)
        else:
            # answer: neuron j hears middle tile j
            self.src2 = (np.arange(NPT)[:, None] * NPT + np.arange(NPT)[None, :])[None]   # (1, 100, 100)
        self.W2 = rng.random(self.src2.shape) < s["on_share"]
        self.NGW = np.zeros(self.src2.shape, bool)              # no-go drain switches start off (stage 3: ng_init 0)
        self.flips_ng = 0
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
                th[np.broadcast_to(self.label[None, None, :] != y[:, None, None], th.shape)] = np.inf      # teacher drains wrong digits
            st.append(dict(th=th.astype(np.float32), dr=self.m[li].astype(np.float32) * s["drain_unit"][li],
                           v=np.zeros((n, self.nt[li], NPT), np.float32),
                           first=np.full((n, self.nt[li], NPT), -1, np.int16),
                           count=np.zeros((n, self.nt[li]), np.int16),
                           done=np.zeros((n, self.nt[li]), bool)))
            if li == 2:
                st[-1]["vng"] = np.zeros((n, self.nt[2], NPT), np.float32)
                st[-1]["veto"] = np.zeros((n, self.nt[2], NPT), bool)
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
                    if li == 1 and self.flat:
                        continue
                    src, W = (self.src1, self.W1) if li == 1 else (self.src2, self.W2)
                    Xs = spikes[self._below(li)][:, src]
                    I = (Xs & W[None]).sum(-1).astype(np.float32)
                    if li == 2 and s["nogo_drain"]:
                        # no-go drain neuron (one per answer neuron): fires at its threshold and
                        # drains its answer neuron for the rest of the picture
                        d["vng"] = s["leak"] * d["vng"] + (Xs & self.NGW[None]).sum(-1)
                        ng = d["vng"] >= s["th_ng"]
                        d["vng"][ng] = 0.0
                        d["veto"] |= ng
                        I -= d["veto"] * 1e5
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
        fa = st[2]["first"].reshape(n, -1)                                         # free answer run
        votes = np.zeros((n, s["labels"]))
        for c in range(s["labels"]):
            sel = fa[:, np.tile(self.label, self.nt[2]) == c]
            votes[:, c] = (sel >= 0).sum(1) + 1e-3 * np.where(sel >= 0, T - sel, 0).sum(1)
        votes += 1e-6 * np.random.random(votes.shape)
        firsts = [st[0]["first"], st[1]["first"], st[3]["first"] if teach else st[2]["first"]]
        return dict(t_in=t_in, first=firsts, free=st[2]["first"], answer=votes.argmax(1), voted=(fa >= 0).sum(1),
                    vetoed=st[2]["veto"].sum((1, 2)))

    def _below(self, li):
        return 0 if (li == 2 and self.flat) else li - 1

    # -- learning --------------------------------------------------------------------

    def _rule1(self, li, b, t, j, tf, tsrc, reverse=False):
        s, rng = self.s, self.rng
        W = [self.W0, self.W1, self.W2][li]
        before = (tsrc <= tf[:, None] + s["grace"]) & (tsrc < s["steps"])
        if reverse:                       # no-go: inputs that came before turn OFF, others turn on
            before = ~before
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
        layers = ([0, 2] if self.flat else [0, 1, 2]) if feat else [2]
        for li in layers:
            f = r["first"][li]
            fired = (r["free"] if li == 2 else f) >= 0     # answer balance from the real (free) run
            k = s["k_win"][li]
            up = (rng.random(fired.shape) < s["p_bal_up"]) & fired
            pdn = s["p_bal_up"] * (k / NPT) / (1 - k / NPT)
            down = (rng.random(fired.shape) < pdn) & ~fired
            self.m[li] = np.clip(self.m[li] + up.sum(0) - down.sum(0), 0, s["m_cap"]).astype(np.int16)
            self.theta[li] = self.theta[li] * s["th_keep"] ** n + s["th_plus"] * fired.sum(0)
            if li == 0:
                self.won0 += fired.sum(0)
                self.age0 += n
            b, t, j = np.nonzero(f >= 0)
            if li == 2 and s["ans_on_error"]:
                # answer neurons learn only from pictures the free run got wrong
                sel = ~right[b]
                b, t, j = b[sel], t[sel], j[sel]
            if li < 2:
                boost = np.where(right[b], s["boost"], 1.0)
            elif s["teach"]:
                boost = s["boost"]
            else:
                boost = np.where(self.label[j] == y[b], s["boost"], 1.0)   # push coin boosted when its digit is right
            keep = rng.random(len(b)) < s["p_feat"] * boost
            b, t, j = b[keep], t[keep], j[keep]
            if not len(b):
                continue
            if li == 0:
                tsrc = r["t_in"][b[:, None], self.src0[t]]
            else:
                below = r["first"][self._below(li)].reshape(n, -1)
                src = self.src1 if li == 1 else self.src2
                tsrc = below[b[:, None], src[t, j]]
                tsrc = np.where(tsrc < 0, s["steps"], tsrc)
            self._rule1(li, b, t, j, f[b, t, j], tsrc)
        if s["flip_wrong"]:
            # no-go [core spec, now inside the answer neurons]: answer neurons that won the
            # free run with the WRONG digit learn rule 1 reversed
            f = r["free"]
            b, t, j = np.nonzero((f >= 0) & (self.label[None, None, :] != y[:, None, None]))
            keep = rng.random(len(b)) < s["p_feat"] * s["boost"]
            b, t, j = b[keep], t[keep], j[keep]
            if len(b):
                below = r["first"][self._below(2)].reshape(n, -1)
                tsrc = below[b[:, None], self.src2[t, j]]
                self._rule1(2, b, t, j, f[b, t, j], np.where(tsrc < 0, s["steps"], tsrc), reverse=True)
        if s["nogo_drain"]:
            self._learn_nogo(r, y, n)
        self.seen += n
        if feat and s["route"] and self.seen >= self.next_route:
            self.next_route += s["route_every"]
            self._route()
        return r

    def _learn_nogo(self, r, y, n):
        """Stage 3 no-go rule: for every answering neuron that fired, the inputs that came before
        it ("helped") get a no-go switch ON after a wrong answer (coin boosted) and OFF after a
        right one (floor coin). One coin per neuron."""
        s, rng = self.s, self.rng
        f = r["free"]
        # as in stage 3, the answer LINE that gave the chip's answer learns: here, the
        # answer neurons of the answered digit that fired; dopamine = chip right/wrong
        b, t, j = np.nonzero((f >= 0) & (self.label[None, None, :] == r["answer"][:, None, None]))
        if not len(b):
            return
        wrong = r["answer"][b] != y[b]
        keep = rng.random(len(b)) < s["p_ng"] * np.where(wrong, s["boost"], 1.0)
        b, t, j, wrong = b[keep], t[keep], j[keep], wrong[keep]
        if not len(b):
            return
        below = r["first"][self._below(2)].reshape(n, -1)
        tsrc = below[b[:, None], self.src2[t, j]]
        helped = (tsrc >= 0) & (tsrc <= f[b, t, j][:, None] + s["grace"])
        old = self.NGW[t, j, :]
        # at most ng_step switches move per event (stage 3 moved 1 unit of 26 per synapse per event)
        cand = np.where(wrong[:, None], helped & ~old, helped & old)
        rk = np.argsort(np.argsort(np.where(cand, rng.random(cand.shape), 2.0), 1), 1)
        flip = cand & (rk < s["ng_step"])
        new = old ^ flip
        self.flips_ng += int((new != old).sum())
        self.NGW[t, j, :] = new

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
