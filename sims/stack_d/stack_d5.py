# stack_d5.py
#
# Stage 5: leo's tiled 10-million-switch chip (2026-12-12).
#
#   * NEURON = capacitor + 100 switches. Each switch is hard-wired from one input
#     straight into the core (no synapse units). An input's weight = how many of
#     its switches into that neuron are on.
#   * TILE = 100 neurons with one drain group (first to fire wins). 1,000 identical
#     tiles = 10 million switches.
#   * LAYERS start as a pyramid: 600 / 300 / 75 hidden tiles + 25 ANSWER tiles.
#     A layer-1 tile looks at a 5 x 5 patch of the picture. A higher tile listens
#     to the 4 nearest tiles of the layer below (400 neurons).
#   * ANSWER TILES (leo, 2026-12-12: no hard-wired answer lines) are ordinary tiles
#     from the same pool. Neuron j of an answer tile stands for label j % 10
#     (10 neurons per label per tile). Each answer tile listens to the 4 nearest
#     tiles of the top layer, like any tile. Its winner is its VOTE; the chip's
#     answer is the label with the most votes.
#   * LEARNING = stage 3/4: rule 1 with "one on, one off", ONE coin per neuron
#     (boosted after a right answer), learned-balance drains, short-term threshold.
#     Answer tiles use the same rule, steered by the right/wrong signal:
#       - winner had the right label: rule 1 (coin boosted);
#       - winner had the wrong label: rule 1 reversed (inputs that came before turn
#         OFF; the "no-go" job is now done inside the neuron);
#       - winner wrong or no winner: the right-label neuron that came closest to
#         firing in that tile learns rule 1 as if it had fired (dopamine push).
#   * TILE ROUTING (slow coin, every `route_every` pictures):
#       idle  - a tile whose neurons hardly ever win becomes a SPARE;
#       widen - a spare joins a layer whose tiles stay busy, next to its busiest tile
#               (answer tiles included);
#       deepen- a spare is placed on top of the top hidden layer for a trial; if its
#               neurons win reliably it is COMMITTED and, if a spare exists, an answer
#               tile is wired onto it; otherwise it goes back to the spares.

import time
import numpy as np

NPT = 100          # neurons per tile
SW = 100           # switches per neuron


def default_settings():
    return dict(
        tiles=(600, 300, 75),      # starting pyramid of hidden tiles
        ans_tiles=25,              # answer tiles (together they hear the whole top layer)
        labels=10,
        patch=5,                   # layer-1 patch side
        fan_in=4,                  # a higher tile listens to this many tiles below
        spread=("answer",),        # which tiles listen to tiles SPREAD over the picture instead of the
                                   # nearest ones: "answer" tiles, and/or hidden layer numbers (2, 3, ...)
        steps=4, leak=0.95, grace=2,
        on_share=0.25,             # 25 of each neuron's 100 switches on (its budget)
        max_flip=25,               # at most this many switches move per learning event
        p_feat=0.3, boost=1.5,
        th=(3.0, 1.5, 1.5, 1.5),   # threshold per hidden layer (packets); layers 4+ use the last
        th_a=1.0,                  # answer-tile threshold
        th_plus=0.3, th_keep=0.8,  # short-term threshold
        drain_unit=(0.1, 0.05, 0.05, 0.05), drain_a=0.05,
        m_init=13, m_cap=100, burst=20, p_bal_up=0.3,
        route=True, route_every=2000, p_move=0.3,
        idle_use=0.05,             # tile idle: under 5% of its neurons won in the window
        busy_use=0.8,              # layer busy: its tiles' average use above this
        trial=10000, commit_use=0.3,
        batch=16, seed=0,
    )


class Layer:
    def __init__(self, n_tiles, n_src, s, li):
        self.T, self.S = n_tiles, n_src
        self.cap = np.zeros((n_tiles, n_src, NPT), np.int16)
        self.k = np.zeros_like(self.cap)
        self.src = np.zeros((n_tiles, n_src), np.int64)       # source index (within its source layer)
        self.src_layer = np.zeros(n_tiles, np.int64)           # which layer a tile listens to (-1 = picture)
        self.m = np.full((n_tiles, NPT), s["m_init"], np.int16)
        self.theta = np.zeros((n_tiles, NPT), np.float32)
        self.pos = np.zeros((n_tiles, 2))                        # where on the picture the tile "sits"
        self.alive = np.ones(n_tiles, bool)
        self.won = np.zeros((n_tiles, NPT), np.int32)            # wins in the current routing window
        self.age = np.zeros(n_tiles, np.int64)                   # pictures since placed
        self.li = li

    def wire(self, t, src, src_layer, pos, rng, s):
        """Hard-wire tile t: each neuron's 100 switches spread at random over its sources."""
        self.src[t] = src
        self.src_layer[t] = src_layer
        self.pos[t] = pos
        for j in range(NPT):
            self.cap[t, :, j] = np.bincount(rng.integers(0, self.S, SW), minlength=self.S)
        self.k[t] = rng.binomial(self.cap[t], s["on_share"]).astype(np.int16)
        self.m[t] = s["m_init"]
        self.theta[t] = 0
        self.won[t] = 0
        self.age[t] = 0
        self.alive[t] = True

    def add_slot(self, s):
        grow = lambda a, fill: np.concatenate([a, np.full((1,) + a.shape[1:], fill, a.dtype)])
        self.cap, self.k = grow(self.cap, 0), grow(self.k, 0)
        self.src, self.src_layer = grow(self.src, 0), grow(self.src_layer, 0)
        self.m, self.theta = grow(self.m, s["m_init"]), grow(self.theta, 0)
        self.pos, self.alive = grow(self.pos, 0), grow(self.alive, False)
        self.won, self.age = grow(self.won, 0), grow(self.age, 0)
        self.T += 1
        return self.T - 1


class StackD5:

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        np.random.seed(s["seed"])
        P = s["patch"]
        self.trial = None                            # (layer, tile, start picture) of a deepen trial
        self.spares = []                             # (layer, tile) of spare tiles; layer -1 = answer
        self.layers = []                             # hidden layers
        n1 = s["tiles"][0]
        L = Layer(n1, P * P, s, 0)
        for t in range(n1):
            self._wire_l1(L, t, rng.integers(0, 28 - P + 1, 2))
        self.layers.append(L)
        for li, nt in enumerate(s["tiles"][1:], start=1):
            L = Layer(nt, s["fan_in"] * NPT, s, li)
            below = self.layers[-1]
            for t in range(nt):
                self._wire_up(L, t, li - 1, below.pos[rng.integers(below.T)] + rng.normal(0, 2, 2))
            self.layers.append(L)
        # answer tiles: spread over the top layer so that together they hear all of it
        top = self.layers[-1]
        self.ans = Layer(s["ans_tiles"], s["fan_in"] * NPT, s, "answer")
        order = np.argsort(top.pos[:, 0] * 28 + top.pos[:, 1])
        for t, g in enumerate(np.array_split(order, s["ans_tiles"])):
            self._wire_up(self.ans, t, len(self.layers) - 1, top.pos[g].mean(0))
        self.label = np.arange(NPT) % s["labels"]
        self.seen = 0
        self.run_correct = []
        self.flips = 0
        self.moves = dict(idle=0, widen=0, deepen_try=0, deepen_keep=0, deepen_drop=0, answer_add=0)
        self.next_route = s["route_every"]

    # -- wiring -------------------------------------------------------------------

    def _wire_l1(self, L, t, corner):
        P = self.s["patch"]
        ys, xs = np.mgrid[corner[0]:corner[0] + P, corner[1]:corner[1] + P]
        L.wire(t, (ys * 28 + xs).ravel(), -1, corner + P / 2, self.rng, self.s)

    def _wire_up(self, L, t, src_li, pos):
        """A tile listens to the fan_in live tiles of layer src_li nearest to pos,
        or (spread wiring) to fan_in live tiles picked at random over the whole picture."""
        below = self.layers[src_li]
        live = np.nonzero(below.alive)[0]
        tag = "answer" if L.li == "answer" else L.li + 1
        if tag in self.s["spread"]:
            near = self.rng.choice(live, min(self.s["fan_in"], len(live)), replace=False)
            L.wire(t, (near[:, None] * NPT + np.arange(NPT)[None, :]).ravel()
                   if len(near) == self.s["fan_in"] else
                   (np.resize(near, self.s["fan_in"])[:, None] * NPT + np.arange(NPT)[None, :]).ravel(),
                   src_li, pos, self.rng, self.s)
            return
        d = ((below.pos[live] - pos) ** 2).sum(1)
        near = live[np.argsort(d)[:self.s["fan_in"]]]
        if len(near) < self.s["fan_in"]:
            near = np.resize(near, self.s["fan_in"])
        src = (near[:, None] * NPT + np.arange(NPT)[None, :]).ravel()
        L.wire(t, src, src_li, below.pos[near].mean(0), self.rng, self.s)

    def all_layers(self):
        return self.layers + [self.ans]

    def _th(self, L, li):
        s = self.s
        if L is self.ans:
            return s["th_a"], s["drain_a"]
        return s["th"][min(li, len(s["th"]) - 1)], s["drain_unit"][min(li, len(s["drain_unit"]) - 1)]

    # -- one batch through the chip ------------------------------------------------

    def run(self, x):
        s = self.s
        T = s["steps"]
        n = len(x)
        t_in = np.minimum(np.floor((1.0 - x) * T), T).astype(np.int16)
        LL = self.all_layers()
        st = []
        for li, L in enumerate(LL):
            th0, du = self._th(L, li)
            th = th0 + L.theta + np.where(L.alive, 0, np.inf)[:, None]
            st.append(dict(W=L.k.astype(np.float32), th=th.astype(np.float32), dr=L.m.astype(np.float32) * du,
                           v=np.zeros((n, L.T, NPT), np.float32),
                           first=np.full((n, L.T, NPT), -1, np.int16),
                           peak=np.zeros((n, L.T, NPT), np.float32),
                           done=np.zeros((n, L.T), bool)))
        for t in range(T):
            spikes = []                                             # this step's spikes, per hidden layer
            for li, L in enumerate(LL):
                d = st[li]
                if li == 0:
                    X = (t_in == t).astype(np.float32)[:, L.src]
                elif L is self.ans:
                    X = np.zeros((n, L.T, L.S), np.float32)
                    for q in np.unique(L.src_layer):
                        tt = L.src_layer == q
                        X[:, tt] = spikes[q][:, L.src[tt]]
                else:
                    X = spikes[li - 1][:, L.src]
                I = np.einsum("nts,tsk->ntk", X, d["W"])
                if t == 0:
                    I -= d["dr"][None]
                I -= d["done"][:, :, None] * d["dr"][None] * s["burst"]
                d["v"] = s["leak"] * d["v"] + I
                over = d["v"] / d["th"][None]
                d["peak"] = np.maximum(d["peak"], np.where(d["done"][:, :, None], 0, over))
                ok = (over >= 1.0) & ~d["done"][:, :, None]
                key = np.where(ok, over + 1e-4 * np.random.random(over.shape), -np.inf)
                best = key.argmax(2)
                spk = np.zeros(over.shape, bool)
                np.put_along_axis(spk, best[:, :, None], ok.any(2)[:, :, None], axis=2)
                d["v"][spk] = 0.0
                d["first"][spk & (d["first"] < 0)] = t
                d["done"] |= spk.any(2)
                if L is not self.ans:
                    spikes.append(spk.reshape(n, -1).astype(np.float32))
        fa = st[-1]["first"]                                       # answer tiles (n, tiles, NPT)
        ok = self.ans.alive[None, :, None] & (fa >= 0)
        votes = np.zeros((n, s["labels"]))
        early = np.zeros((n, s["labels"]))
        for c in range(s["labels"]):
            sel = self.label == c
            votes[:, c] = ok[:, :, sel].sum((1, 2))
            early[:, c] = np.where(ok[:, :, sel], s["steps"] - fa[:, :, sel], 0).sum((1, 2))
        score = votes + 1e-3 * early + 1e-6 * np.random.random(votes.shape)
        return dict(t_in=t_in, first=[d["first"] for d in st], peak=st[-1]["peak"],
                    answer=score.argmax(1), voted=votes.sum(1))

    # -- learning --------------------------------------------------------------------

    def _rule1(self, L, b, t, j, tf, tsrc, reverse=None):
        """Rule 1, one on / one off, for the (picture b, tile t, neuron j) events given.
        reverse[i] True = the opposite flips (inputs that came before turn off)."""
        s, rng = self.s, self.rng
        before = (tsrc <= tf[:, None] + s["grace"]) & (tsrc < s["steps"])
        if reverse is not None:
            before = before ^ reverse[:, None]
        old = L.k[t, :, j]
        cap = L.cap[t, :, j]
        on = before & (old < cap)
        off = ~before & (old > 0)
        mm = np.minimum(np.minimum(on.sum(1), off.sum(1)), s["max_flip"])[:, None]
        r_on = np.argsort(np.argsort(np.where(on, rng.random(on.shape), 2.0), 1), 1)
        r_off = np.argsort(np.argsort(np.where(off, rng.random(on.shape), 2.0), 1), 1)
        new = old + (on & (r_on < mm)) - (off & (r_off < mm))
        self.flips += int(2 * mm.sum())
        L.k[t, :, j] = new.astype(np.int16)

    def _src_times(self, r, L, b, t):
        """Spike time of each source of tile t in picture b (silent = 'after')."""
        s = self.s
        out = np.empty((len(b), L.S), np.int64)
        for q in np.unique(L.src_layer[t]):
            sel = L.src_layer[t] == q
            if q < 0:
                out[sel] = r["t_in"][b[sel][:, None], L.src[t[sel]]]
            else:
                fb = r["first"][q].reshape(len(r["t_in"]), -1)
                out[sel] = fb[b[sel][:, None], L.src[t[sel]]]
        return np.where(out < 0, s["steps"], out)

    def _homeo(self, L, fired, n):
        s, rng = self.s, self.rng
        L.won += fired.sum(0)
        up = (rng.random(fired.shape) < s["p_bal_up"]) & fired
        pdn = s["p_bal_up"] * (1 / NPT) / (1 - 1 / NPT)
        down = (rng.random(fired.shape) < pdn) & ~fired
        L.m = np.clip(L.m + up.sum(0) - down.sum(0), 0, s["m_cap"]).astype(np.int16)
        L.theta = L.theta * s["th_keep"] ** n + s["th_plus"] * fired.sum(0)
        L.age += n

    def learn(self, x, y, feat=True, out=True):
        s, rng = self.s, self.rng
        r = self.run(x)
        n = len(x)
        right = r["answer"] == y
        self.run_correct.extend(right.astype(float).tolist())
        if feat:
            for li, L in enumerate(self.layers):
                f = r["first"][li]
                fired = f >= 0
                self._homeo(L, fired, n)
                b, t, j = np.nonzero(fired)
                keep = rng.random(len(b)) < s["p_feat"] * np.where(right[b], s["boost"], 1.0)
                b, t, j = b[keep], t[keep], j[keep]
                if len(b):
                    self._rule1(L, b, t, j, f[b, t, j], self._src_times(r, L, b, t))
        if out:
            self._learn_answers(r, y, n)
        self.seen += n
        if feat and s["route"] and self.seen >= self.next_route:
            self.next_route += s["route_every"]
            self._route()
        return r

    def _learn_answers(self, r, y, n):
        s, rng = self.s, self.rng
        A = self.ans
        f = r["first"][-1]
        fired = (f >= 0) & A.alive[None, :, None]
        self._homeo(A, fired, n)
        # winners: right label -> rule 1 (boosted coin), wrong label -> reversed
        b, t, j = np.nonzero(fired)
        good = self.label[j] == y[b]
        keep = rng.random(len(b)) < s["p_feat"] * np.where(good, s["boost"], 1.0)
        bb, tt, jj, gg = b[keep], t[keep], j[keep], good[keep]
        if len(bb):
            self._rule1(A, bb, tt, jj, f[bb, tt, jj], self._src_times(r, A, bb, tt), reverse=~gg)
        # dopamine push: where the tile's winner was wrong (or none), the closest right-label neuron learns
        won_right = np.zeros((n, A.T), bool)
        won_right[b[good], t[good]] = True
        pk = np.where(self.label[None, None, :] == y[:, None, None], r["peak"], -1.0)
        jbest = pk.argmax(2)
        b2, t2 = np.nonzero(~won_right & A.alive[None, :] & (pk.max(2) > 0))
        keep = rng.random(len(b2)) < s["p_feat"] * s["boost"]
        b2, t2 = b2[keep], t2[keep]
        if len(b2):
            j2 = jbest[b2, t2]
            tf = np.full(len(b2), s["steps"] - 1)
            self._rule1(A, b2, t2, j2, tf, self._src_times(r, A, b2, t2))

    # -- tile routing (slow) ------------------------------------------------------------

    def _layer(self, li):
        return self.ans if li == -1 else self.layers[li]

    def _route(self):
        s, rng = self.s, self.rng
        win = s["route_every"]
        ids = list(range(len(self.layers))) + [-1]
        use = {li: (self._layer(li).won > 0).mean(1) for li in ids}
        # idle tiles -> spares (not the trial tile, not a layer's last tile)
        for li in ids:
            L = self._layer(li)
            for t in np.nonzero(L.alive & (use[li] < s["idle_use"]) & (L.age > win))[0]:
                if self.trial is not None and self.trial[:2] == (li, t):
                    continue
                if L.alive.sum() <= 1 or rng.random() > s["p_move"]:
                    continue
                L.alive[t] = False
                self.spares.append((li, t))
                self.moves["idle"] += 1
        # a deepen trial ends: keep or drop
        if self.trial is not None and self.seen - self.trial[2] >= s["trial"]:
            li, t, _ = self.trial
            self.trial = None
            if use[li][t] >= s["commit_use"]:
                self.moves["deepen_keep"] += 1
                if self.spares:                      # give the new layer an answer tile
                    self._place(self.spares.pop(0), -1, src_li=li, pos=self.layers[li].pos[t])
                    self.moves["answer_add"] += 1
            else:
                self.layers[li].alive[t] = False
                self.spares.append((li, t))
                self.moves["deepen_drop"] += 1
        if self.spares and rng.random() < s["p_move"]:
            mean_use = {li: (use[li][self._layer(li).alive].mean() if self._layer(li).alive.any() else 0) for li in ids}
            busy = [li for li in ids if mean_use[li] > s["busy_use"]]
            if busy:
                li = max(busy, key=lambda q: mean_use[q])
                L = self._layer(li)
                tb = int(np.argmax(np.where(L.alive, use[li], -1)))
                self._place(self.spares.pop(0), li, src_li=int(L.src_layer[tb]), pos=L.pos[tb] + rng.normal(0, 2, 2))
                self.moves["widen"] += 1
            elif self.trial is None:
                top = len(self.layers) - 1
                if self.layers[top].alive.sum() > 1:   # don't stack a trial on a 1-tile layer
                    pos = self.layers[top].pos[rng.choice(np.nonzero(self.layers[top].alive)[0])]
                    t = self._place(self.spares.pop(0), len(self.layers), src_li=top, pos=pos)
                    self.trial = (len(self.layers) - 1, t, self.seen)
                    self.moves["deepen_try"] += 1
        for li in ids:
            self._layer(li).won[:] = 0

    def _place(self, spare, li, src_li, pos):
        """Re-wire a spare tile into layer li (len(layers) = a new hidden layer on top,
        -1 = the answer tiles), listening to layer src_li near pos. Returns its slot."""
        s = self.s
        if li == len(self.layers):
            self.layers.append(Layer(0, s["fan_in"] * NPT, s, li))
        L = self._layer(li)
        dead = [t for t in np.nonzero(~L.alive)[0] if (li, t) not in self.spares and (li, t) != spare]
        t = dead[0] if dead else L.add_slot(s)
        if li == 0:
            corner = np.clip((pos - s["patch"] / 2).round(), 0, 28 - s["patch"]).astype(int)
            self._wire_l1(L, t, corner)
        else:
            self._wire_up(L, t, src_li, pos)
        return t

    # -- measuring --------------------------------------------------------------------------

    def measure(self, x, batch=250):
        return np.concatenate([self.run(x[i:i + batch])["answer"] for i in range(0, len(x), batch)])

    def report(self):
        live = [int(L.alive.sum()) for L in self.layers]
        return dict(tiles_per_layer=live, answer_tiles=int(self.ans.alive.sum()),
                    spares=len(self.spares), moves=dict(self.moves))


def experiment(name, s, passes, data, out_passes=0, log_every=20000):
    x_tr, y_tr, x_te, y_te = data
    print(f"\n=== {name} ===", flush=True)
    net = StackD5(s)
    B = s["batch"]
    t0 = time.time()
    rng = np.random.default_rng(s["seed"] + 1)
    for p, feat in enumerate([True] * passes + [False] * out_passes):
        order = rng.permutation(len(x_tr))
        start = net.seen
        for i in range(0, len(order), B):
            idx = order[i:i + B]
            net.learn(x_tr[idx], y_tr[idx], feat=feat, out=True)
            if (net.seen - start) % log_every < B:
                rep = net.report()
                print(f"    pass {p + 1}{'' if feat else ' (answer tiles only)'}: {net.seen - start:6d} pictures, "
                      f"right on last 2000: {100 * np.mean(net.run_correct[-2000:]):5.1f}%  hidden tiles per layer "
                      f"{rep['tiles_per_layer']}, answer tiles {rep['answer_tiles']}, spares {rep['spares']}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
    acc = float((net.measure(x_te) == y_te).mean())
    rep = net.report()
    res = dict(name=name, acc_dopa=acc, secs=time.time() - t0, flips_per_switch=net.flips / 1e7,
               pictures=net.seen, **rep)
    print(f"    RESULT ({res['secs']:.0f} s): chip answers {100 * acc:.2f}% of the {len(y_te):,} test digits right")
    print(f"      hidden tiles per layer at the end: {rep['tiles_per_layer']}, answer tiles {rep['answer_tiles']} "
          f"(spares {rep['spares']})")
    print(f"      tile moves: {rep['moves']}; switch flips per switch: {res['flips_per_switch']:.2f}", flush=True)
    return net, res
