# stack_d3.py
#
# "Stack D core" (stage 3): leo's clean core spec, see SPEC.md.
# Built in steps, each switched on in run_stage3.py:
#   step 1: core + drain groups that learn balance + no-go drains on the answer lines
#   step 2: + growth and recycling (switches, synapses, neurons)
#   step 3: + emerging depth (a second layer of reserve neurons)
#
# What is the same as stage 1/2 (stack_d.py): "brighter = earlier" input, leaky
# capacitor neurons, 26-switch synapses at the start, rule 1 with a coin, the
# wider "before" window, smooth time inside a step (_cross).
#
# What is NEW here:
#   * The feature layer is split into DRAIN GROUPS. Each group has one drain
#     neuron. It fires once when the picture arrives (it listens to the input
#     lines), and again, every step, once `k_win` neurons of its group have
#     fired. So the first k_win neurons of each group win.
#   * Each feature neuron's synapse FROM its drain neuron has its own switches
#     (m). These learn BALANCE (Vogels 2011 style): neuron fires -> coin chance
#     to add a drain switch; drain fires but neuron stays quiet -> smaller chance
#     to remove one. This replaces the long-term threshold of stage 1/2.
#   * Only a SHORT-TERM threshold capacitor: +th_plus per spike, leaks back over
#     a few pictures.
#   * Coin with a floor: feature and answer push synapses learn at the floor
#     chance, boosted after a correct answer; no-go synapses are boosted after a
#     wrong answer.
#   * Each answer line has its own NO-GO drain neuron, with learnable synapses
#     from the feature neurons, that learns to block wrong answers.

import numpy as np
import stack_d as sd


def default_settings():
    return dict(
        n_feat=400, groups=4, k_win=1,   # 4 groups x 1 winner = 4 winners per picture
        steps=4, leak=0.95, units=26,
        init_max=6,                      # start: 0..6 switches on per synapse, so each neuron's
                                         # budget is about 3 x 784 = 2,350 on-switches
        th0=300.0,                       # feature threshold (packets)
        th_plus=20.0,                    # short-term threshold: rise per spike...
        th_keep=0.8,                     # ...and share kept after each picture (leaks over a few pictures)
        grace=2,                         # wider "before" window
        budget=True,                     # rule 1 "one on, one off": each switch turned on is matched by one
                                         # turned off among the neuron's "after" synapses (leo, 2026-12-12)
        p_feat=0.3,                      # rule 1 coin, floor
        boost=1.5,                       # coin x this after the right kind of answer
        # --- drain groups with learned balance ---
        drain_unit=30.0,                 # packets per drain switch per drain spike
        m_init=13, m_cap=100,            # drain switches per feature neuron (the spec's 1-100 range)
        burst=20,                        # drain spikes per step once a group has its winners
        p_bal_up=0.3,                    # neuron fired -> add a drain switch
        # p_bal_down is set so the target rate = k_win / group size (fair share)
        # --- answer lines ---
        th_ans=30.0, ans_init=13, p_ans=0.3,
        th_ng=60.0, ng_init=0, p_ng=0.3, ng_drain=1e5,
        batch=16, seed=0,
        # --- step 2: growth and recycling (off in step 1) ---
        grow=False,
        reserve=0.1,                     # share of neurons kept in reserve at power-on (step 2)
        sw_max=100,                      # switch count per synapse floats 1..100
        p_grow=0.3,                      # coin: full synapse still pushed -> gains a switch
        p_idle=0.02,                     # slow coin: idle part released to the reserve
        struct_every=1000,               # pictures between slow checks
        grace_new=5,                     # slow checks a new part is safe from release
        full_share=0.9,                  # "helpful synapses all maxed" = this share at their cap
        # --- step 3: depth (off in steps 1-2) ---
        depth=False,
        depth_share=0.25,                # layer 2 has this many reserve neurons per layer-1 neuron
        init2_max=4,                     # layer 2 listens loosely: few switches on at the start
        th2=10.0,                        # layer-2 threshold (packets)
        drain2_unit=0.5,                 # packets per layer-2 drain switch
        grace2=0,                        # layer-2 "before" window (steps)
        commit_n=30,                     # a layer-2 neuron that has fired this many times is committed
    )


class StackD3:

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        np.random.seed(s["seed"])
        N = s["n_feat"]
        G = s["groups"]
        self.gid = np.arange(N) % G                         # which drain group each neuron is in
        self.gsize = np.bincount(self.gid, minlength=G)
        self.active = np.ones(N, bool)                     # placed neurons (step 2: some start in reserve)
        if s["grow"] and s["reserve"] > 0:
            self.active[rng.permutation(N)[:int(s["reserve"] * N)]] = False
        self.pool = 0                                       # reserve switches (step 2)
        self.slots_free = 0                                 # reserve synapse slots (step 2)
        self.age = np.full((784, N), 10**6, np.int32)       # slow checks since a synapse was made
        self.n_age = np.full(N, 10**6, np.int32)            # slow checks since a neuron was placed
        self.rate = np.full(N, s["k_win"] * G / N)          # leaky firing rate (for "idle" and "busy"), starts at fair share
        self.n_sw_grow = self.n_sw_release = self.n_syn_grow = self.n_syn_release = 0
        self.n_neu_grow = self.n_neu_release = 0
        self.next_struct = s["struct_every"]
        self.k = rng.integers(0, s["init_max"] + 1, (784, N)).astype(np.int16)
        self.cap = np.full((784, N), s["units"], np.int16)
        self.m = np.full(N, s["m_init"], np.int16)          # drain switches onto each neuron
        self.theta = np.zeros(N, np.float32)                 # short-term threshold rise
        target = s["k_win"] / self.gsize.mean()
        self.p_bal_down = s["p_bal_up"] * target / (1 - target)
        # step 3: layer 2 of reserve neurons listening (loosely) to layer-1 spikes
        self.M = M = int(s["depth_share"] * N) if s["depth"] else 0
        self.k2 = rng.integers(0, s["init2_max"] + 1, (N, M)).astype(np.int16)
        self.m2 = np.full(M, s["m_init"], np.int16)
        self.theta2 = np.zeros(M, np.float32)
        self.fires2 = np.zeros(M, np.int64)
        self.committed = np.zeros(M, bool)
        self.p_bal_down2 = s["p_bal_up"] * (1.0 / max(M, 2)) / (1 - 1.0 / max(M, 2))
        self.A = np.full((N + M, 10), s["ans_init"], np.int16)   # answer push synapses (layer 1, then layer 2)
        self.NG = np.full((N + M, 10), s["ng_init"], np.int16)   # no-go synapses
        self.flips_feat = self.flips_ans = self.flips_ng = 0
        self.seen = 0
        self.run_correct = []
        self.ko = self.A            # names the report in stack_d.experiment uses
        self.backflips = 0

    @property
    def flips_out(self):
        return self.flips_ans

    # -- one batch through the chip ---------------------------------------------

    def run(self, x):
        s = self.s
        T, N, G = s["steps"], s["n_feat"], s["groups"]
        n = len(x)
        t_in = np.minimum(np.floor((1.0 - x) * T), T).astype(np.int16)
        W = (self.k * (self.cap > 0)).astype(np.float32)
        A = self.A.astype(np.float32)
        NG = self.NG.astype(np.float32)
        th = s["th0"] + self.theta + np.where(self.active, 0, np.inf).astype(np.float32)
        dr = self.m.astype(np.float32) * s["drain_unit"]     # drain charge per drain spike, per neuron
        v = np.zeros((n, N), np.float32)
        va = np.zeros((n, 10), np.float32)
        vng = np.zeros((n, 10), np.float32)
        first = np.full((n, N), -1, np.int16)
        first_a = np.full((n, 10), -1, np.int16)
        count = np.zeros((n, N), np.float32)
        charge_a = np.zeros((n, 10), np.float32)
        gcount = np.zeros((n, G), np.float32)
        g_drain = np.zeros((n, G), bool)                    # group drain is in "winners found" mode
        a_left = np.ones((n, 1), np.float32)
        a_drain = np.zeros((n, 1), bool)
        groups = [np.nonzero((self.gid == g) & self.active)[0] for g in range(G)]
        M = self.M
        W2 = self.k2.astype(np.float32)
        dr2 = self.m2.astype(np.float32) * s["drain2_unit"]           # layer-2 drain switches are smaller
        th2 = s["th2"] + self.theta2
        v2 = np.zeros((n, M), np.float32)
        first2 = np.full((n, M), -1, np.int16)
        count2 = np.zeros((n, M), np.float32)
        left2 = np.ones((n, 1), np.float32)
        fast = (s["k_win"] == 1 and N % G == 0 and self.active.all()
                and np.array_equal(self.gid, np.arange(N) % G))
        for t in range(T):
            pre = (t_in == t).astype(np.float32)
            I = pre @ W
            if t == 0:
                I -= dr                                      # drain fires as the picture arrives
            I -= g_drain[:, self.gid] * (dr * s["burst"])    # groups that have their winners
            v = s["leak"] * v + I
            if fast:
                # same as the loop below, for 1 winner per group, all groups at once
                over = (v / th).reshape(n, -1, G)
                ok = (over >= 1.0) & (gcount < 1)[:, None, :]
                key = np.where(ok, over + 1e-4 * np.random.random(over.shape), -np.inf)
                best = key.argmax(1)                                    # (n, G)
                spk3 = np.zeros(over.shape, bool)
                np.put_along_axis(spk3, best[:, None, :], ok.any(1)[:, None, :], axis=1)
                spk = spk3.reshape(n, N)
            else:
                spk = np.zeros((n, N), bool)
                for g, cols in enumerate(groups):
                    left = (s["k_win"] - gcount[:, g:g + 1])
                    spk[:, cols] = sd.StackD._cross(v[:, cols], th[cols], left)
            v[spk] = 0.0
            first[spk & (first < 0)] = t
            spk = spk.astype(np.float32)
            count += spk
            if fast:
                gcount += spk.reshape(n, -1, G).sum(1)
            else:
                for g, cols in enumerate(groups):
                    gcount[:, g] += spk[:, cols].sum(1)
            g_drain |= gcount >= s["k_win"]
            if M:
                # layer 2: same kind of neurons, one drain group, first one wins
                I2 = spk @ W2 - (dr2 if t == 0 else 0) - (left2 <= 0) * dr2 * s["burst"]
                v2 = s["leak"] * v2 + I2
                s2 = sd.StackD._cross(v2, th2, left2)
                v2[s2] = 0.0
                first2[s2 & (first2 < 0)] = t
                s2 = s2.astype(np.float32)
                count2 += s2
                left2 -= s2.sum(1, keepdims=True)
                feats = np.concatenate([spk, s2 * self.committed], axis=1)   # only committed ones reach the answers
            else:
                feats = spk
            # no-go drains (one per answer line) see the same feature spikes first
            vng = s["leak"] * vng + feats @ NG
            ng = vng >= s["th_ng"]
            vng[ng] = 0.0
            Ia = feats @ A - ng * s["ng_drain"] - a_drain * 1e5
            va = s["leak"] * va + Ia
            charge_a += np.maximum(feats @ A, 0)
            sa = sd.StackD._cross(va, np.full(10, s["th_ans"], np.float32), a_left)
            va[sa] = 0.0
            first_a[sa & (first_a < 0)] = t
            a_left -= sa.sum(1, keepdims=True)
            a_drain |= a_left <= 0
        fired_a = first_a >= 0
        score = np.where(fired_a, 1e6 - first_a, 0) + 1e-6 * charge_a   # first to fire; else most charge
        return dict(t_in=t_in, first=first, count=count, first_a=first_a, answer=score.argmax(1),
                    first2=first2, count2=count2)

    # -- learning -------------------------------------------------------------------

    def learn(self, x, y, feat=True, out=True):
        s, rng = self.s, self.rng
        r = self.run(x)
        n = len(x)
        U = s["units"]
        for b in range(n):
            right = bool(r["answer"][b] == y[b])
            self.run_correct.append(float(right))
            first = r["first"][b]
            ti = r["t_in"][b]
            J = np.nonzero(first >= 0)[0]
            # ---- rule 1 in the feature layer (coin: floor, boosted after a right answer) ----
            if feat and len(J):
                p = s["p_feat"] * (s["boost"] if right else 1.0)
                # black pixels spike at the end-of-picture reset: always "after"
                before = (ti[:, None] <= first[J][None, :] + s["grace"]) & (ti[:, None] < s["steps"])
                old = self.k[:, J]
                cap = self.cap[:, J]
                coin = rng.random(before.shape, dtype=np.float32) < p
                on = before & coin & (old < cap) & (cap > 0)
                if s["budget"]:
                    # "one on, one off": turn off exactly as many as were turned
                    # on, picked at random among the "after" inputs
                    off = np.zeros_like(on)
                    for jj in range(len(J)):
                        cand = np.nonzero(~before[:, jj] & (old[:, jj] > 0))[0]
                        mm = min(int(on[:, jj].sum()), len(cand))
                        if mm:
                            off[rng.choice(cand, mm, replace=False), jj] = True
                else:
                    off = ~before & coin & (old > 0)
                new = old + on.astype(np.int16) - off.astype(np.int16)
                self.flips_feat += int(on.sum() + off.sum())
                self.k[:, J] = new
                self._grow_synapses(J, before, new, cap, on)
            # ---- step 3: rule 1 in layer 2 (inputs = layer-1 spike times) ----
            if feat and self.M:
                f2 = r["first2"][b]
                J2 = np.nonzero(f2 >= 0)[0]
                if len(J2):
                    p = s["p_feat"] * (s["boost"] if right else 1.0)
                    fired1 = (first >= 0)[:, None]
                    before = fired1 & (first[:, None] <= f2[J2][None, :] + s["grace2"])
                    after = fired1 & ~before
                    old = self.k2[:, J2]
                    coin = rng.random(before.shape, dtype=np.float32) < p
                    new = np.clip(old + (before & coin) - (after & coin), 0, U).astype(np.int16)
                    self.k2[:, J2] = new
                    self.fires2[J2] += 1
                    self.committed |= self.fires2 >= s["commit_n"]
            if self.M:
                first_all = np.concatenate([first, np.where(self.committed, r["first2"][b], -1)])
            else:
                first_all = first
            # ---- answer line that fired: push synapses and its no-go drain ----
            if out:
                Jo = np.nonzero(r["first_a"][b] >= 0)[0]
                for c in Jo:
                    ta = r["first_a"][b, c]
                    fa = first_all
                    tag = ((fa >= 0) & (fa <= ta)).astype(np.int16) - ((fa >= 0) & (fa > ta)).astype(np.int16)
                    pa = s["p_ans"] * (s["boost"] if right else 1.0)
                    coin = rng.random(len(tag)) < pa
                    old = self.A[:, c]
                    new = np.clip(old + tag * coin, 0, U).astype(np.int16)
                    self.flips_ans += int(np.abs(new - old).sum())
                    self.A[:, c] = new
                    # no-go: after a WRONG answer (boosted coin), the features that
                    # led to it get more no-go switches; after a right one, fewer (floor)
                    pn = s["p_ng"] * (1.0 if right else s["boost"])
                    helped = tag > 0
                    coin = (rng.random(len(tag)) < pn) & helped
                    old = self.NG[:, c]
                    new = np.clip(old + (coin * (-1 if right else 1)), 0, U).astype(np.int16)
                    self.flips_ng += int(np.abs(new - old).sum())
                    self.NG[:, c] = new
        if feat:
            fired = r["first"] >= 0
            # ---- drain synapses learn balance (Vogels-style) ----
            up = (rng.random(fired.shape) < s["p_bal_up"]) & fired
            down = (rng.random(fired.shape) < self.p_bal_down) & ~fired
            self.m = np.clip(self.m + up.sum(0) - down.sum(0), 0, s["m_cap"]).astype(np.int16)
            # ---- short-term threshold capacitor ----
            self.theta = self.theta * s["th_keep"] ** n + s["th_plus"] * r["count"].sum(0)
            if self.M:
                f2 = r["first2"] >= 0
                up = (rng.random(f2.shape) < s["p_bal_up"]) & f2
                down = (rng.random(f2.shape) < self.p_bal_down2) & ~f2
                self.m2 = np.clip(self.m2 + up.sum(0) - down.sum(0), 0, s["m_cap"]).astype(np.int16)
                self.theta2 = self.theta2 * s["th_keep"] ** n + s["th_plus"] / 20.0 * r["count2"].sum(0)
            self._grow_slow(r)
        self.seen += n
        return r

    # step 2 hooks (do nothing in step 1)
    def _grow_synapses(self, J, before, new, cap, on):
        """Step 2, fast part (right after rule 1). One rule at two scales:
        - a FULL synapse that rule 1 still pushes up gains a switch from the reserve;
        - a neuron whose helpful synapses are (almost) all full gains a new synapse,
          wired to an input that was active (before) when it fired."""
        s, rng = self.s, self.rng
        if not s["grow"]:
            return
        pushed_full = before & (new >= cap) & (cap > 0) & (cap < s["sw_max"])
        pushed_full &= rng.random(pushed_full.shape) < s["p_grow"]
        idx = np.argwhere(pushed_full)
        for i, jj in idx[:self.pool]:
            self.cap[i, J[jj]] += 1
            self.pool -= 1
            self.n_sw_grow += 1
        for jj, j in enumerate(J):
            helpful = before[:, jj] & (cap[:, jj] > 0)
            if helpful.sum() == 0:
                continue
            if (new[helpful, jj] >= cap[helpful, jj]).mean() < s["full_share"]:
                continue
            spare = np.nonzero(before[:, jj] & (self.cap[:, j] == 0))[0]
            if len(spare) == 0 or self.slots_free == 0 or self.pool == 0:
                continue
            i = rng.choice(spare)
            c = min(s["units"], self.pool)
            self.cap[i, j] = c
            self.k[i, j] = 1
            self.pool -= c
            self.slots_free -= 1
            self.age[i, j] = 0
            self.n_syn_grow += 1

    def _grow_slow(self, r):
        """Step 2, slow part (every struct_every pictures): idle parts go back to
        the reserve on a slow coin (after a grace period), and a full, busy group
        gains a neuron from the reserve."""
        s, rng = self.s, self.rng
        N, G = s["n_feat"], s["groups"]
        tau = 50.0 * N / (s["k_win"] * G)
        n = len(r["count"])
        self.rate = self.rate * (1 - 1 / tau) ** n + (r["count"] > 0).sum(0) / tau
        if not s["grow"] or self.seen + n < self.next_struct:
            return
        self.next_struct += s["struct_every"]
        self.age += 1
        self.n_age += 1
        conn = self.cap > 0
        old = (self.age > s["grace_new"]) & conn
        # idle switches: a synapse with 2+ switches that are off releases one
        idle_sw = old & (self.k <= self.cap - 2) & (self.cap > 1) & (rng.random(conn.shape) < s["p_idle"])
        self.cap[idle_sw] -= 1
        self.pool += int(idle_sw.sum())
        self.n_sw_release += int(idle_sw.sum())
        # idle synapse: nothing on -> released (switches and slot go to the reserve)
        idle_syn = old & (self.k == 0) & (rng.random(conn.shape) < s["p_idle"])
        self.pool += int(self.cap[idle_syn].sum())
        self.cap[idle_syn] = 0
        self.slots_free += int(idle_syn.sum())
        self.n_syn_release += int(idle_syn.sum())
        # idle neurons: fire far less than their fair share -> reserve
        fair = s["k_win"] * G / max(int(self.active.sum()), 1)
        idle_n = self.active & (self.n_age > s["grace_new"]) & (self.rate < 0.1 * fair) & (rng.random(N) < s["p_idle"])
        self.active[idle_n] = False
        self.n_neu_release += int(idle_n.sum())
        # full, busy group: no idle members and the busiest average -> gains a reserve neuron
        res = np.nonzero(~self.active)[0]
        if len(res):
            score = np.full(G, -1.0)
            for g in range(G):
                mem = self.active & (self.gid == g)
                if mem.any() and (self.rate[mem] >= 0.3 * fair).mean() >= 0.8:
                    score[g] = self.rate[mem].mean()
            if score.max() > 0:
                g = int(score.argmax())
                j = rng.choice(res)
                self.gid[j] = g
                self.active[j] = True
                self.n_age[j] = 0
                self.k[:, j] = np.minimum(rng.integers(0, s["init_max"] + 1, 784), self.cap[:, j]).astype(np.int16)
                mem = self.active & (self.gid == g)
                self.m[j] = int(np.median(self.m[mem]))
                self.theta[j] = 0.0
                self.rate[j] = fair
                self.A[j, :] = s["ans_init"]
                self.NG[j, :] = s["ng_init"]
                self.n_neu_grow += 1

    def report(self):
        fired = None
        conn = self.cap > 0
        out = dict(synapses_connected=float(conn.mean()),
                   switches_per_synapse=float(self.cap[conn].mean()) if conn.any() else 0.0,
                   pool=self.pool, active_neurons=int(self.active.sum()),
                   sw_grow=self.n_sw_grow, sw_release=self.n_sw_release,
                   syn_grow=self.n_syn_grow, syn_release=self.n_syn_release,
                   neu_grow=self.n_neu_grow, neu_release=self.n_neu_release,
                   drain_switches=[float(np.percentile(self.m, q)) for q in (10, 50, 90)],
                   nogo_switches_mean=float(self.NG.mean()), flips_nogo=self.flips_ng / self.NG.size)
        print(f"      drain (balance) switches per neuron (10/50/90%): "
              f"{', '.join(f'{v:.0f}' for v in out['drain_switches'])}; "
              f"no-go switches (average): {out['nogo_switches_mean']:.1f}", flush=True)
        if self.M:
            out.update(layer2=self.M, committed=int(self.committed.sum()))
            print(f"      layer 2: {self.M} neurons, {int(self.committed.sum())} committed "
                  f"(fired {self.s['commit_n']}+ times)", flush=True)
        if self.s["grow"]:
            print(f"      placed neurons {out['active_neurons']} of {self.s['n_feat']}; synapses connected "
                  f"{100 * out['synapses_connected']:.1f}%; switches per synapse {out['switches_per_synapse']:.1f} "
                  f"(range 1-100); reserve switches {self.pool:,}")
            print(f"      grown / released: switches {self.n_sw_grow:,} / {self.n_sw_release:,}; "
                  f"synapses {self.n_syn_grow:,} / {self.n_syn_release:,}; neurons {self.n_neu_grow} / "
                  f"{self.n_neu_release}", flush=True)
        return out

    def measure(self, x, y=None, batch=500):
        counts, answers = [], []
        for i in range(0, len(x), batch):
            r = self.run(x[i:i + batch])
            counts.append(r["count"])
            answers.append(r["answer"])
        return np.concatenate(counts), np.concatenate(answers)
