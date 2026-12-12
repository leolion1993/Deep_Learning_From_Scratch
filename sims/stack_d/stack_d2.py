# stack_d2.py
#
# "Stack D v2" (stage 2): leo's chip from stack_d.py, plus rules 2 and 3.
#
# UNCHANGED from stage 1: capacitor neurons, "brighter = earlier" input,
#   one drain neuron per layer (first to fire wins), rule 1 (switch timing
#   with a coin flip), adaptive thresholds, 10 answer neurons.
#
# CHANGED
#   1. Dopamine only sets the coin chance, for the WHOLE chip: right answer
#      -> bigger chance, wrong -> zero. It never pushes a switch itself.
#   2. Floating switch budget per neuron: each neuron has a target number of
#      ON switches. Rule 1 turns switches off just enough to stay on budget.
#      Rule 3 moves the budget: a neuron that wins too often gets a smaller
#      budget, one that rarely wins gets a bigger one.
#   3. Wider "before" window: inputs that arrive up to `grace` steps after
#      the spike still count as helping (so faded edges aren't switched off).
#   4. Switches per synapse float between 20 and 30 (start 26), with ONE
#      fixed total for the whole chip: a synapse that sits all-on takes a
#      switch from the shared pool; one that sits at zero gives one back.
#
# NEW (rule 2, use it or lose it)
#   5. Pruning: a synapse that has had zero switches on for long enough is
#      disconnected. Its switches go back to the pool and its slot is freed.
#   6. Rerouting: free slots go (on a coin flip) to neurons that ALMOST won
#      ("near misses"), wired to an input that was active during those near
#      misses (the closest few losers of each picture).
#   7. Recycling: a neuron that hasn't won for a long time is reset with a few
#      random switches and a low threshold, so it gets a fresh start.
#
# Two dials: dopamine gates "learning WHAT" (switch flips by rule 1 and
# rerouting). "Staying healthy" (thresholds, budgets, the 20-30 switch
# float, pruning, recycling) always runs.
# Rule 1 acts after every picture. The structural rules (2, 3 and the
# switch float) act every `struct_every` pictures.

import numpy as np
import stack_d as sd


def default_settings():
    s = sd.default_settings()
    s.update(
        dopa_mode="push",        # 1. "gate" = dopamine only sets the coin (leo's v2 idea);
                                 #    "push" = stage 1 way (direction + chance, answer lines only)
        gate_features=False,     #    True = dopamine sets the coin for the feature layer too
        grace=2,                 # 3. wider "before" window (steps)
        balance=True,            # rule 1 keeps each neuron on its budget
        # --- 2. floating budget (rule 3) ---
        float_budget=True,
        budget_gain=0.01,        # budget moves by up to 1% per check
        budget_min=26 * 10,      # never fewer than 10 synapses' worth of on-switches
        budget_max=26 * 300,
        max_extra_off=8,         # most extra switches turned off in one learning event
        # --- 4. switches per synapse float in a fixed chip-wide pool ---
        float_switches=True,
        sw_min=20, sw_max=30,
        p_switch_move=0.1,       # coin chance a qualifying synapse moves a switch per check
        # --- 5. pruning ---
        prune=True,
        prune_after=5,           # checks in a row at zero switches -> disconnect
        # --- 6. rerouting ---
        reroute=True,
        p_reroute=0.5,           # coin chance per free slot per check (x dopamine)
        near_miss=0.9,           # lost, but got this close to the winner's fill = near miss
        near_top=5,              # count at most the 5 closest losers per picture
        new_on=6,                # a new synapse starts with this many switches on
        # --- 7. recycling ---
        recycle=True,
        recycle_after=20,        # no win for recycle_after x n_feat pictures -> reset
        struct_every=1000,       # pictures between structural checks
        init_conn=1.0,           # share of input slots wired at power-on
    )
    return s


class StackD2(sd.StackD):

    def __init__(self, s):
        super().__init__(s)
        N = s["n_feat"]
        rng = self.rng
        self.cap = np.full((784, N), s["units"], np.int16)           # switches per synapse
        if s["init_conn"] < 1:
            off = rng.random((784, N)) >= s["init_conn"]
            self.cap[off] = 0
            self.k[off] = 0
        self.total_switches = int(self.cap.sum())                    # fixed for the chip
        self.pool = 0                                                # spare switches
        self.slots = int((self.cap > 0).sum())                       # fixed number of synapses
        self.budget = self.k.sum(0).astype(np.float64)               # target on-switches per neuron
        self.zero_age = np.zeros((784, N), np.int16)
        self.rate = np.full(N, 1.0 / N)                              # leaky win rate
        self.last_win = np.zeros(N, np.int64)
        self.nm_count = np.zeros(N, np.float32)
        self.nm_in = np.zeros((784, N), np.float32)
        self.gate_sum, self.gate_n = 0.0, 0
        self.n_pruned = self.n_rerouted = self.n_recycled = self.n_sw_moves = 0
        self.next_struct = s["struct_every"]

    # -- learning ---------------------------------------------------------------

    def learn(self, x, y, feat=True, out=True):
        s = self.s
        r = self.run(x)
        rng = self.rng
        n = len(x)
        U = s["units"]
        for b in range(n):
            right = float(r["answer"][b] == y[b])
            self.run_correct.append(right)
            D = right - s["avg_scale"] * self.avg
            self.avg += (right - self.avg) / s["avg_tau"]
            gate = 2.0 * max(D, 0.0)
            self.gate_sum += gate
            self.gate_n += 1
            first = r["first"][b]
            J = np.nonzero(first >= 0)[0]
            if feat and len(J):
                self.last_win[J] = self.seen + b
                self._rule1(J, first[J], r["t_in"][b], gate if s["gate_features"] else 1.0)
                # near misses: neurons that got close but lost this picture
                pk = r["peak"][b]
                lost = (first < 0) & (pk >= s["near_miss"] * pk[J].max())
                if lost.any():
                    L = np.nonzero(lost)[0]
                    if len(L) > s["near_top"]:
                        L = L[np.argsort(-pk[L])[:s["near_top"]]]
                    self.nm_count[L] += 1
                    helped = ((r["t_in"][b] <= first[J].min() + s["grace"]) & (r["t_in"][b] < s["steps"])).astype(np.float32)
                    self.nm_in[:, L] += helped[:, None]
            if out:
                Jo = np.nonzero(r["first_o"][b] >= 0)[0]
                if len(Jo) and D != 0:
                    fi = first[:, None]
                    to = r["first_o"][b, Jo][None, :]
                    tag = ((fi >= 0) & (fi <= to)).astype(np.int16) - ((fi >= 0) & (fi > to)).astype(np.int16)
                    if s["dopa_mode"] == "push":     # stage 1 way: dopamine sets the direction too
                        coin = rng.random(tag.shape, dtype=np.float32) < s["p_dopa"] * abs(D)
                        step = (tag * coin * int(np.sign(D))).astype(np.int16)
                    else:                            # v2: dopamine only sets the coin
                        coin = rng.random(tag.shape, dtype=np.float32) < s["p_dopa"] * gate
                        step = (tag * coin).astype(np.int16)
                    old = self.ko[:, Jo]
                    new = np.clip(old + step, 0, U)
                    self.flips_out += int(np.abs(new - old).sum())
                    self.ko[:, Jo] = new
        if feat:
            decay = (1 - 1 / (s["th_tau"] * s["n_feat"])) ** n
            self.theta = self.theta * decay + s["th_plus"] * r["count"].sum(0)
            tau = s["th_tau"] * s["n_feat"]
            self.rate = self.rate * (1 - 1 / tau) ** n + r["count"].sum(0) / tau
        self.seen += n
        if feat and self.seen >= self.next_struct:
            self.next_struct += s["struct_every"]
            self.structure()
        return r

    def _rule1(self, J, tf, ti, gate):
        """Rule 1 for the neurons J that fired, with the coin scaled by dopamine,
        then switches turned off to keep each neuron on its budget."""
        s, rng = self.s, self.rng
        before = (ti[:, None] <= tf[None, :] + s["grace"]) & (ti[:, None] < s["steps"])   # black = always after
        old = self.k[:, J]
        cap = self.cap[:, J]
        mult = self._coin_mult(J)
        coin = rng.random(before.shape, dtype=np.float32)
        on = before & (cap > 0) & (old < cap) & (coin < s["p_on"] * gate * mult)
        off = np.zeros_like(on)
        n_on = on.sum(0)
        K = old.sum(0)
        for jj, j in enumerate(J):
            want = int(round(K[jj] + n_on[jj] - self.budget[j]))       # over budget by this much
            m = max(0, min(want, int(n_on[jj]) + s["max_extra_off"]))
            if m:
                cand = np.nonzero(~before[:, jj] & (old[:, jj] > 0))[0]
                m = min(m, len(cand))
                if m:
                    off[rng.choice(cand, m, replace=False), jj] = True
        new = old + on.astype(np.int16) - off.astype(np.int16)
        self._record_flips(J, new - old)
        self.flips_feat += int(np.abs(new - old).sum())
        self.k[:, J] = new

    # -- rules 2 and 3 (structure), every struct_every pictures ------------------

    def structure(self):
        s, rng = self.s, self.rng
        N = s["n_feat"]
        conn = self.cap > 0
        # 2. floating budget: wins too often -> smaller, rarely -> bigger
        if s["float_budget"]:
            err = np.clip(-np.log(self.rate * N + 1e-3), -1.0, 1.0)    # + = wins too rarely
            self.budget *= 1.0 + s["budget_gain"] * err
            np.clip(self.budget, s["budget_min"], s["budget_max"], out=self.budget)
        # 4. switches per synapse float 20..30 from one chip-wide pool
        if s["float_switches"]:
            shed = conn & (self.k == 0) & (self.cap > s["sw_min"])
            shed &= rng.random(shed.shape) < s["p_switch_move"]
            self.cap[shed] -= 1
            self.pool += int(shed.sum())
            grow = conn & (self.k == self.cap) & (self.cap < s["sw_max"])
            grow &= rng.random(grow.shape) < s["p_switch_move"]
            idx = np.flatnonzero(grow)
            if len(idx) > self.pool:
                idx = rng.choice(idx, self.pool, replace=False)
            self.cap.flat[idx] += 1
            self.pool -= len(idx)
            self.n_sw_moves += int(shed.sum()) + len(idx)
        # 5. pruning: zero switches on for prune_after checks in a row
        if s["prune"]:
            zero = conn & (self.k == 0)
            self.zero_age = np.where(zero, self.zero_age + 1, 0).astype(np.int16)
            cut = self.zero_age >= s["prune_after"]
            if cut.any():
                self.pool += int(self.cap[cut].sum())
                self.cap[cut] = 0
                self.zero_age[cut] = 0
                self.n_pruned += int(cut.sum())
        # 6. rerouting: free slots -> near-miss neurons, to inputs active in their near misses
        if s["reroute"]:
            free = self.slots - int((self.cap > 0).sum())
            g = self.gate_sum / max(self.gate_n, 1)
            n_new = int(rng.binomial(free, min(1.0, s["p_reroute"] * g))) if free > 0 else 0
            n_new = min(n_new, self.pool // s["sw_min"], 4 * N)
            if n_new and self.nm_count.sum() > 0:
                p = self.nm_count / self.nm_count.sum()
                for j in rng.choice(N, n_new, p=p):
                    score = np.where(self.cap[:, j] == 0, self.nm_in[:, j], 0.0)
                    if score.max() <= 0:
                        continue
                    i = int(score.argmax())
                    c = min(s["units"], self.pool)
                    if c < s["sw_min"]:
                        break
                    self.cap[i, j] = c
                    self.pool -= c
                    self.k[i, j] = min(s["new_on"], c)
                    self.zero_age[i, j] = 0
                    self.nm_in[i, j] = 0.0
                    self.n_rerouted += 1
            self.nm_count *= 0.5
            self.nm_in *= 0.5
        self.gate_sum, self.gate_n = 0.0, 0
        # 7. recycling: no win for a long time -> fresh start
        if s["recycle"]:
            idle = np.nonzero(self.seen - self.last_win > s["recycle_after"] * N)[0]
            for j in idle:
                c = self.cap[:, j]
                self.k[:, j] = np.minimum(rng.integers(0, s["init_max"] + 1, 784), c).astype(np.int16)
                self.theta[j] = 0.0
                self.budget[j] = float(np.median(self.budget))
                self.rate[j] = 1.0 / N
                self.last_win[j] = self.seen
                self.ko[j, :] = s["out_init"]
                self.n_recycled += 1
        assert int(self.cap.sum()) + self.pool == self.total_switches   # the chip total never changes

    def report(self):
        conn = self.cap > 0
        c = self.cap[conn]
        out = dict(
            synapses_connected=float(conn.mean()),
            switches_per_synapse=float(c.mean()) if len(c) else 0.0,
            switch_hist={int(v): int((c == v).sum()) for v in range(self.s["sw_min"], self.s["sw_max"] + 1)} if len(c) else {},
            pool=self.pool, pruned=self.n_pruned, rerouted=self.n_rerouted,
            recycled=self.n_recycled, switch_moves=self.n_sw_moves,
            budget_spread=[float(np.percentile(self.budget, q)) for q in (10, 50, 90)],
        )
        print(f"      synapses still connected: {100 * out['synapses_connected']:.1f}%; "
              f"switches per connected synapse: {out['switches_per_synapse']:.1f} (20-30); "
              f"spare switches in the pool: {self.pool:,}")
        print(f"      pruned {self.n_pruned:,}, rerouted {self.n_rerouted:,}, "
              f"neurons recycled {self.n_recycled:,}, switch moves {self.n_sw_moves:,}; "
              f"budgets (10/50/90%): {', '.join(f'{v:.0f}' for v in out['budget_spread'])}", flush=True)
        return out
