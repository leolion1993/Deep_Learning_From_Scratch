# stack_d.py
#
# The parts of "Stack D", leo's simplified brain-like chip (2026-12-11).
# Nothing runs on its own: run_stage1.py imports this file and uses it.
#
# THE CHIP IN ONE PARAGRAPH
#   Neuron  = a capacitor that fills up, leaks a little every time step, and
#             FIRES A SPIKE when it reaches its threshold, then empties.
#   Synapse = 26 identical on/off switches. When the input line spikes, each
#             switch that is ON drips one packet of charge into the capacitor.
#             Strength = how many switches are on (0 to 26).
#   Drain neuron = the same kind of neuron, but its packets EMPTY capacitors
#             instead of filling them, and its synapses never learn. One per
#             layer: it listens to every neuron of the layer and, as soon as
#             one fires, drains all of them. First to fire wins ("winner
#             takes all"), the rest are pushed back down for this picture.
#
# HOW A PICTURE GOES IN ("brighter = earlier")
#   Every pixel's line spikes EXACTLY ONCE per picture. A white pixel spikes
#   at step 0, a grey one halfway, and a black one at the very end, at the
#   moment the capacitors are being emptied for the next picture (so a black
#   pixel never adds charge, but its line still spikes "late").
#
# HOW THE FEATURE LAYER LEARNS (leo's rule 1, switch STDP)
#   Nothing changes unless the neuron fires. When it fires:
#     every input that spiked BEFORE (or at) its spike -> one switch ON
#     every input that spiked AFTER it                  -> one switch OFF
#   Each of those is a coin flip (chance p_on / p_off), so only a few
#   switches actually move each time. That coin is the learning rate.
#
# HOMEOSTASIS
#   Each neuron's threshold rises a little every time it fires and slowly
#   leaks back down. Busy neurons calm down, quiet ones get their turn.
#
# HOW THE ANSWER LINES LEARN (dopamine, last layer only)
#   10 answer lines; each has `out_per_class` output neurons (standard
#   neurons, synapses of 26 switches from every feature neuron) and the
#   output layer has its own drain neuron. The answer = the line whose
#   neurons fired most.
#   Tag: when an output neuron fires, each synapse from a feature neuron
#     that fired before (or at) that moment gets tag +1, one that fired
#     after gets -1, a silent one gets 0. (A tiny leaky capacitor per synapse.)
#   Dopamine wire (one wire for the whole layer):
#     D = (1 if the answer was right else 0) - running average of rightness
#   A tagged synapse flips one switch in the direction of D x tag, with a
#   coin chance proportional to |D|.
#
# numpy reminders: a @ b = matrix multiply, a.T = flip on its side,
#   a.sum(0) = add down the columns, (a > 0) = a table of True/False.

import os
import time
import numpy as np


# ---------------------------------------------------------------------------
# 1. The digit pictures
# ---------------------------------------------------------------------------

def load_mnist():
    """(train pictures, train answers, test pictures, test answers).
    Pictures are rows of 784 numbers from 0.0 (black) to 1.0 (white)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "data", "mnist.npz")
    if not os.path.exists(path):
        raise SystemExit("No digit pictures yet. Run:  python get_mnist.py")
    d = np.load(path)
    x_train = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    x_test = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    return x_train, d["y_train"].astype(np.int64), x_test, d["y_test"].astype(np.int64)


# ---------------------------------------------------------------------------
# 2. All the settings in one place
# ---------------------------------------------------------------------------

def default_settings():
    return dict(
        n_feat=400,          # feature neurons
        steps=4,             # time slots per picture (pixel brightness -> spike time)
        input_mode="latency",  # "latency": each pixel spikes once, brighter = earlier.
                             # "rate": brighter = more spikes (up to max_rate per step)
        max_rate=0.5,        # "rate" mode: spikes per step for a white pixel
        fire_at_end=False,   # test: feature neurons may only fire in the LAST time
                             # slot (winner = most charge, not first in time)
        units=26,            # switches per synapse
        leak=0.95,           # capacitor keeps 95% of its charge each step
        init_max=13,         # starting switch counts: random 0..13
        # --- feature layer ---
        th0=300.0,           # base threshold, in packets
        th_per_switch=0.0,   # test: every switch that is on raises its neuron's
                             # threshold by this many packets (big templates
                             # must collect more charge before they fire)
        homeo="leak",        # "leak": the rise leaks back to zero. "target": steady
                             # fall instead, so thresholds can go below th0
        th_plus=20.0,        # homeostasis: threshold rise per spike
        th_tau=20,           # homeostasis: the rise leaks away over th_tau x n_feat
                             # pictures (so each neuron gets ~th_tau wins per leak time)
        drain=1e5,           # drain neuron strength (packets drained). Big = strict winner-take-all
        drain_after=1,       # drain neuron fires after this many feature spikes
        p_on=0.3,            # coin chance: input before the spike -> switch on
        p_off=0.3,           # coin chance: input after the spike  -> switch off
        balance=True,        # extra: "switch budget". Each time a neuron learns,
                             # it turns off exactly as many switches as it turned
                             # on, so its total number of on-switches never changes.
        adapt_coin=False,    # leo's adaptive coin: a synapse that just flipped
        adapt_floor=0.1,     # ...has its chance cut to this share
        adapt_tau=20,        # ...recovering over ~this many of its neuron's learning events
        grace=0,             # wider "before": inputs arriving up to this many steps
                             # AFTER the spike still count as helping (a slower-
                             # leaking tag), so grey edge pixels aren't switched off
        learn_window=None,   # None: "before" means any time earlier in the picture.
                             # A number = only inputs this many steps before count
                             # (earlier ones are left alone).
        # --- answer lines ---
        out_per_class=1,     # output neurons per answer line
        th_out=5.0,          # output base threshold, packets
        out_init=13,         # starting switch count of every output synapse
        th_out_plus=0.0,     # homeostasis on outputs (0 = off)
        drain_out=1e5,       # output drain neuron strength
        p_dopa=0.3,          # coin chance per tagged synapse, x |dopamine|
        dopa_mode="push",    # "push": dopamine sets direction and chance of output flips.
                             # "gate" (leo's idea): output synapses follow rule 1, and
                             # dopamine only sets the coin chance (2 x max(D, 0))
        gate_features=False, # "gate" for the feature layer too (chip-wide dopamine)
        avg_scale=0.5,       # D = right - avg_scale x (usual rightness). 1.0 = leo's rule as
                             # first written; 0.5 works better (see RESULTS.md)
        avg_tau=200,         # pictures: how slowly the "usual rightness" capacitor follows
        batch=16,            # pictures simulated side by side (see README)
        seed=0,
    )


# ---------------------------------------------------------------------------
# 3. The network
# ---------------------------------------------------------------------------

class StackD:

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        np.random.seed(s["seed"])            # for the tie-breaking noise in _cross
        N, U = s["n_feat"], s["units"]
        self.k = rng.integers(0, s["init_max"] + 1, (784, N)).astype(np.int16)   # switches on
        self.theta = np.zeros(N, np.float32)                                    # homeostasis rise
        n_out = 10 * s["out_per_class"]
        self.ko = np.full((N, n_out), s["out_init"], np.int16)
        self.theta_o = np.zeros(n_out, np.float32)
        self.avg = 0.1                       # "usual rightness" capacitor (starts at chance)
        self.flips_feat = 0                  # switch flips so far
        self.flips_out = 0
        self.events = np.zeros(N, np.int64)              # learning events per neuron
        self.last_flip = np.full((784, N), -10**6, np.int64)
        self.last_dir = np.zeros((784, N), np.int8)
        self.backflips = 0
        self.seen = 0
        self.run_correct = []                # right/wrong during training

    # -- input ---------------------------------------------------------------

    def spike_times(self, x):
        """Brighter = earlier. White -> step 0, black -> step `steps` (the
        end-of-picture moment, when no charge gets in any more)."""
        T = self.s["steps"]
        return np.minimum(np.floor((1.0 - x) * T), T).astype(np.int16)

    # -- one batch of pictures through the chip ------------------------------

    def run(self, x):
        s = self.s
        T, N = s["steps"], s["n_feat"]
        n = len(x)
        t_in = self.spike_times(x)
        W = self.k.astype(np.float32)
        Wo = self.ko.astype(np.float32)
        th = s["th0"] + self.theta + s["th_per_switch"] * self.k.sum(0)
        tho = s["th_out"] + self.theta_o
        n_out = Wo.shape[1]

        v = np.zeros((n, N), np.float32)
        vo = np.zeros((n, n_out), np.float32)
        first = np.full((n, N), -1, np.int16)            # first spike step, -1 = silent
        first_o = np.full((n, n_out), -1, np.int16)
        count = np.zeros((n, N), np.float32)
        count_o = np.zeros((n, n_out), np.float32)
        charge_o = np.zeros((n, n_out), np.float32)
        d_left = np.full((n, 1), s["drain_after"], np.float32)  # spikes until the drain fires
        d_fire = np.zeros((n, 1), np.float32)
        do_left = np.ones((n, 1), np.float32)
        do_fire = np.zeros((n, 1), np.float32)
        peak = np.zeros((n, N), np.float32)               # highest fill / threshold reached

        if s["input_mode"] == "rate":
            # Brighter = MORE OFTEN: each line is a tiny integrate-and-fire
            # encoder that fills at a speed set by its brightness. For rule 1
            # we only need when each line FIRST spiked; lines that never spiked
            # get the end-of-picture spike, like black pixels in "latency" mode.
            phase = self.rng.random(x.shape, dtype=np.float32)
            rate = x * s["max_rate"]
            t_in = np.full(x.shape, T, np.int16)
        for t in range(T):
            if s["input_mode"] == "rate":
                phase += rate
                pre = (phase >= 1.0).astype(np.float32)
                phase -= pre
                t_in[(pre > 0) & (t_in == T)] = t
            else:
                pre = (t_in == t).astype(np.float32)      # input lines spiking now
            I = pre @ W - d_fire * s["drain"]              # charge in, minus drain
            v = s["leak"] * v + I
            np.maximum(peak, v / th, out=peak)
            if s["fire_at_end"] and t < T - 1:
                spk = np.zeros_like(v, dtype=bool)         # comparator only looks at the end
            else:
                spk = self._cross(v, th, d_left)         # who fires (see _cross)
            v[spk] = 0.0                                   # fired -> empty
            first[spk & (first < 0)] = t
            spk = spk.astype(np.float32)
            count += spk
            # Drain neuron: counts feature spikes; once it has `drain_after`
            # it fires and drains every feature neuron, then empties.
            d_left -= spk.sum(1, keepdims=True)
            d_fire = (d_left <= 0).astype(np.float32)
            d_left = np.where(d_left <= 0, s["drain_after"], d_left)
            # Output layer, same step (feature spikes arrive at once).
            Io = spk @ Wo - do_fire * s["drain_out"]
            vo = s["leak"] * vo + Io
            charge_o += np.maximum(Io, 0)
            so = self._cross(vo, tho, do_left)
            vo[so] = 0.0
            first_o[so & (first_o < 0)] = t
            so = so.astype(np.float32)
            count_o += so
            do_fire = (so.sum(1, keepdims=True) > 0).astype(np.float32)

        P = s["out_per_class"]
        score = (count_o + 1e-6 * charge_o).reshape(n, 10, P).sum(2)
        return dict(t_in=t_in, first=first, count=count, first_o=first_o, peak=peak,
                    count_o=count_o, answer=score.argmax(1))

    def _coin_mult(self, J):
        """Adaptive coin (leo, 2026-12-11): a synapse that flipped recently has
        a lower flip chance, which recovers slowly. Its memory is a tiny
        leaky capacitor; we store when it last flipped, counted in its own
        neuron's learning events. Returns the chance multiplier for the
        synapses of neurons J."""
        s = self.s
        self.events[J] += 1
        if not s["adapt_coin"]:
            return np.ones((784, len(J)), np.float32)
        age = (self.events[J][None, :] - self.last_flip[:, J]).astype(np.float32)
        return 1.0 - (1.0 - s["adapt_floor"]) * np.exp(-age / s["adapt_tau"])

    def _record_flips(self, J, d):
        """Remember when each synapse flipped and count flip-flops (a flip
        in the opposite direction to that synapse's previous flip)."""
        moved = d != 0
        sign = np.sign(d).astype(np.int8)
        prev = self.last_dir[:, J]
        self.backflips += int((moved & (prev != 0) & (prev != sign)).sum())
        self.last_dir[:, J] = np.where(moved, sign, prev)
        lf = self.last_flip[:, J]
        self.last_flip[:, J] = np.where(moved, self.events[J][None, :], lf)

    @staticmethod
    def _cross(v, th, left):
        """Which neurons fire this step. On the real chip time is smooth: the
        neuron that is MOST over its threshold got there first, and the drain
        neuron reacts at once. So if more neurons cross in one step than the
        drain neuron allows (`left`), only the most-over ones fire."""
        over = v / th
        cand = over >= 1.0
        many = cand.sum(1, keepdims=True) > left
        if not many.any():
            return cand
        # Exact ties (e.g. two neurons with identical switch counts) are
        # broken at random, like electrical noise would on a real chip.
        over = over + 1e-4 * np.random.random(over.shape)
        rank = np.argsort(np.argsort(-np.where(cand, over, -np.inf), axis=1), axis=1)
        return cand & np.where(many, rank < left, True)

    # -- learning ----------------------------------------------------------------

    def learn(self, x, y, feat=True, out=True):
        s = self.s
        r = self.run(x)
        rng = self.rng
        n = len(x)
        U = s["units"]
        P = s["out_per_class"]
        for b in range(n):
            # ---- the dopamine wire for this picture ----
            right = float(r["answer"][b] == y[b])
            self.run_correct.append(right)
            D = right - s["avg_scale"] * self.avg
            self.avg += (right - self.avg) / s["avg_tau"]
            # In "gate" mode the dopamine only sets the coin chance:
            # better than usual -> bigger chance, worse -> zero.
            gate = 2.0 * max(D, 0.0)
            # ---- rule 1: switch STDP in the feature layer ----
            if feat:
                J = np.nonzero(r["first"][b] >= 0)[0]          # neurons that fired
                if len(J):
                    tf = r["first"][b, J][None, :]              # their spike steps
                    ti = r["t_in"][b][:, None]                  # input spike steps
                    before = (ti <= tf + s["grace"]) & (ti < s["steps"])   # black pixels = always after
                    if s["learn_window"] is not None:
                        up = before & (ti > tf - s["learn_window"])
                    else:
                        up = before
                    down = ~before
                    old = self.k[:, J]
                    mult = self._coin_mult(J)                  # 1.0 unless adaptive coin
                    if s["gate_features"]:
                        mult = mult * gate
                    coin = rng.random(up.shape, dtype=np.float32)
                    on = up & (coin < s["p_on"] * mult) & (old < U)
                    if s["balance"]:
                        # Switch budget: turn OFF exactly as many switches as
                        # were turned on, picked at random among the "after" ones
                        # (with the adaptive coin, recently flipped ones are
                        # picked less often).
                        off = np.zeros_like(on)
                        for jj in range(len(J)):
                            cand = np.nonzero(down[:, jj] & (old[:, jj] > 0))[0]
                            m = min(int(on[:, jj].sum()), len(cand))
                            if m:
                                w = mult[cand, jj].astype(np.float64)
                                pick = rng.choice(cand, m, replace=False, p=w / w.sum())
                                off[pick, jj] = True
                    else:
                        off = down & (coin < s["p_off"] * mult)
                    step = on.astype(np.int16) - off.astype(np.int16)
                    new = np.clip(old + step, 0, U)
                    self._record_flips(J, new - old)
                    self.flips_feat += int(np.abs(new - old).sum())
                    self.k[:, J] = new
            # ---- dopamine in the output layer ----
            if out:
                Jo = np.nonzero(r["first_o"][b] >= 0)[0]
                if len(Jo) and D != 0:
                    fi = r["first"][b][:, None]                   # feature spike steps
                    to = r["first_o"][b, Jo][None, :]
                    tag = ((fi >= 0) & (fi <= to)).astype(np.int16) - ((fi >= 0) & (fi > to)).astype(np.int16)
                    if s["dopa_mode"] == "push":
                        # dopamine sets the direction AND the chance
                        coin = rng.random(tag.shape, dtype=np.float32) < s["p_dopa"] * abs(D)
                        step = (tag * coin * int(np.sign(D))).astype(np.int16)
                    else:
                        # "gate": direction from rule 1 (the tag), chance from dopamine
                        coin = rng.random(tag.shape, dtype=np.float32) < s["p_dopa"] * gate
                        step = (tag * coin).astype(np.int16)
                    old = self.ko[:, Jo]
                    new = np.clip(old + step, 0, U)
                    self.flips_out += int(np.abs(new - old).sum())
                    self.ko[:, Jo] = new
        # ---- homeostasis (thresholds rise on spikes, leak back) ----
        if feat:
            if s["homeo"] == "target":
                # Rise per spike, and a steady fall of th_plus / n_feat per
                # picture: it settles where each neuron fires for 1 in n_feat
                # pictures, and a quiet neuron's threshold keeps falling until it fires.
                self.theta += s["th_plus"] * (r["count"].sum(0) - n / s["n_feat"])
            else:
                self.theta = self.theta * (1 - 1 / (s["th_tau"] * s["n_feat"])) ** n + s["th_plus"] * r["count"].sum(0)
        if out and s["th_out_plus"]:
            self.theta_o = self.theta_o * (1 - 1 / (s["th_tau"] * s["n_feat"])) ** n + s["th_out_plus"] * r["count_o"].sum(0)
        self.seen += n
        return r

    # -- measuring -----------------------------------------------------------------

    def measure(self, x, y=None, batch=500):
        """Run pictures with learning off. Returns feature spike counts and answers."""
        counts, answers = [], []
        for i in range(0, len(x), batch):
            r = self.run(x[i:i + batch])
            counts.append(r["count"])
            answers.append(r["answer"])
        return np.concatenate(counts), np.concatenate(answers)


# ---------------------------------------------------------------------------
# 4. Ways to read the answer
# ---------------------------------------------------------------------------

def posthoc_labels(counts, y):
    """Diehl & Cook style: give each feature neuron the digit it fired for most
    (on average). Not a chip mechanism: a computer does this after training."""
    avg = np.zeros((10, counts.shape[1]))
    for c in range(10):
        avg[c] = counts[y == c].mean(0)
    return avg.argmax(0), avg.max(0) > 0


def posthoc_predict(counts, labels, alive):
    score = np.zeros((len(counts), 10))
    for c in range(10):
        m = (labels == c) & alive
        if m.any():
            score[:, c] = counts[:, m].mean(1)
    return score.argmax(1)


def linear_readout(c_train, y_train, c_test):
    """Best a perfect DIGITAL readout could do with these features
    (least squares, a reference only)."""
    A = np.hstack([c_train, np.ones((len(c_train), 1))])
    Y = np.eye(10)[y_train]
    lam = 1e-3 * len(A)
    Wl = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
    return (np.hstack([c_test, np.ones((len(c_test), 1))]) @ Wl).argmax(1)


# ---------------------------------------------------------------------------
# 5. One whole experiment
# ---------------------------------------------------------------------------

def experiment(name, s, passes, data, out_passes=1, log_every=20000, n_label=10000, cls=None):
    """Train: `passes` passes with both layers learning, then `out_passes`
    extra passes where only the answer lines learn (features frozen)."""
    x_tr, y_tr, x_te, y_te = data
    print(f"\n=== {name} ===", flush=True)
    net = (cls or StackD)(s)
    B = s["batch"]
    t0 = time.time()
    rng = np.random.default_rng(s["seed"] + 1)
    plan = [(True, True)] * passes + [(False, True)] * out_passes
    for p, (feat, out) in enumerate(plan):
        order = rng.permutation(len(x_tr))
        start_seen = net.seen
        for i in range(0, len(order), B):
            idx = order[i:i + B]
            net.learn(x_tr[idx], y_tr[idx], feat=feat, out=out)
            if (net.seen - start_seen) % log_every < B:
                recent = np.mean(net.run_correct[-2000:])
                print(f"    pass {p + 1}{'' if feat else ' (answer lines only)'}: "
                      f"{net.seen - start_seen:6d} pictures, dopamine answer right on last 2000: "
                      f"{100 * recent:5.1f}%  ({time.time() - t0:.0f} s)", flush=True)
    # ---- test, learning off ----
    c_tr, _ = net.measure(x_tr[:n_label])
    c_te, ans = net.measure(x_te)
    acc_dopa = float((ans == y_te).mean())
    labels, alive = posthoc_labels(c_tr, y_tr[:n_label])
    acc_post = float((posthoc_predict(c_te, labels, alive) == y_te).mean())
    acc_lin = float((linear_readout(c_tr, y_tr[:n_label], c_te) == y_te).mean())
    N = net.s["n_feat"] if hasattr(net, "s") else s["n_feat"]
    seen_feat = passes * len(x_tr)
    res = dict(
        name=name, n_feat=N,
        acc_dopa=acc_dopa, acc_post=acc_post, acc_lin=acc_lin,
        feat_spikes=float(c_te.sum(1).mean()),
        feat_active=float((c_te > 0).mean()),
        silent_pics=float((c_te.sum(1) == 0).mean()),
        dead=int((c_tr.sum(0) == 0).sum()),
        flips_feat=net.flips_feat / (784 * N),
        n_feat_actual=int(N),
        flips_out=net.flips_out / net.ko.size,
        backflip=net.backflips / max(net.flips_feat, 1),
        sw_on=float(net.k.mean()),
        sw_end=float(((net.k == 0) | (net.k == s["units"])).mean()),
        secs=time.time() - t0,
    )
    print(f"    RESULT ({res['secs']:.0f} s):")
    print(f"      dopamine answer lines (all on chip): {100 * acc_dopa:.2f}%")
    print(f"      post-hoc labels (computer reads features): {100 * acc_post:.2f}%")
    print(f"      perfect digital readout of the same features: {100 * acc_lin:.2f}%")
    print(f"      feature spikes per picture: {res['feat_spikes']:.2f} "
          f"({100 * res['feat_active']:.2f}% of feature neurons fire); "
          f"pictures with no feature spike: {100 * res['silent_pics']:.1f}%; "
          f"feature neurons that never fired: {res['dead']} of {N}")
    print(f"      switch flips per synapse: feature layer {res['flips_feat']:.1f} "
          f"(over {seen_feat:,} pictures), answer lines {res['flips_out']:.1f}; "
          f"flip-flops (feature flips that undo that synapse's last flip): {100 * res['backflip']:.0f}%")
    print(f"      feature switches on (average of 26): {res['sw_on']:.1f}; "
          f"synapses sitting at 0 or 26: {100 * res['sw_end']:.0f}%", flush=True)
    if hasattr(net, "report"):
        res.update(net.report())
    return net, res
