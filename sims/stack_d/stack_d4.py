# stack_d4.py
#
# Stage 4: leo's "10 million switch chip" (2026-12-12).
#
# What changes from stage 3 (stack_d3.py, step 1):
#   * NO SYNAPSE UNITS. Each neuron owns a pool of `sw_per_neuron` switches. Each
#     switch is hard-wired from one input pixel in the neuron's local PATCH
#     straight into its capacitor. An input can have several switches into the
#     same neuron, so its weight = how many of those switches are on.
#     (Wiring is fixed at the factory: the switches are spread at random over the patch.)
#   * TILES. Neurons come in fixed tiles. All neurons of a tile look at the same
#     patch of the picture, and each tile is one drain group (one winner).
#   * ONE COIN PER NEURON. When a neuron fires, its coin decides whether this
#     firing teaches it. If yes: each input that spiked BEFORE it turns on one
#     more of its switches, and the same number of switches is turned off on
#     inputs that spiked AFTER it ("one on, one off").
#   * The total number of switches on the chip is fixed (10 million by default),
#     so more switches per neuron = fewer neurons.
# Everything else is stage 3 step 1: learned-balance drains, short-term threshold,
# coin floor boosted by the right kind of answer, answer lines with no-go drains.

import numpy as np
import stack_d as sd
import stack_d3 as s3


def default_settings():
    s = s3.default_settings()
    s.update(
        total_switches=10_000_000,
        sw_per_neuron=2500,        # the sweep: switches in each neuron's pool
        patch=17,                  # each tile looks at a 17 x 17 patch (289 pixels)
        tile=100,                  # neurons per tile (= per drain group)
        k_win=1,
        on_share=0.25,             # share of a neuron's switches on at power-on (= its budget)
        p_feat=0.3,                # the neuron's coin: chance a firing teaches it
        # thresholds and drain sizes are given as shares of the budget
        th_share=0.12,             # base threshold = this x budget (packets)
        drain_share=0.004,         # one drain switch = this x budget (packets)
    )
    return s


class StackD4(s3.StackD3):

    def __init__(self, s):
        s = dict(s)
        S = s["sw_per_neuron"]
        N = s["total_switches"] // S
        N -= N % s["tile"]
        s["n_feat"] = N
        s["groups"] = N // s["tile"]
        budget = int(s["on_share"] * S)
        s["th0"] = s["th_share"] * budget
        s["drain_unit"] = s["drain_share"] * budget
        s["budget"] = False                     # stage 3's version is replaced below
        super().__init__(s)
        rng = self.rng
        # wiring: each tile gets a patch centre; each neuron's S switches are
        # spread at random over the pixels of its tile's patch
        G = s["groups"]
        half = s["patch"] // 2
        cap = np.zeros((784, N), np.int32)
        for g in range(G):
            cy, cx = rng.integers(half, 28 - half, 2) if s["patch"] < 28 else (14, 14)
            ys, xs = np.mgrid[max(0, cy - half):min(28, cy + half + 1), max(0, cx - half):min(28, cx + half + 1)]
            pix = (ys * 28 + xs).ravel()
            for j in np.nonzero(self.gid == g)[0]:
                cap[:, j] = np.bincount(rng.choice(pix, S), minlength=784)
        self.cap = cap.astype(np.int16)
        # power-on: on_share of each neuron's switches are on, at random
        self.k = rng.binomial(self.cap, s["on_share"]).astype(np.int16)
        self.budget = self.k.sum(0)
        self.s = s

    def learn(self, x, y, feat=True, out=True):
        # rule 1 for the feature layer is done here (one coin per neuron);
        # everything else (answer lines, no-go, balance, threshold) by stage 3
        s, rng = self.s, self.rng
        if not feat:
            return super().learn(x, y, feat=False, out=out)
        s_feat = s["p_feat"]
        s["p_feat"] = 0.0                       # stage 3's per-synapse rule 1 off
        r = super().learn(x, y, feat=True, out=out)
        s["p_feat"] = s_feat
        right = r["answer"] == y
        T = s["steps"]
        for b in range(len(x)):
            first = r["first"][b]
            J = np.nonzero(first >= 0)[0]
            if not len(J):
                continue
            p = s_feat * (s["boost"] if right[b] else 1.0)
            J = J[rng.random(len(J)) < p]       # one coin per neuron
            if not len(J):
                continue
            ti = r["t_in"][b][:, None]
            before = (ti <= first[J][None, :] + s["grace"]) & (ti < T)
            old = self.k[:, J]
            cap = self.cap[:, J]
            on = before & (old < cap)
            off_cand = ~before & (old > 0)
            # one on, one off: m = as many as both sides allow; pick m of each at random
            m = np.minimum(on.sum(0), off_cand.sum(0))
            r_on = np.argsort(np.argsort(np.where(on, rng.random(on.shape), 2.0), 0), 0)
            r_off = np.argsort(np.argsort(np.where(off_cand, rng.random(on.shape), 2.0), 0), 0)
            new = old + (on & (r_on < m)).astype(np.int16) - (off_cand & (r_off < m)).astype(np.int16)
            self.flips_feat += int(np.abs(new - old).sum())
            self.k[:, J] = new
        return r
