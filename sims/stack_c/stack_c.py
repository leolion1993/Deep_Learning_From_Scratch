# stack_c.py
#
# The parts of "Stack C", leo's brain-style chip, for a whole network at once.
# Nothing runs on its own: the experiment files (mnist_stack_c.py and friends)
# import this file and use its pieces.
#
# THE CHIP IN ONE PARAGRAPH
#   Every neuron is a capacitor that fills up, leaks a little each time step,
#   and FIRES A SPIKE when it reaches its threshold. Then it empties (reset).
#   That is called "leaky integrate-and-fire" (LIF).
#   Every connection (synapse) is 26 identical tiny on/off switches side by
#   side. When the input line spikes, each switch that is ON drips one equal
#   packet of charge into the neuron's capacitor. So the strength of a
#   synapse is simply HOW MANY of its 26 switches are on (0 to 26).
#   About 80% of neurons are "exciting" (their packets fill the next
#   capacitor) and 20% are "draining" (their packets empty it). A synapse
#   never stores a sign; the sign belongs to the neuron that sends the spike.
#
# HOW THE PICTURE GOES IN
#   A 28 x 28 digit picture has 784 pixels. Each pixel gets TWO input lines:
#     ON line:  spikes often when the pixel is bright
#     OFF line: spikes often when the pixel is dark
#   Both lines are exciting. "This pixel should be dark" is said by a
#   connection from the OFF line, so no negative weights are needed here.
#
# FEEDFORWARD INHIBITION (FFI)
#   Because every input packet FILLS the capacitor, every hidden neuron gets
#   a big "everything is on" push that has nothing to do with the digit.
#   So each layer has one extra draining neuron that listens to ALL the lines
#   coming into the layer (fixed, equal weights) and fires once every
#   `ffi_every` spikes. It drains every neuron of the layer through an
#   ordinary 26-switch synapse, whose switches are `ffi_unit` times bigger.
#   At power-on it is set to cancel the big push, so a neuron only fires for
#   ITS pattern. This is how real brains turn "all positive" inputs into
#   "for and against" votes.
#
# HOW IT LEARNS (leo's recipe, rule="dfa")
#   Output neurons: each gets one "right / wrong" wire. A wrong neuron that
#     fired should have stayed quiet (too high: turn a switch OFF). A wrong
#     neuron that stayed quiet should have fired (too low: turn one ON).
#   Hidden neurons: each mixes the output wires through FIXED random signs
#     (+1 or -1, chosen once, never changed). That mix is its "hint".
#     This trick is called "direct feedback alignment".
#   A synapse steps one switch only if (1) its input line was active,
#     (2) its neuron's hint is not zero, and (3) a coin flip says yes.
#     Each spike on the input line is one chance for a coin flip, and the
#     chance of "yes" grows with the hint. The coin works as the learning rate.
#   Switches stop at 0 and 26 (no wraparound).
#
# numpy is used so that a whole grid of synapses is handled in one go.
#   numpy reminders:  a @ b  = matrix multiply (each row of a times each
#   column of b, added up), a.T = the table flipped on its side,
#   a.sum(axis=0) = add up down the columns, (a > 0) = a table of True/False.

import os
import numpy as np

# How many 1-bits each number 0..255 has (for counting binary switch flips).
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.int64)


# ---------------------------------------------------------------------------
# 1. Loading the digit pictures
# ---------------------------------------------------------------------------

def load_mnist():
    """Return (train pictures, train answers, test pictures, test answers).

    Pictures come back as numbers from 0.0 (black) to 1.0 (white), each one
    flattened into a row of 784 numbers.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "data", "mnist.npz")
    if not os.path.exists(path):
        raise SystemExit("No digit pictures yet. Run:  python get_mnist.py")
    d = np.load(path)
    x_train = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    x_test = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    return x_train, d["y_train"], x_test, d["y_test"]


# ---------------------------------------------------------------------------
# 2. All the chip settings in one place
# ---------------------------------------------------------------------------

def default_settings():
    """The standard Stack C settings. Experiments copy this and change a few."""
    return dict(
        hidden=[200],        # hidden neurons per hidden layer ([200, 200] = 2 layers)
        out_per_class=1,     # output neurons per digit; a digit's score is the
                             # total spikes of its group (a "vote")
        steps=20,            # time steps each picture is shown for
        max_rate=0.5,        # brightest pixel: ON line spikes on this share of steps
        off_rate=0.15,       # darkest pixel: OFF line spikes on this share of steps
        input_mode="regular",  # "regular": each input line is a tiny
                             # integrate-and-fire encoder, so its spikes are
                             # evenly spaced. "random": coin-flip spikes.
        units=26,            # switches per synapse
        units_out=None,      # switches per OUTPUT-layer synapse (None = same)
        coding="unary",      # "unary" = all switches equal; "binary" = 1,2,4,8,16
        dale=True,           # True: 80% exciting / 20% draining neurons.
                             # False: plain +/- synapses (26 filling + 26 draining)
        frac_inhib=0.2,      # share of draining neurons in each hidden layer
        leak=0.9,            # capacitor keeps 90% of its charge each step
        init_frac=0.46,      # starting switch counts are random, from 0 up to
                             # this share of all switches (0.46 x 26 = 12)
        counter_bits=0,      # extra: a tiny up/down counter per synapse with
                             # this many bits. Coin wins add to the counter; a
                             # switch only flips when the counter overflows.
                             # 0 = no counter (leo's pure recipe).
        mismatch=0.0,        # random size difference between switches (0.1 = 10%)
        ffi=True,            # feedforward inhibition neuron in every layer
        ffi_every=(64, 8),   # FFI fires once per this many incoming spikes
                             # (first layer, later layers)
        ffi_unit=(None, None),  # FFI switches are this many times bigger
                             # (None = sized at power-on to land mid-range)
        ffi_coin=1 / 16,     # FFI synapse's coin is this much weaker
        ffi_switches=None,   # switches in each FFI synapse (None = same as
                             # the others). There is only ONE per neuron, so
                             # giving it more switches is cheap.
        fire_rate=0.15,      # power-on trim: neurons start firing on ~15% of steps
        homeo=0.0,           # "homeostasis": each hidden neuron's threshold
                             # creeps up when it fires more than fire_rate and
                             # down when it fires less (0 = off; 0.05 = on)
        # --- learning ---
        rule="dfa",          # "dfa" (leo's recipe), "perturb", "reward"
        eta_out=0.001,       # coin chance per input spike, output synapse
        eta_hidden=3e-4,     # coin chance per input spike per unit of hint, hidden
        target_hi=None,      # right answer should fire at least this many times
        target_lo=1,         # wrong answers should fire at most this many times
        hint_min=0,          # extra: hidden synapses ignore hints weaker than this
        gate_post=False,     # extra 4th factor: a hidden synapse only changes
                             # if its OWN neuron fired this round but not on
                             # every step ("in play"), like the slope in backprop
        coin_decay=1.0,      # after each pass through the pictures, the coin
                             # chances are multiplied by this (0.5 = halved)
        batch=20,            # pictures simulated side by side (see README)
        seed=0,
    )


# ---------------------------------------------------------------------------
# 3. One layer of synapses + the neurons they feed
# ---------------------------------------------------------------------------

class Layer:
    """Synapses from `n_pre` lines into `n_post` neurons, plus the neurons."""

    def __init__(self, n_pre, n_post, pre_sign, s, rng, first, units):
        self.s, self.rng = s, rng
        self.units = units
        self.ffi_levels = s["ffi_switches"] or units
        self.n_pre, self.n_post = n_pre, n_post
        # pre_sign: +1 / -1 for each sending line (Dale), or None for plain
        # +/- synapses (then the switch count itself carries a sign).
        self.pre_sign = pre_sign

        if s["coding"] == "unary":
            self.levels = units                    # 26 switches -> 0..26
        else:
            self.levels = 31                       # 5 switches 1,2,4,8,16 -> 0..31
        self.lo = 0 if pre_sign is not None else -self.levels

        # Starting switch counts: small and random.
        a = int(round(s["init_frac"] * self.levels))
        self.k = rng.integers(0 if pre_sign is not None else -a, a + 1,
                              (n_pre, n_post)).astype(np.int16)

        # Optional tiny counter per synapse (see counter_bits). We keep
        # fine = count * C + counter, so count = fine // C.
        self.C = 2 ** s["counter_bits"]
        self.fine = self.k.astype(np.int32) * self.C + self.C // 2

        # Mismatch: each physical switch lets through slightly different
        # charge. cum[i, j, c] = charge when synapse (i, j) has count c.
        self.cum = self._make_cells((n_pre, n_post))

        # Feedforward inhibition neuron for this layer.
        idx = 0 if first else 1
        self.ffi_every = s["ffi_every"][idx]
        self.ffi_unit = s["ffi_unit"][idx]
        self.m = np.zeros(n_post, np.int16)        # set by calibrate()

        self.th = np.ones(n_post, np.float32)      # thresholds, set by calibrate()
        self.flips = 0                             # switch flips so far
        self.flips_ffi = 0

    # -- turning switch counts into charge per spike -------------------------

    def _make_cells(self, shape):
        s = self.s
        if s["mismatch"] == 0:
            return None
        if s["coding"] == "unary":
            cell = 1.0 + s["mismatch"] * self.rng.standard_normal(shape + (self.levels,))
            cell = np.clip(cell, 0, None).astype(np.float32)
            cum = np.zeros(shape + (self.levels + 1,), np.float32)
            cum[..., 1:] = np.cumsum(cell, axis=-1)   # thermometer: switch 1, 2, 3...
            return cum
        # binary: switch b is worth 2**b, each with its own mismatch
        cell = (2.0 ** np.arange(5)) * (1.0 + s["mismatch"] * self.rng.standard_normal(shape + (5,)))
        cell = np.clip(cell, 0, None).astype(np.float32)
        bits = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype(np.float32)
        return np.einsum("...b,lb->...l", cell, bits).astype(np.float32)

    def weights(self):
        """Signed charge per spike for every synapse."""
        mag = np.abs(self.k)
        if self.cum is None:
            g = mag.astype(np.float32)
        else:
            g = np.take_along_axis(self.cum, mag[..., None].astype(np.int64), axis=-1)[..., 0]
        if self.pre_sign is None:
            return (g * np.sign(self.k)).astype(np.float32)
        return (g * self.pre_sign[:, None]).astype(np.float32)

    # -- one run of the layer over all time steps ----------------------------

    def run(self, pre_spikes, noise=None):
        """pre_spikes: list over time of (batch, n_pre) tables of 0/1.
        Returns the list of output spike tables, the spike counts, the FFI
        spike counts and the total charge each neuron received."""
        s = self.s
        W = self.weights()
        n = pre_spikes[0].shape[0]
        v = np.zeros((n, self.n_post), np.float32)
        acc = np.zeros((n, 1), np.float32)
        ffi_w = (self.m.astype(np.float32) * self.ffi_unit)[None, :]
        out, count = [], np.zeros((n, self.n_post), np.float32)
        ffi_count = np.zeros((n, 1), np.float32)
        drive = np.zeros((n, self.n_post), np.float32)
        for sp in pre_spikes:
            i = sp @ W                                   # packets from the synapses
            if s["ffi"]:
                acc += sp.sum(1, keepdims=True)          # FFI neuron counts spikes
                f = np.floor(acc / self.ffi_every)       # ...and fires every N
                acc -= f * self.ffi_every
                ffi_count += f
                i = i - f * ffi_w                        # its draining packets
            if noise is not None:
                i = i + noise
            v = s["leak"] * v + i                        # leak a bit, add charge
            spk = (v >= self.th).astype(np.float32)      # full? fire!
            v *= 1.0 - spk                               # fired -> empty
            out.append(spk)
            count += spk
            drive += i
        return out, count, ffi_count, drive

    # -- stepping switches ---------------------------------------------------

    def step(self, elig, p, eta, elig_ffi=None):
        """Change switches.

        elig: (batch, n_pre) spikes on each input line this round.
        p:    (batch, n_post) +/- coin chance per spike (+ = push neuron up).
        Every spike is a coin flip with chance |p| * eta; heads steps one
        switch. A draining sender steps the other way (fewer of its switches
        on = less draining = neuron goes up).
        """
        expected = eta * (elig.T @ p)                    # average steps asked for
        if self.pre_sign is not None:
            expected *= self.pre_sign[:, None]
        if self.C == 1:
            self.k, f = self._apply(self.k, expected, self.lo, self.levels)
        else:
            # Coin wins go into the counter (C per switch step).
            C = self.C
            self.fine, _ = self._apply(self.fine, expected * C, self.lo * C, self.levels * C + C - 1, count=False)
            new = (self.fine // C).astype(np.int16)
            f = self._count_flips(self.k, new)
            self.k = new
        self.flips += f
        if self.s["ffi"] and elig_ffi is not None:
            # FFI line: a draining sender, so it steps opposite to the push.
            e = -eta * self.s["ffi_coin"] * (elig_ffi.T @ p)
            m, f = self._apply(self.m[None, :], e, 0, self.ffi_levels)
            self.m = m[0]
            self.flips_ffi += f

    def _apply(self, k, expected, lo, hi, count=True):
        """`expected` = average number of switch steps the coin flips asked
        for over this batch. Take the whole steps, plus one more with a
        chance equal to the leftover fraction (one more coin flip). Then keep
        the count between lo and hi. Returns new counts and switch flips."""
        whole = np.floor(expected)
        step = whole + (self.rng.random(expected.shape, dtype=np.float32) < expected - whole)
        new = np.clip(k + step.astype(k.dtype), lo, hi).astype(k.dtype)
        if not count:
            return new, 0
        return new, self._count_flips(k, new)

    def _count_flips(self, old, new):
        """How many physical switches changed between two sets of counts."""
        if self.s["coding"] == "unary":
            return int(np.abs(new.astype(np.int32) - old).sum())
        # binary: 15 -> 16 flips five switches (01111 -> 10000)
        return int(POPCOUNT[(np.abs(new) ^ np.abs(old)).astype(np.uint8)].sum())


# ---------------------------------------------------------------------------
# 4. The whole network
# ---------------------------------------------------------------------------

class StackC:
    """Stack C network: 1568 input lines -> hidden layer(s) -> 10 outputs."""

    def __init__(self, s):
        self.s = s
        self.rng = rng = np.random.default_rng(s["seed"])
        self.P = P = s["out_per_class"]
        sizes = [1568] + list(s["hidden"]) + [10 * P]
        self.layers, self.signs = [], []
        pre_sign = np.ones(1568, np.float32) if s["dale"] else None
        for li in range(len(sizes) - 1):
            last = li == len(sizes) - 2
            units = s["units_out"] if (last and s["units_out"]) else s["units"]
            L = Layer(sizes[li], sizes[li + 1], pre_sign, s, rng, first=(li == 0), units=units)
            self.layers.append(L)
            if s["dale"]:
                # Which neurons of this layer drain (-1) and which excite (+1).
                # Fixed when the chip is made.
                pre_sign = np.ones(sizes[li + 1], np.float32)
                n_inh = int(round(sizes[li + 1] * s["frac_inhib"]))
                pre_sign[rng.permutation(sizes[li + 1])[:n_inh]] = -1.0
            self.signs.append(pre_sign)
        # Fixed random feedback signs: one +1/-1 per (hidden neuron, output).
        self.B = [rng.choice([-1.0, 1.0], size=(h, 10)).astype(np.float32)
                  for h in s["hidden"]]
        self.target_hi = s["target_hi"] or s["steps"] // 2
        self.target_lo = s["target_lo"]
        self.seen = 0
        self.coin = 1.0          # multiplies every coin chance (see coin_decay)

    # -- input ---------------------------------------------------------------

    def input_spikes(self, x):
        """Turn a batch of pictures into a list (one per time step) of 0/1
        tables, 1568 lines wide: 784 ON lines then 784 OFF lines."""
        s, rng = self.s, self.rng
        p = np.concatenate([x * s["max_rate"], (1.0 - x) * s["off_rate"]], axis=1).astype(np.float32)
        out = []
        phase = rng.random(p.shape, dtype=np.float32)    # each line starts somewhere random
        for t in range(s["steps"]):
            if s["input_mode"] == "regular":
                phase += p                               # fills at its own speed
                spk = (phase >= 1.0).astype(np.float32)  # full -> spike
                phase -= spk                             # and start again
            else:
                spk = (rng.random(p.shape, dtype=np.float32) < p).astype(np.float32)
            out.append(spk)
        return out

    # -- running pictures through --------------------------------------------

    def run(self, x, noise=None):
        """Show a batch of pictures. Returns a dict with spike counts for the
        input and every layer, FFI counts, and the score used to pick the
        answer."""
        spikes = self.input_spikes(x)
        counts = [sum(spikes)]
        ffis, drive = [], None
        for li, L in enumerate(self.layers):
            spikes, c, f, drive = L.run(spikes, None if noise is None else noise[li])
            counts.append(c)
            ffis.append(f)
        # Answer = the output that fired most. Ties are broken by which one got
        # the most charge (a tiny extra, so it never outvotes a whole spike).
        score = counts[-1] + 1e-6 * drive / (np.abs(self.layers[-1].th) + 1e-9)
        score = score.reshape(len(x), 10, self.P).sum(2)    # add up each digit's group
        return dict(counts=counts, ffi=ffis, score=score)

    def predict(self, x, batch=500):
        return np.concatenate([self.run(x[i:i + batch])["score"].argmax(1)
                               for i in range(0, len(x), batch)])

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())

    def calibrate(self, x):
        """Power-on setup, done once (like Stack A's calibration trim):
        1. Set each FFI synapse so the draining neuron cancels just under the
           average push each neuron gets from the layer below (balance).
        2. Give each neuron its own threshold trim so that, on a few sample
           pictures, it fires on about `fire_rate` of the time steps.
        Layer by layer, from the input up."""
        s = self.s
        spikes = self.input_spikes(x)
        for L in self.layers:
            if s["ffi"]:
                W = L.weights()
                avg_in = sum(spikes) / s["steps"]                  # (n, n_pre) per step
                push = (avg_in @ W).mean(0)                        # per neuron
                ffi_rate = avg_in.sum(1).mean() / L.ffi_every
                if L.ffi_unit is None:
                    # Designer's choice: size the FFI switches so the typical
                    # neuron needs about half of its 26 switches on.
                    L.ffi_unit = float(push.mean() / (ffi_rate * L.ffi_levels / 2))
                L.m = np.clip(np.floor(push / (ffi_rate * L.ffi_unit)), 0, L.ffi_levels).astype(np.int16)
            lo = np.full(L.n_post, 1e-2, np.float32)
            hi = np.full(L.n_post, 1e6, np.float32)
            for _ in range(30):                                    # halve the gap 30 times
                L.th = np.sqrt(lo * hi)
                rate = L.run(spikes)[1].mean(0) / s["steps"]
                busy = rate > s["fire_rate"]
                lo = np.where(busy, L.th, lo)                      # too busy: raise
                hi = np.where(busy, hi, L.th)                      # too quiet: lower
            L.th = np.sqrt(lo * hi)
            spikes = L.run(spikes)[0]

    # -- learning --------------------------------------------------------------

    def output_errors(self, c_out, y):
        """leo's one wire per output neuron, combined with "did I fire":
        +1 = too low (should have fired more), -1 = too high, 0 = fine."""
        n = len(y)
        want = np.zeros((n, 10, self.P), bool)
        want[np.arange(n), y, :] = True
        want = want.reshape(n, 10 * self.P)
        e = np.zeros((n, 10 * self.P), np.float32)
        e[want & (c_out < self.target_hi)] = 1.0
        e[(~want) & (c_out > self.target_lo)] = -1.0
        return e

    def learn(self, x, y):
        s = dict(self.s)
        rule = self.s["rule"]
        if rule == "dfa":
            self._learn_dfa(x, y)
        elif rule == "perturb":
            self._learn_perturb(x, y)
        elif rule == "reward":
            self._learn_reward(x, y)
        else:
            raise ValueError(rule)
        self.seen += len(x)

    def _homeostasis(self, counts):
        """Slowly keep each hidden neuron near its target firing rate, like a
        real neuron does. On a chip: a tiny up/down nudge to its threshold
        trim after each picture, based only on its own spike count."""
        g = self.s["homeo"]
        if not g:
            return
        for li in range(len(self.layers) - 1):
            rate = counts[li + 1].mean(0) / self.s["steps"]
            L = self.layers[li]
            L.th = L.th * np.exp(g * (rate - self.s["fire_rate"]) / self.s["fire_rate"])

    def _learn_dfa(self, x, y):
        s = self.s
        r = self.run(x)
        c = r["counts"]
        self._homeostasis(c)
        e = self.output_errors(c[-1], y)                 # (n, 10 x P)
        # Output synapses: coin chance per input spike, direction from e.
        self.layers[-1].step(c[-2], e, s["eta_out"] * self.coin, r["ffi"][-1])
        # The hidden layers hear one wire per digit (the group's average).
        e = e.reshape(len(y), 10, self.P).mean(2)
        # Hidden synapses: hint = fixed random mix of the output wires.
        for li in range(len(self.layers) - 1):
            hint = e @ self.B[li].T                      # (n, H)
            if s["hint_min"]:
                hint = hint * (np.abs(hint) >= s["hint_min"])
            if s["gate_post"]:
                ch = c[li + 1]
                hint = hint * ((ch > 0) & (ch < s["steps"]))
            self.layers[li].step(c[li], hint, s["eta_hidden"] * self.coin, r["ffi"][li])

    # ---- variant: node perturbation (one global "better / worse" number) ----

    def _learn_perturb(self, x, y):
        """Wiggle every neuron a little at random, see if the answer got better
        or worse than usual, and keep the wiggles that helped. Only ONE global
        number is sent to the whole chip."""
        s = self.s
        n = len(x)
        sig = [0.3 * L.th for L in self.layers]
        xi = [(self.rng.standard_normal((n, L.n_post)) * sg).astype(np.float32)
              for L, sg in zip(self.layers, sig)]
        r = self.run(x, noise=xi)
        c = r["counts"]
        # "Badness" = how far the output spike counts are from what we want
        # (right digit: target_hi spikes, others: none), as one number.
        want = np.zeros_like(c[-1])
        want[np.arange(n), np.repeat(y, 1)] = 0
        want.reshape(n, 10, self.P)[np.arange(n), y, :] = self.target_hi
        bad = ((c[-1] - want) ** 2).sum(1) / self.target_hi ** 2
        if not hasattr(self, "base"):
            self.base = float(bad.mean())
        better = -(bad - self.base)                          # + = better than usual
        self.base = 0.99 * self.base + 0.01 * float(bad.mean())
        for li, L in enumerate(self.layers):
            hint = better[:, None] * xi[li] / sig[li]
            eta = s["eta_out"] * self.coin if li == len(self.layers) - 1 else s["eta_hidden"] * self.coin
            L.step(c[li], hint, eta, r["ffi"][li])

    # ---- variant: reward-only three-factor rule -----------------------------

    def _learn_reward(self, x, y):
        """Only ONE wire for the whole chip: right (+1) or wrong (-1).
        A synapse steps if its input was active AND its own neuron fired
        (factors 1 and 2), in the direction of the reward compared with the
        usual reward (factor 3)."""
        s = self.s
        r = self.run(x)
        c = r["counts"]
        correct = (r["score"].argmax(1) == y).astype(np.float32) * 2 - 1
        if not hasattr(self, "base"):
            self.base = float(correct.mean())
        rew = correct - self.base
        self.base = 0.99 * self.base + 0.01 * float(correct.mean())
        for li, L in enumerate(self.layers):
            fired = (c[li + 1] > 0).astype(np.float32)
            eta = s["eta_out"] * self.coin if li == len(self.layers) - 1 else s["eta_hidden"] * self.coin
            L.step(c[li], rew[:, None] * fired, eta, r["ffi"][li])

    # -- report ----------------------------------------------------------------

    def activity(self, x, y):
        """Average per picture: spikes on each layer, and charge packets sent
        (one packet = one ON switch passing charge for one spike: our energy
        stand-in)."""
        r = self.run(x)
        c = r["counts"]
        packets = 0.0
        for li, L in enumerate(self.layers):
            packets += (c[li] @ np.abs(L.k).astype(np.float32)).sum(1).mean()
            if self.s["ffi"]:
                packets += float((r["ffi"][li] * L.m.astype(np.float32).sum() * L.ffi_unit).mean())
        return dict(
            acc=float((r["score"].argmax(1) == y).mean()),
            spikes=[float(ci.sum(1).mean()) for ci in c],
            packets=float(packets),
        )

    def flips_per_synapse(self):
        return [L.flips / L.k.size for L in self.layers]


def train(net, x, y, xt, yt, epochs=1, report_every=20000, log=print, quick_n=2000):
    """Train for some epochs (one epoch = every training picture once).
    Prints a quick test score now and then. Returns the full test accuracy."""
    b = net.s["batch"]
    next_report = net.seen + report_every
    for ep in range(epochs):
        if ep > 0:
            net.coin *= net.s["coin_decay"]
        order = net.rng.permutation(len(x))
        for i in range(0, len(x), b):
            idx = order[i:i + b]
            net.learn(x[idx], y[idx])
            if net.seen >= next_report:
                acc = net.accuracy(xt[:quick_n], yt[:quick_n])
                log(f"    after {net.seen:>7,} pictures: quick test {acc * 100:5.1f}%")
                next_report += report_every
    return net.accuracy(xt, yt)


# ---------------------------------------------------------------------------
# 5. One complete experiment, with a printed report
# ---------------------------------------------------------------------------

# leo's recipe exactly as designed: 26 switches, nothing extra.
PURE = {}

# leo's recipe plus the two cheap add-ons that close most of the gap
# (see RESULTS.md):
#   - the ONE feedforward-inhibition synapse per neuron gets 260 finer
#     switches instead of 26, so the neuron's "baseline" moves in small steps
#   - every synapse gets a 3-bit counter: 8 coin wins in the same direction
#     before one real switch flips
IMPROVED = dict(ffi_switches=260, ffi_coin=10 / 16, counter_bits=3)


def experiment(label, changes, epochs, data, log=print):
    """Build a network with the standard settings plus `changes`, calibrate
    it, train it for `epochs` passes, and print what happened."""
    import time
    x, y, xt, yt = data
    s = default_settings()
    s.update(changes)
    log(f"\n=== {label} ===")
    if changes:
        log("    changes from the standard settings: "
            + ", ".join(f"{k}={v}" for k, v in changes.items()))
    net = StackC(s)
    net.calibrate(x[:300])
    start = time.time()
    curve = []

    def note(line):
        log(line)
        curve.append(line)
    acc = train(net, x, y, xt, yt, epochs=epochs, log=note)
    act = net.activity(xt[:2000], yt[:2000])
    flips = net.flips_per_synapse()
    log(f"    RESULT: {acc * 100:.2f}% of the 10,000 test digits right "
        f"after {net.seen:,} training pictures ({time.time() - start:.0f} s)")
    log(f"    switch flips per synapse: " + ", ".join(
        f"layer {i + 1}: {f:.1f}" for i, f in enumerate(flips)))
    log(f"    spikes per picture: inputs {act['spikes'][0]:.0f}, " + ", ".join(
        f"layer {i + 1}: {c:.0f}" for i, c in enumerate(act['spikes'][1:])))
    log(f"    charge packets per picture (energy stand-in): {act['packets'] / 1e6:.2f} million")
    return dict(label=label, acc=acc, seen=net.seen, flips=flips,
                spikes=act["spikes"], packets=act["packets"], net=net)
