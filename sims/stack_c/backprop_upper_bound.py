# backprop_upper_bound.py
#
# The "cheating" upper bound for Stack C.
#
# Same spiking network shape as mnist_stack_c.py (1568 ON/OFF input lines ->
# 200 leaky integrate-and-fire neurons -> 10 output neurons, 20 time steps,
# answer = the output that fires most), but trained the way a big computer
# would: full backprop through every time step, with perfect decimal weights
# that can be any size and either sign.
#
# Spikes are on/off, so their slope is zero almost everywhere and ordinary
# backprop would get no signal. The standard fix is a SURROGATE GRADIENT:
# going forward, a neuron fires when it crosses the threshold, as usual. Going
# backward, we PRETEND the spike was a smooth bump, so the blame can flow.
#
# This can't run on the chip (it needs every neuron's history and exact
# backward math). It tells us how good a spiking network of this size CAN get,
# so we know how much leo's on-chip recipe leaves on the table.
#
# At the end it also copies the trained weights onto 26-switch synapses
# (rounded to whole switches, a second set of 26 for negatives) to see if 26
# levels are enough when the weights were learned perfectly.
#
# Run:  python backprop_upper_bound.py      (about 4 minutes)

import time
import numpy as np
import stack_c as sc

H = 200          # hidden neurons
STEPS = 20       # time steps per picture
LEAK = 0.9       # capacitor keeps 90% each step
TH = 1.0         # threshold
SCALE = 0.5      # each output spike adds this much to the "score" for that digit
EPOCHS = 3
BATCH = 100
LR = 1e-3        # Adam learning rate (Adam = a smarter way of nudging weights)


def surrogate(v):
    """The pretend slope of a spike at membrane level v (a smooth bump that
    peaks at the threshold)."""
    return 1.0 / (1.0 + 5.0 * np.abs(v - TH)) ** 2


def forward(net_s, W1, b1, W2, b2, x, keep=False):
    spikes_in = net_s.input_spikes(x)
    n = x.shape[0]
    vh = np.zeros((n, H), np.float32)
    vo = np.zeros((n, 10), np.float32)
    hist = []
    count_o = np.zeros((n, 10), np.float32)
    count_h = np.zeros((n, H), np.float32)
    for sin in spikes_in:
        vh = LEAK * vh + sin @ W1 + b1
        sh = (vh >= TH).astype(np.float32)
        vo = LEAK * vo + sh @ W2 + b2
        so = (vo >= TH).astype(np.float32)
        if keep:
            hist.append((sin, vh.copy(), sh, vo.copy(), so))
        vh = vh * (1 - sh)       # reset (treated as fixed during backprop)
        vo = vo * (1 - so)
        count_o += so
        count_h += sh
    return count_o, count_h, hist


def backward(W1, W2, hist, dcount_o):
    """Backprop through time. dcount_o = blame on each output's spike count."""
    n = dcount_o.shape[0]
    gW1 = np.zeros_like(W1); gb1 = np.zeros(H, np.float32)
    gW2 = np.zeros_like(W2); gb2 = np.zeros(10, np.float32)
    du_h = np.zeros((n, H), np.float32)    # blame on the capacitor after reset
    du_o = np.zeros((n, 10), np.float32)
    for sin, vh, sh, vo, so in reversed(hist):
        # output neuron at this step
        dvo = dcount_o * surrogate(vo) + du_o * (1 - so)
        gW2 += sh.T @ dvo
        gb2 += dvo.sum(0)
        dsh = dvo @ W2.T
        du_o = LEAK * dvo
        # hidden neuron at this step
        dvh = dsh * surrogate(vh) + du_h * (1 - sh)
        gW1 += sin.T @ dvh
        gb1 += dvh.sum(0)
        du_h = LEAK * dvh
    return gW1, gb1, gW2, gb2


def main():
    x, y, xt, yt = sc.load_mnist()
    s = sc.default_settings()
    helper = sc.StackC(s)          # only used to turn pictures into spikes
    rng = np.random.default_rng(0)
    W1 = (rng.standard_normal((1568, H)) * 0.05).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.standard_normal((H, 10)) * 0.3).astype(np.float32)
    b2 = np.zeros(10, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t_adam = 0

    def accuracy(xs, ys):
        right = 0
        for i in range(0, len(xs), 500):
            co, _, _ = forward(helper, W1, b1, W2, b2, xs[i:i + 500])
            right += (co.argmax(1) == ys[i:i + 500]).sum()
        return right / len(xs)

    start = time.time()
    seen = 0
    for ep in range(EPOCHS):
        order = rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            idx = order[i:i + BATCH]
            co, ch, hist = forward(helper, W1, b1, W2, b2, x[idx], keep=True)
            # softmax cross-entropy on the spike counts
            z = SCALE * co
            z -= z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1
            dcount = (SCALE * p / len(idx)).astype(np.float32)
            grads = backward(W1, W2, hist, dcount)
            t_adam += 1
            for j in range(4):           # Adam update
                m[j] = 0.9 * m[j] + 0.1 * grads[j]
                v[j] = 0.999 * v[j] + 0.001 * grads[j] ** 2
                mh = m[j] / (1 - 0.9 ** t_adam)
                vh = v[j] / (1 - 0.999 ** t_adam)
                params[j] -= LR * mh / (np.sqrt(vh) + 1e-8)
            seen += len(idx)
            if seen % 20000 == 0:
                print(f"    after {seen:>7,} pictures: quick test {accuracy(xt[:2000], yt[:2000]) * 100:5.1f}%")
    acc = accuracy(xt, yt)
    print(f"\nSurrogate-gradient backprop, perfect weights: {acc * 100:.2f}% on all 10,000 test digits"
          f"  ({time.time() - start:.0f} s)")

    # Copy onto 26-switch synapses: round each weight to the nearest whole
    # switch (biggest weight in the layer = 26 switches). Negative weights
    # use a second, draining set of 26.
    W1f, W2f = W1.copy(), W2.copy()
    for W in (W1, W2):
        unit = np.abs(W).max() / 26
        W[:] = np.round(W / unit) * unit
    acc_q = accuracy(xt, yt)
    print(f"Same weights rounded to 26 switches (+26 draining):  {acc_q * 100:.2f}%")
    W1[:], W2[:] = W1f, W2f
    return acc, acc_q


if __name__ == "__main__":
    main()
