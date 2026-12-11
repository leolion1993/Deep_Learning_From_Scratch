# Sanity check: Stack A (flash + capacitor) vs Stack B (binary MRAM)

Checked on 11 Dec 2026, against papers and company data. Same verdict key as
[FACT_CHECK.md](FACT_CHECK.md): ✅ confirmed, 🟡 partly right, ❌ wrong, ❓ couldn't verify.

## The short version

**Yes, B is worth a head-to-head simulation, but probably not in its "pure" form.**

1. **Pure B's learning rule has a known weakness.** "Flip the bit with a chance sized to the
   nudge, store nothing else" is what researchers call *stochastic rounding*. A 2017 NeurIPS
   paper showed it **gets stuck**: on CIFAR-10 it had about **21–26% error**, versus about
   **7–10%** when a hidden "shadow" value is kept. On MNIST the gap is much smaller, so an
   MNIST-only test would hide the problem.
2. **The "2–3x wider" penalty is probably too pessimistic.** Networks with ±1 *weights* but
   normal analog *activations* lose almost nothing, if they are trained with a shadow value.
   The 2–3x penalty is for networks where the activations are binary too.
3. **"MRAM basically doesn't wear" is only half true.** Lab cells reach 10¹² or more
   writes. But TSMC's shipping 22 nm MRAM is rated for **10⁵ to 10⁶** writes, because it's
   tuned to hold data for 10 years. Cells tuned to flip easily (which B wants) last longer
   but forget faster. That is the core trade-off.
4. **Writes are expensive.** One MRAM write pulse costs about **0.5 to 5 pJ**. That's
   roughly 4 to 40 times the ~130 fJ that SPICE gives for one multiply-add in Stack A. B
   pays it on every attempted flip during training.
5. **Best idea to test alongside:** **"B + capacitor"**. Keep A's capacitor as the shadow
   value, and flip a binary MRAM cell only when the capacitor crosses a threshold. That is
   BinaryConnect built in hardware. It keeps B's density and no-wear-out advantages, fixes
   the learning problem, and makes writes rare.

## Row by row

| Row in the comparison | Verdict | What the sources say |
|---|---|---|
| **Weight value**: A fine analog, B ±1 | ✅ | Correct by design. |
| **Synapse parts (B)**: 1–2 MRAM cells, access transistor, shared write driver | 🟡 | Right for storage. But the access transistor must carry 50–100+ µA to write, so it can't be tiny. That transistor, not the magnet, usually sets the cell size. [CEA-Leti MRAM slides](https://www.cea.fr/cea-tech/leti/Documents/%C3%A9v%C3%A9nements/Prez%20workshop%20memory%202017/2.2.pdf) |
| **Size per weight**: A 18–60 µm² (SPICE), B "a few µm² or less" | 🟡 B is likely even smaller | TSMC's 22 nm MRAM bit cell is about **0.046 µm²**. At 40 nm, a 2-cell pair might be ~0.2–0.5 µm². Add shared sensing and write circuits and ~1 µm² per weight is believable. That's 20–60x denser than A. Caveat: MRAM's low resistance needs bulky sensing at the column ends (see below). [TSMC ISSCC 2020 via SemiWiki](https://semiwiki.com/semiconductor-manufacturers/tsmc/283868-tsmc-32mb-embedded-stt-mram-at-isscc2020/) |
| **Network shape**: B about 2–3x wider | 🟡 Probably too pessimistic | With binary weights and full-precision activations, WRPN got 56.8% on ImageNet (AlexNet) at **normal width**, versus 57.2% full precision. BinaryConnect *beat* its baseline on CIFAR-10 (8.3–9.9% error vs 10.6%). The 2–3x widening is needed when activations are binary too. **Important:** both results use a stored shadow weight. Pure B doesn't have one. Also note: 2x wider layers have about **4x the weights**, since width × width. [WRPN](https://ar5iv.labs.arxiv.org/html/1709.01134), [BinaryConnect](https://ar5iv.labs.arxiv.org/html/1511.00363) |
| **Multiply/add**: both use Ohm + Kirchhoff | 🟡 Harder for B | MRAM's "on" and "off" resistances are only about 3 kΩ vs 9 kΩ (a ~2–3x ratio). Normal current summing draws a lot of current through such low resistances, so Samsung had to invent a "resistance summing" layout. Their 64×64 chip (28 nm, 2022) got 93.2% on MNIST with a 2-layer net (software: 95.2%). It was **inference only**. [Samsung Nature 2022 abstract](https://ideas.repec.org/a/nat/nature/v601y2022i7892d10.1038_s41586-021-04196-6.html), [Tom's Hardware](https://www.tomshardware.com/news/samsung-mram-in-memory-computing) |
| **How it learns**: B flips with a chance sized to the nudge | ✅ Real idea, ❗ known accuracy cost | This is "stochastic rounding". Li et al. (NeurIPS 2017): *"The SR method is never able to exit the exploration phase."* CIFAR-10 error: 20.6–26.5% (stochastic rounding) vs 7.2–10.4% (shadow weight), same networks. [Paper](https://arxiv.org/pdf/1706.02379v1) |
| **Shadow value**: "lives in the odds, nothing stored" | 🟡 Accurate, but that's the weakness | The best-known way around shadow weights, Bop (NeurIPS 2019), still stores **one real number per weight** (a running average of the nudges). It matched normal training on CIFAR-10 (91.3%). So something has to be stored. [Bop paper](https://ar5iv.arxiv.org/html/1906.02107) |
| **Randomness is the learning mechanism** | ✅ | Proposed by Vincent, Querlioz et al. (IEEE TBioCAS, 2015) for spiking, unsupervised learning, in simulation. A thermal flip is a free random number generator. [HAL record](https://hal-cea.archives-ouvertes.fr/cea-01817867) |
| **Wear**: A ~10k writes and needs healing; B ~a trillion | 🟡 | A: flash is 10⁴–10⁵, confirmed. But with the capacitor soaking up most nudges, flash writes are rare, so healing may matter only for very long training. Our sims saw no worn cells. B: 10¹²–10¹³ in lab tests ([CEA-Leti](https://www.cea.fr/cea-tech/leti/Documents/%C3%A9v%C3%A9nements/Prez%20workshop%20memory%202017/2.2.pdf)), but TSMC's 10-year-retention product is rated **10⁵–10⁶** ([SemiWiki](https://semiwiki.com/semiconductor-manufacturers/tsmc/283868-tsmc-32mb-embedded-stt-mram-at-isscc2020/)). |
| **Leak / drift**: B doesn't leak | 🟡 Depends on how "flippy" the cell is | Holding time grows exponentially with the cell's energy barrier ("Δ"). 10 years needs Δ ≈ 60. B wants easy, random flips, which pushes Δ down. At Δ ≈ 39 a cell holds for years, at Δ ≈ 20 only seconds. Cells easy enough to flip on purpose also flip by accident. [arXiv 2104.02199](https://arxiv.org/pdf/2104.02199) |
| **Calibration**: A needs it, B mostly not | 🟡 B needs some too | The resistance gap shrinks when hot (TSMC notes this at 125 °C), which shifts every analog sum. Flip chances are thermal, so the effective learning rate changes with temperature. Cells also vary from one to the next. On-chip learning absorbs some of this, as in A. |
| **Learning noise**: B jittery, more steps | ✅ and worse | It isn't only slower. Per point 1, it may settle at a worse answer. |
| **Maturity**: B untested in our sims | ✅ | Also untested in the real world at scale. Largest hardware demo found: **8 MTJs** learning to tell apart two 2×2 images (UT Dallas + Everspin, 2023–25), with MNIST only simulated (~90%). No chip doing backprop with stochastic MRAM was found. [arXiv 2308.11011](https://arxiv.org/pdf/2308.11011) |

## Gaps the comparison missed

| Gap | Why it matters |
|---|---|
| **Write energy per flip attempt** | About 50–100 µA × ~1 V × 10–50 ns ≈ **0.5–5 pJ** per pulse (my estimate from the CEA-Leti and TSMC figures). Every nonzero nudge costs a pulse, whether or not the cell flips. Training energy for B is likely set by writes, not by multiply-adds. |
| **Writing many cells at once** | At ~100 µA per cell, pulsing a 256-cell column at once draws ~25 mA. A's charge pumps move fJ of charge, so they can all update together. B may have to update row by row, which slows training. |
| **Read disturb** | Reading pushes current through the magnet. Low-Δ "flippy" cells are easier to flip by accident during reads. TSMC clamps the read voltage for exactly this reason. |
| **Error signals during backprop** | Same in both stacks: the backward pass runs through the grid, but each synapse needs the forward input and the backward error at the same time to compute its nudge. A holds them on capacitors; B needs the same holding circuit. So B is not "capacitor-free" at the neuron level. |
| **Analog activations between layers** | B keeps analog ReLU outputs. With MRAM's small on/off gap, the signal per layer is weaker, so converter-free stacking of many layers is harder than in A. |
| **Calling it "binary"** | A ±1 weight usually takes a differential pair (two cells, or one cell plus a reference). Budget two cells per weight. |

## Verdict

**Worth a head-to-head simulation? Yes.** It's cheap (software only), and B's density and
wear advantages are big enough to matter. But expect pure B to lose on anything harder
than MNIST, based on the stochastic rounding results. The variant most likely to win is
the hybrid.

### A fair comparison setup

1. **Four contenders:**
   - **A**: current design.
   - **B-pure**: ±1 MRAM, stochastic flips, nothing stored.
   - **B+cap**: ±1 MRAM plus a capacitor shadow; flip when the capacitor crosses a threshold.
   - **Software references**: full precision, and BinaryConnect (the best a ±1 network can do).
2. **Equal chip area** for the weight arrays. Use ~30 µm² per weight for A (middle of the SPICE range) and ~1 µm² for B (~3–5 µm² for B+cap, since the capacitor and pumps return). Let each stack spend its area on as many neurons as fit.
3. **Also report energy for training**, counting every write pulse (B: 0.5–5 pJ) and every flash overflow (A), not only multiply-adds.
4. **Same training budget** (same number of examples seen), plus a second run with B allowed 3x more steps, to see if "jittery" is only slower or truly worse.
5. **Same realism for both**: temperature drift, cell-to-cell variation (±10% on flip chance for B), and B's small on/off ratio in the current sums.
6. **Datasets:** MNIST, then **Fashion-MNIST** (cheap, harder, shows the gap sooner), then CIFAR-10 with a small conv net.
7. **Decision rule (suggested):** take B forward only if B-pure or B+cap gets within ~2 points of A on Fashion-MNIST at equal area, with training energy no worse than ~3x A's.

## How this was checked

Each claim was checked against the papers and pages linked above. The 0.5–5 pJ write
energy and the 40 nm MRAM area are my own estimates from published currents, pulse
lengths and the 22 nm cell size; they are not quoted directly. Two Querlioz-group pages
(HAL) blocked automated reading, so that paper is cited from its record only.
