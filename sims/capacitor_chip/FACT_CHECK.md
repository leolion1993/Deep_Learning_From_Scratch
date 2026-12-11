# Fact check: the analog learning-chip claims

Checked on 11 Dec 2026 by a separate Claude thread, against papers, company pages and
patent records. The goal was to catch anything the design chat got wrong.

**Verdict key**

- ✅ **Confirmed**: a primary source says it.
- 🟡 **Partly right**: the main idea holds, but a detail (date, number, wording) is off.
- ❌ **Wrong**: the source says something different.
- ❓ **Couldn't verify**: no good source found either way.

## The short version

Nothing big was made up. Every paper and company named in the chat is real, and the
core physics and AI ideas are standard. The mistakes are in details:

1. **Jülich attention paper**: it was *published in 2025* (Nature Computational Science), not 2024.
   The 2024 date is only its preprint. It is also **simulation only**, with no real chip built.
2. **Gokmen & Vlasov 2016**: the paper says **30,000x faster**. I found no "10,000x" figure in it.
   And it is a **paper estimate**, not a measured chip.
3. **Mythic's "~8 TOPS/W"** is our own division (25 TOPS ÷ 3 W), not a number Mythic publishes.
   Mythic also says its converters do **not** dominate power, because it built custom ones.
4. **RRAM endurance "1e6 to 1e9"** is a research-lab range. Shipping embedded RRAM is
   often closer to flash (around 1e4 to 1e5 cycles).
5. **Leo's core learning idea is not new.** "A capacitor collects small nudges, then hands
   them to a plus/minus pair of long-term cells" is almost exactly IBM's 2018 design (with
   PCM instead of flash). That is good news, since it means the idea is proven to work in
   principle. But it limits what could be patented.

## Claim by claim

### Research papers

| Claim | Verdict | What the source actually says |
|---|---|---|
| IBM 2018 *Nature* paper (Ambrogio et al.): capacitor + PCM hybrid for analog training, partly simulated | ✅ Confirmed | Long-term weights in PCM, small fast updates in "volatile capacitors" (a 3-transistor-1-capacitor cell). Accuracy matched software on MNIST and CIFAR. It was "mixed hardware-software": the PCM was real hardware, the capacitor circuits were modelled in software. Claimed ~100x better energy than GPUs (a projection). [Nature abstract](https://ui.adsabs.harvard.edu/abs/2018Natur.558...60A/abstract), [IBM blog](https://www.research.ibm.com/blog/future-ai-better-compute), [3T1C mention](https://pmc.ncbi.nlm.nih.gov/articles/PMC7235420) |
| Gokmen & Vlasov 2016 RPU paper: ~10,000x / 30,000x speedup for analog training | 🟡 Partly right | The abstract says **30,000x** faster than normal processors, and 84,000 GOPS/W, for a network with ~1 billion weights. No 10,000x figure found. These are **estimates from calculation and small simulations**, not a real chip. It also says up and down steps must match within about **5%**, or training suffers. [Paper (Frontiers, free)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4954855) |
| Macronix ~2012 "self-healing" flash, word line used as the heater, ~10k → ~100M cycles | ✅ Confirmed | IEDM 2012 paper. The word line was changed to a "double-ended" wire so current can flow through it and heat the cell (over 800 °C, for milliseconds, very locally). Endurance went past **100 million** cycles versus ~10,000 normally. [IEEE abstract](https://ieeexplore.ieee.org/abstract/document/6479008), [IEEE Spectrum](https://spectrum.ieee.org/flash-memory-survives-100-million-cycles) |
| ...and whether it reached products | ❓ Couldn't verify | Macronix said it planned to use it but gave no dates. I found **no evidence it ever shipped**. Treat it as a lab result. |
| Jülich 2024 gain-cell (capacitor-like) analog attention paper, big energy savings | 🟡 Partly right | Real paper by Leroux, Manea et al. (Forschungszentrum Jülich + RWTH Aachen). **Preprint Sept 2024, published Sept 2025** in *Nature Computational Science*. Gain cells store voltage on a capacitor and read it without destroying it. Claims up to ~100x faster and ~70,000x less energy than an H100, **for the attention step only**. It is **simulation** (SPICE with a 28 nm kit), not a built chip. [Paper (free)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12457188/), [arXiv](https://arxiv.org/abs/2409.19315v2) |
| CEA-Leti Sept 2025: ferroelectric + memristor hybrid memory for on-chip learning and inference | ✅ Confirmed | Published in *Nature Electronics*, announced 25 Sept 2025. Memristors (RRAM) hold low-precision weights for forward and backward passes; ferroelectric capacitors hold higher-precision weights and take the updates, which are periodically copied into the memristors. 18,432-device test array in 130 nm CMOS. A demo, not a product. [CEA-Leti press release](https://www.cea.fr/cea-tech/leti/english/Pages/What's-On/Press%20release/French-Team-led-by-CEA-Leti-Develops-First-Hybrid-Memory-Technology-Enabling-On-Chip-AI-Learning-and-Inference.aspx), [Nature Electronics](https://www.nature.com/articles/s41928-025-01454-7) |

### Mythic

| Claim | Verdict | What the source says |
|---|---|---|
| Analog compute in embedded flash, 40 nm | ✅ Confirmed | Flash cells act as variable resistors; Ohm's law does the multiply. 40 nm CMOS. [WikiChip](https://fuse.wikichip.org/?p=5727) |
| M1076: ~80M weights, ~25 TOPS, ~3 W | ✅ Confirmed | "Up to 80M weights", "up to 25 TOPS", "3–4 W typical", 76 tiles. [Mythic product brief (PDF)](https://mythic.ai/wp-content/uploads/2022/03/M1076-AMP-Product-Brief-v1.0-1.pdf) |
| ~8 TOPS/W | 🟡 Partly right | That is our own division (25 ÷ 3), and both numbers are "up to" figures. Mythic doesn't quote it. In Dec 2025 Mythic announced a newer architecture claiming 120 TOPS/W ("100x better than GPUs"), but those are **company internal benchmarks** with no independent test. [Business Wire, Dec 2025](https://www.businesswire.com/news/home/20251217546249/en/Mythic-to-Challenge-AIs-GPU-Pantheon-with-100x-Energy-Advantage-and-Oversubscribed-$125M-Raise) |
| ADC/DAC (converter) energy dominates | 🟡 Partly right | Mythic's own engineer: converters dominate "if you use conventional DAC/ADC designs", and Mythic built custom ones to avoid that. True for analog chips in general; Mythic says it solved it for its own chip. [WikiChip interview](https://fuse.wikichip.org/news/2755/analog-ai-startup-mythic-to-compute-and-scale-in-flash/2) |
| Train elsewhere (GPU), then program the weights in | ✅ Confirmed | Trained in normal tools like PyTorch, then quantized to 8 bits and compiled into a binary that programs the chip. [Mythic workflow](https://mythic.ai/technology/mythic-ai-workflow/) |
| (Not claimed, but useful) Mythic is still alive | ✅ | Raised $125M in Dec 2025. CEO Taner Ozcelik. [Business Wire](https://www.businesswire.com/news/home/20251217546249/en/) |

### General hardware facts

| Claim | Verdict | Notes and source |
|---|---|---|
| Analog inference chips ~10–100x more energy-efficient than GPUs | 🟡 Partly right | IBM's real 14 nm chip (2023) was "roughly 14x" better per watt than comparable digital systems, an estimate on one benchmark. 100x figures are projections (IBM 2018, Mythic 2025). So 10x is backed by hardware; 100x is still a promise. [IBM blog](https://research.ibm.com/blog/analog-ai-chip-low-power), [Nature 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10447234) |
| Flash endurance 10k–100k cycles | ✅ Confirmed | NOR flash 1e4–1e6. A 40 nm embedded flash (SST/UMC) is qualified for 100,000 cycles. [Review table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11618178/table/Tab2), [Circuit Cellar](https://circuitcellar.com/tech-news/product-news/sst-and-umc-qualify-flash-tech-on-40-nm-process/) |
| RRAM ~1e6–1e9 cycles | 🟡 Partly right | Lab records reach 1e12 (Samsung). But shipping embedded RRAM is usually rated much lower, around flash levels. The range depends heavily on whether you mean lab or product. [Review table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11618178/table/Tab2) |
| PCM ~1e8 cycles | ✅ Roughly right | Review table lists >1e7 for IBM/Macronix/SK hynix parts. |
| MRAM ~1e12+ cycles | ✅ Confirmed | Review table lists up to 1e16. |
| RRAM is commercial: Panasonic MCUs, TSMC | ✅ Confirmed | Panasonic mass-produced ReRAM microcontrollers in 2013. TSMC has RRAM "in real production" at 40 nm and 22 nm; Infineon uses it. [Panasonic](https://news.panasonic.com/global/press/en130730-2), [eeNews](https://www.eenewseurope.com/en/tsmc-offers-22nm-rram-taking-mram-on-to-16nm) |
| PCM drifts over time | ✅ Confirmed | Conductance drifts following a power law in time. [Review](https://arxiv.org/pdf/2206.08735) |
| RRAM up and down steps are uneven (asymmetric) | ✅ Confirmed | A known big problem for on-chip training. [Gokmen 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7054461), [arXiv 1712.05895](https://arxiv.org/pdf/1712.05895) |
| DRAM refresh every 64 ms | ✅ Confirmed | JEDEC standard; halved to 32 ms above 85 °C. [Wikipedia](https://en.wikipedia.org/wiki/RAM_refresh) |

### Circuit and training ideas

| Claim | Verdict | Notes and source |
|---|---|---|
| Analog grids can run backward (transpose) for backprop | ✅ Confirmed | Standard in the RPU paper and in circuit papers that flip the signal direction through the same crossbar. [Gokmen 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4954855), [Krestinskaya 2018](https://arxiv.org/pdf/1808.10631) |
| Current mirror as a ReLU | 🟡 Plausible, not directly sourced | A current mirror only passes current one way, so it naturally blocks negatives. That's textbook analog design. Published current-mode ReLUs exist ([UT Austin](https://repositories.lib.utexas.edu/items/c2153572-a645-4d14-814a-af4be6883d01)), but they use more than a bare mirror. Near zero current a plain mirror is slow and not very linear. SPICE should test this. |
| Asymmetric up/down updates are a known problem; Tiki-Taka is one fix | ✅ Confirmed | Tiki-Taka (Gokmen & Haensch 2020) splits each weight into a fast array A and a slow array C, and periodically transfers A into C. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7054461) |

## Is leo's combined design already out there?

| Piece of the design | Already published? |
|---|---|
| Capacitor collects small updates, then "overflows" into a plus/minus pair of long-term cells | **Yes, very close.** IBM 2018 did exactly this with PCM pairs. Tiki-Taka (2020) and CEA-Leti (2025) use the same "fast part + slow part" idea. |
| Using **flash** as the long-term pair, with "down" done by programming the minus cell up | Plus/minus flash pairs are standard in analog flash chips. I did **not** find a paper doing capacitor-to-flash overflow for on-chip training, but I didn't do a full patent search. |
| Heating a worn cell through its word line | **Yes**, Macronix 2012. |
| Comparator flags worn cells, copy to a spare, heal, recycle as the next spare | Spare rows and columns are standard in memory chips. I found no source combining spares with heat-healing in an analog AI chip. A Korean institute (ETRI) filed a 2024 US patent on managing cell wear in analog compute chips, but its visible claims are about spreading writes, not healing. [Application 18/971,506](https://insights.ipauthor.com/18971506.html) |
| No converters between layers during on-chip training | An active research topic ("ADC-less" designs, e.g. [HCiM](https://arxiv.org/pdf/2403.13577)). I found no shipping chip that trains this way. |
| Mythic's own training-on-analog patent | Exists: [US 12,373,687](https://patents.justia.com/patent/12373687) "Machine learning model training using an analog processor". It does forward and backward math in analog, but keeps weights and updates on the digital side. Assignee not confirmed from the page I could read. |

**Bottom line:** each piece exists somewhere; the particular combination may be new, but
only a professional patent search could say so. ❓

## The rough chip estimates

These were back-of-the-envelope numbers. Here's a sanity check of each.

| Estimate | Verdict | Reasoning |
|---|---|---|
| ~7.5 µm² per weight at 40 nm | 🟡 Plausible, probably optimistic | Two flash cells are tiny (well under 1 µm²). The capacitor needs maybe 1–3 µm² for tens of femtofarads. The hard part is the two charge pumps and trim cell: analog transistors are usually drawn bigger than minimum size so they match each other. That could easily push it to 15–40 µm². Real number needs a layout. |
| 10M weights ≈ 1.1 cm² | ✅ Arithmetic checks out | 10M × 7.6 µm² = 0.76 cm², plus ~40% for wiring and control ≈ 1.1 cm². But if the per-weight area is 2–5x bigger, so is the chip. For comparison, Mythic fits 80M weights with flash-only cells, so on-chip learning costs a lot of density. |
| 10–50 TOPS/W | 🟡 Plausible for running only, optimistic overall | Real analog chips today: IBM 12.4 TOPS/W, Mythic ~8 (both with converters). Removing converters could help a lot. But the 16-reading averaging filter cuts speed 16x, and learning adds pump and flash-write energy (flash writes need ~10 V). Expect lower when learning is on. |
| 0.05–0.2 W | 🟡 Plausible for running only | Consistent with the TOPS/W range at modest speed. Unknowns: leakage, bias currents for mirrors and comparators, and the flash write circuitry. |

## Things the design chat didn't mention (worth knowing)

1. **Flash can't erase one cell at a time.** Erase works on whole blocks. The plus/minus
   trick ("down" = program the minus cell up) avoids erasing during learning, but both
   cells eventually fill up. Then the whole block must be read out, erased, and
   rewritten. The design needs a plan for this.
2. **Flash writes are slow and use high voltage** (microseconds, ~10 V). That's fine for
   rare overflows, but it sets how often overflows can happen.
3. **The simulations use made-up physics numbers.** They show the design holds together
   on its own terms. Real proof needs SPICE with a real process kit, then a test chip.

## How this was checked

Each claim was searched on the web, and the paper, company page or patent record was
read where possible. Where only a news article was available, that is noted. Numbers
quoted above come from those pages. Nothing here was checked by a human chip engineer;
that is still the best next step.
