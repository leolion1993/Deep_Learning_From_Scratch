# Leak 35x slower (leo 2026-12-13)
Same as results_leak/ but leak median 0.0143 V/s (SPICE cell magnitude at 27 C), same log-normal sigma 0.5. Run with LEAKMED=0.0143.
Forgetting at this speed (no learning acts on an unused switch, so it is just leak vs latch):
- variant b (no latch): time to fall below the flip point = 0.39 V / leak: 2%/25%/50%/75%/98% = 10/19/27/38/76 s.
- variant a (latch x0.25, holds >= ~0.2 V/s away from the flip point): leak max ~0.04 V/s, so an unused ON switch never forgets.
