# neuron.py - ONE switch neuron, built only from leo's 6 rules.
#
#   1. 100 input lines, each with one on/off switch.
#   2. Lines are wired evenly across the data points. At start only
#      1 switch per data point is on; the rest are off.
#   3. Core = capacitor. Charge comes from lines that get a signal
#      AND have their switch on.
#   4. Comparator fires the single output when the core passes the
#      threshold. The core then resets.
#   5. Threshold = fixed base voltage + small threshold capacitor.
#      Each fire adds charge to it; it leaks back toward the base
#      when quiet (never below base).
#   6. The core capacitor leaks between inputs.
#
# No learning. Nothing else.

# ------------------------------------------------------------------
# OPEN NUMBERS (placeholders - leo has not chosen these yet)
# ------------------------------------------------------------------
NUM_LINES        = 100   # rule 1 (fixed by leo)
CHARGE_PER_LINE  = 1.0   # charge one active, switched-on line adds per tick
CORE_LEAK        = 0.9   # core keeps 90% of its charge each tick (loses 10%)
BASE_THRESHOLD   = 3.0   # fixed base voltage of the comparator
THRESHOLD_STEP   = 1.0   # charge added to the threshold cap on each fire
THRESHOLD_LEAK   = 0.8   # threshold cap keeps 80% of its extra charge each tick
# Time step: 1 "tick". Each tick, every data point is either 1 (signal) or 0 (none).
# Shared lines (more than 100 data points): the line gets a signal if ANY of its
# data points has a signal.
# ------------------------------------------------------------------


def wire_lines(num_points):
    """Rule 2: wire the 100 lines evenly across the data points.
    Returns:
      points_on_line[i] = list of data points that line i listens to
      switch_on[i]      = True/False for line i's switch
    """
    points_on_line = []
    for line in range(NUM_LINES):
        if num_points <= NUM_LINES:
            # several lines per point, e.g. 4 points -> lines 0-24 = point 0
            points_on_line.append([line * num_points // NUM_LINES])
        else:
            # several points per line, e.g. 200 points -> 2 points per line
            points_on_line.append([p for p in range(num_points)
                                   if p * NUM_LINES // num_points == line])

    # Only the FIRST line of each data point starts with its switch on.
    switch_on = [False] * NUM_LINES
    already_on = set()
    for line in range(NUM_LINES):
        point = points_on_line[line][0]
        if point not in already_on:
            switch_on[line] = True
            already_on.add(point)
    return points_on_line, switch_on


class Neuron:
    def __init__(self, num_points):
        self.points_on_line, self.switch_on = wire_lines(num_points)
        self.core = 0.0             # core capacitor charge
        self.threshold_extra = 0.0  # threshold capacitor charge (on top of base)

    def threshold(self):
        return BASE_THRESHOLD + self.threshold_extra

    def tick(self, data):
        """One time step. data = list of 0/1, one per data point.
        Returns True if the neuron fired."""
        # Rule 6: core leaks.  Rule 5: threshold cap leaks toward base.
        self.core = self.core * CORE_LEAK
        self.threshold_extra = self.threshold_extra * THRESHOLD_LEAK

        # Rule 3: add charge from lines with a signal AND switch on.
        for line in range(NUM_LINES):
            signal = any(data[p] == 1 for p in self.points_on_line[line])
            if signal and self.switch_on[line]:
                self.core = self.core + CHARGE_PER_LINE

        # (saved only so the demo can print them)
        self.core_checked = self.core
        self.threshold_checked = self.threshold()

        # Rule 4: comparator. Rule 5: each fire charges the threshold cap.
        if self.core >= self.threshold():
            self.core = 0.0
            self.threshold_extra = self.threshold_extra + THRESHOLD_STEP
            return True
        return False
