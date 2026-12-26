#!/usr/bin/env python3
"""Q2b. Is the golden turn uniquely the most even at every count, or tied by other noble turns? Reader C.
Worst largest/smallest gap over every n in 2..N, high precision on the reported value."""
import math
import numpy as np
PHI = (1 + 5 ** .5) / 2
def worst(t, upto):
    w = 0.0
    for n in range(2, upto + 1):
        p = np.sort((np.arange(n) * t) % 1.0); g = np.diff(np.append(p, p[0] + 1)); w = max(w, g.max() / g.min())
    return w
for name, t in [("golden 2-phi", 2 - PHI), ("noble [0;3,1,1,..]", 1 / (3 + 1 / PHI)),
                ("noble [0;2,2,1,1,..]", 1 / (2 + 1 / (2 + 1 / PHI))), ("noble [0;5,1,1,..]", 1 / (5 + 1 / PHI))]:
    print(f"{name:22s} worst ratio to n=5000: {worst(t, 5000):.10f}")
print(f"phi^2 = {PHI**2:.10f}")
