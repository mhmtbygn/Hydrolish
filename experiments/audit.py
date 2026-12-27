"""Raw-data audit: file parsing, clipping by class and condition."""
import json, sys
import numpy as np
from hydrolish import data
a, un = data.load(sys.argv[1])
print(len(a.names), "pairs; unparsed:", un)
print("lengths", a.lengths.min(), a.lengths.max(), a.lengths[a.lengths[:, 0] != a.lengths[:, 1]], (a.lengths.min()-460) % 250)
r = data.rail_counts(a.x)
print("pairs with rail samples", int((r.sum(1) > 0).sum()), "worst", r.max(), a.names[r.max(1).argmax()], "channels", (r > 0).sum(0))
for i in np.argsort(-r.max(1))[:24]:
    print(a.names[i], r[i], np.round(100 * r[i] / 240000, 3))
np.savez_compressed("results/archive.npz", x=a.x, layout=a.layout, condition=a.condition, flow=a.flow, state=a.state, names=a.names, lengths=a.lengths, rail=r)
