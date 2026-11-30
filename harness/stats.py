"""The lecturer's statistics, so every claim in Results passes `same`.

`same` (cliffs + ks, + cohen when eps>0) comes straight from lib/ezr.py.
`ranks` follows gloss6 (txt.github.io/seai26f/gloss6.html).
Harness code: used to SCORE treatments, never shown to them.
"""
from statistics import mean, median

from lib.ezr import cliffs, cohen, ks, same  # noqa: F401  (re-exported)


def ranks(d, big=True):
    """D = {treatment: [scores over repeats]}. Sort by median (best first);
    a new rank starts only when a treatment is not `same` as the one that
    opened the current rank. Returns {name: rank}; rank 0 = the winners.
    Equal medians are ordered by mean, so identical results sit together
    (with median alone, [100,100,90] could lead [100,100,100] and split it
    off from an identical [100,100,100] ahead of it)."""
    s = 1 if big else -1
    order = sorted(d, key=lambda k: (-s * median(d[k]), -s * mean(d[k])))
    out, r, lead = {}, 0, order[0]
    for k in order:
        if not same(d[lead], d[k]):
            r, lead = r + 1, k
        out[k] = r
    return out
