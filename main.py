# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver (Python 3.13, stdlib only).

Reads the single batch file in the input dir, writes one optimal value
per case to the output dir. Dispatch per case follows the four bounds
in RULES.txt: all-fit sum, meet-in-the-middle for n <= 30, bit-packed
(SWAR) capacity/value DP when the cell count is small, branch-and-bound
with an integer fractional bound otherwise.

SWAR: one lane per capacity (or value).  Lane width = value bits + 1
guard bit on top.  Stored lane values stay below the guard, and the
guard bit is set in (x | G) - y exactly where x_lane >= y_lane (no
borrow can cross a lane because both operands' lanes fit below the
guard plus one added item value, kept in range by the width choice).
The guard bits are smeared down their lanes with shifts summing to
lane_width-1 (max displacement < lane width, so no cross-lane bleed),
giving a per-lane selection mask for the elementwise max.
"""
import os
from bisect import bisect_right


def _frontier(items, cap):
    """Pareto frontier (weight, value) pairs from subsets of items."""
    pts = [(0, 0)]
    for w, v in items:
        pts += [(a + w, b + v) for a, b in pts if a + w <= cap]
        pts.sort()
        keep = []
        bv = -1
        for a, b in pts:
            if b > bv:
                keep.append((a, b))
                bv = b
        pts = keep
    return pts


def _mitm(items, W):
    h = len(items) // 2
    left = _frontier(items[:h], W)
    right = _frontier(items[h:], W)
    rw = [w for w, _ in right]
    best = 0
    for w, v in left:
        i = bisect_right(rw, W - w) - 1
        if i >= 0 and v + right[i][1] > best:
            best = v + right[i][1]
    return best


def _shifts(width):
    """Shift sizes summing to width-1, each <= bits filled so far."""
    out = []
    filled = 1
    remain = width - 1
    while remain > 0:
        s = min(filled, remain)
        out.append(s)
        filled += s
        remain -= s
    return out


def _repeat(word, bits, nlanes):
    total = bits * nlanes
    pat = word
    cur = bits
    while cur < total:
        pat |= pat << cur
        cur <<= 1
    return pat & ((1 << total) - 1)


def _swar_cap(items, W, sum_v):
    # candidate lanes reach dp_lane + v <= 2*sum_v; width covers that
    bits = (2 * sum_v).bit_length() + 1
    lane = (1 << bits) - 1
    nlanes = W + 1
    gpat = _repeat(1 << (bits - 1), bits, nlanes)
    keep = (1 << (bits * nlanes)) - 1
    ones = _repeat(1, bits, nlanes)
    sh = _shifts(bits)
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * bits)) & keep
        ge = (((dp | gpat) - cand) & gpat)
        m = ge
        for s in sh:
            m |= m >> s
        m &= keep
        dp = (dp & m) | (cand & ~m)
    best = 0
    d = dp
    for _ in range(W + 1):
        val = d & lane
        if val > best:
            best = val
        d >>= bits
    return best


def _swar_val(items, W, sum_v, sum_w):
    # lanes hold weights; candidates reach 2*(sum_w+1) + sum_w
    bits = (4 * sum_w + 4).bit_length() + 1
    lane = (1 << bits) - 1
    nlanes = sum_v + 1
    gpat = _repeat(1 << (bits - 1), bits, nlanes)
    keep = (1 << (bits * nlanes)) - 1
    sh = _shifts(bits)
    dp = 0
    for k in range(1, nlanes):
        dp |= (sum_w + 1) << (k * bits)
    ones = _repeat(1, bits, nlanes)
    inf_pat = _repeat(sum_w + 1, bits, nlanes)
    for w, v in items:
        shv = v * bits
        cand = ((dp + w * ones) << shv) & keep
        cand |= inf_pat & ((1 << shv) - 1) if shv else 0
        ge = (((cand | gpat) - dp) & gpat)
        m = ge
        for s in sh:
            m |= m >> s
        m &= keep
        dp = (dp & m) | (cand & ~m)
    best = 0
    d = dp
    for val in range(nlanes):
        if (d & lane) <= W:
            best = val
        d >>= bits
    return best


def _bnb(items, W):
    its = sorted(items, key=lambda t: t[1] / t[0], reverse=True)
    n = len(its)
    tw = tv = 0
    for w, v in its:
        if tw + w <= W:
            tw += w
            tv += v
    best = tv
    stack = [(0, W, 0)]
    while stack:
        i, rem, cv = stack.pop()
        b = cv
        r = rem
        j = i
        while j < n and its[j][0] <= r:
            r -= its[j][0]
            b += its[j][1]
            j += 1
        if j < n and r:
            b += (r * its[j][1]) // its[j][0]
        if b <= best:
            continue
        if i >= n:
            best = cv
            continue
        w, v = its[i]
        stack.append((i + 1, rem, cv))
        if w <= rem:
            stack.append((i + 1, rem - w, cv + v))
    return best


def _top_per_weight(items, W):
    groups = {}
    for w, v in items:
        groups.setdefault(w, []).append(v)
    out = []
    for w, vs in groups.items():
        vs.sort(reverse=True)
        out += [(w, v) for v in vs[: (W // w) + 1]]
    return out


def solve(items, W):
    usable = []
    sum_w = 0
    sum_v = 0
    for w, v in items:
        if v > 0 and w <= W:
            usable.append((w, v))
            sum_w += w
            sum_v += v
    if not usable:
        return 0
    if sum_w <= W:
        return sum_v
    n = len(usable)
    if n <= 30:
        return _mitm(usable, W)
    # branch-and-bound first for mid-size cases: its fractional bound
    # prunes these shapes far faster than any DP table (measured).
    if n <= 600:
        return _bnb(usable, W)
    if W <= 4_000_000:
        grp = _top_per_weight(usable, W)
        if len(grp) * (W + 1) <= 2_000_000:
            return _swar_cap(grp, W, sum(v for _, v in grp))
    if sum_v <= 4_000_000 and n * (sum_v + 1) <= 2_000_000:
        return _swar_val(usable, W, sum_v, sum_w)
    if W <= 4_000_000:
        grp = _top_per_weight(usable, W)
        if len(grp) * (W + 1) <= 16_000_000:
            return _swar_cap(grp, W, sum(v for _, v in grp))
    return max(v for _, v in _frontier(usable, W))


def _solve_bytes(data):
    if not data:
        return b""
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        if p >= len(nums):
            break
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        for _ in range(n):
            items.append((nums[p], nums[p + 1]))
            p += 2
        out.append(str(solve(items, W)))
    return ("\n".join(out) + ("\n" if out else "")).encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    ans = _solve_bytes(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "wb") as f:
        f.write(ans)


if __name__ == "__main__":
    main()
