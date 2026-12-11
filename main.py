# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack (py3.13 stdlib): /input -> /output. Per case pick by
RULES bounds: all-fit, cap DP, value DP, MITM (n<=30), BnB, SWAR packed."""
import os as O


def _mg(fw, fv, cw, cv):
    ow, ov, i, j, nf, nc, b = [], [], 0, 0, len(fw), len(cv), -1
    while i < nf or j < nc:
        if j >= nc or (i < nf and fw[i] < cw[j]):
            w, v = fw[i], fv[i]
            i += 1
        elif i >= nf or cw[j] < fw[i]:
            w, v = cw[j], cv[j]
            j += 1
        else:
            w = fw[i]
            v = fv[i] if fv[i] >= cv[j] else cv[j]
            i += 1
            j += 1
        if v > b:
            ow.append(w)
            ov.append(v)
            b = v
    return ow, ov


def _fr(it, W):
    fw, fv = [0], [0]
    for w, v in it:
        cw, cv = [], []
        for a, b in zip(fw, fv):
            nw = a + w
            if nw <= W:
                cw.append(nw)
                cv.append(b + v)
        fw, fv = _mg(fw, fv, cw, cv)
    return fw, fv


def _mm(u, W):
    from bisect import bisect_right as br
    m = len(u) // 2
    aw, av = _fr(u[:m], W)
    bw, bv = _fr(u[m:], W)
    best = 0
    for w, v in zip(aw, av):
        j = br(bw, W - w)
        if j:
            c = v + bv[j - 1]
            if c > best:
                best = c
    return best


def _dc(it, W):
    dp = [0] * (W + 1)
    hi = 0
    for w, v in it:
        hi += w
        if hi > W:
            hi = W
        for c in range(hi, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return max(dp)


def _dv(it, W, tv):
    dp = [W + 1] * (tv + 1)
    dp[0] = 0
    hi = 0
    for w, v in it:
        hi += v
        for c in range(hi - v, -1, -1):
            nw = dp[c] + w
            if nw < dp[c + v]:
                dp[c + v] = nw
    for c in range(tv, -1, -1):
        if dp[c] <= W:
            return c
    return 0


def _tc(u, W):
    g = {}
    for w, v in u:
        g.setdefault(w, []).append(v)
    out = []
    for w, vs in g.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        out.extend((w, v) for v in vs)
    return out


def _pk(it, W, tv):
    L = W + 1
    bits = max(16, tv.bit_length() + 8)
    bits = (bits + 7) // 8 * 8
    if L * bits > 4_000_000 or tv > (1 << (bits - 2)) - 1:
        return None
    mask = (1 << bits) - 1
    unit = ((1 << (bits * L)) - 1) // mask
    mid = (1 << (bits - 1)) * unit
    full = mask * unit
    dp = 0
    hi = 0
    for w, v in it:
        hi += w
        if hi > W:
            hi = W
        cand = ((dp << (bits * w)) + v * unit) & full
        cand &= full ^ ((1 << (bits * w)) - 1)
        gt = ((cand + mid) - dp) & mid
        sel = gt - (gt >> (bits - 1))
        dp ^= (cand ^ dp) & sel
    raw = dp.to_bytes(bits * L // 8, "little")
    s = bits // 8
    if s == 4:
        return max(memoryview(raw).cast("I"))
    if s == 8:
        return max(memoryview(raw).cast("Q"))
    best = 0
    for c in range(L):
        x = int.from_bytes(raw[c * s:c * s + s], "little")
        if x > best:
            best = x
    return best


def _bb(u, W, budget):
    from bisect import bisect_right as br
    od = sorted(u, key=lambda t: t[1] / t[0], reverse=True)
    ch = True
    while ch:
        ch = False
        for i in range(len(od) - 1):
            a, b = od[i], od[i + 1]
            if a[1] * b[0] < b[1] * a[0]:
                od[i], od[i + 1] = b, a
                ch = True
    n = len(od)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i, (w, v) in enumerate(od):
        pw[i + 1] = pw[i] + w
        pv[i + 1] = pv[i] + v
    tw = t2 = 0
    for w, v in od:
        if tw + w <= W:
            tw += w
            t2 += v
    best = t2
    sv = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        sv[i] = sv[i + 1] + od[i][1]

    def dfs(i, cw, cv):
        nonlocal best, budget
        budget -= 1
        if budget < 0:
            return False
        if i == n:
            if cv > best:
                best = cv
            return True
        if cv + sv[i] <= best:
            return True
        rem = W - cw
        a = br(pw, rem + pw[i], i, n + 1) - 1
        bound = cv + pv[a] - pv[i]
        if a < n and rem > pw[a] - pw[i]:
            bound += (rem - (pw[a] - pw[i])) * od[a][1] // od[a][0]
        if bound <= best:
            return True
        if cw + od[i][0] > W:
            return dfs(i + 1, cw, cv)
        if not dfs(i + 1, cw + od[i][0], cv + od[i][1]):
            return False
        return dfs(i + 1, cw, cv)

    return best if dfs(0, 0, 0) else None


def _opt(u, W, tw, tv):
    if not u:
        return 0
    if tw <= W:
        return tv
    n = len(u)
    cc = n * (W + 1)
    vc = n * (tv + 1)
    cap = cc <= vc
    if (cc if cap else vc) <= 20_000:
        if cap:
            return _dc(_tc(u, W) if n > 8 * (W + 1) else u, W)
        return _dv(u, W, tv)
    if cap and n > 4 * (W + 1):
        return _dc(_tc(u, W), W)
    if n <= 30:
        return _mm(u, W)
    if n <= 600:
        if cap and cc > 300_000 and tv <= cc:
            got = _pk(_tc(u, W), W, tv)
            if got is not None:
                return got
        cells = cc if cap else vc
        got = _bb(u, W, min(120_000, max(6_000, cells // 12)))
        if got is not None:
            return got
    if cap and cc <= 2_000_000:
        it = _tc(u, W) if n > 2 * (W + 1) else u
        got = _pk(it, W, tv)
        if got is not None:
            return got
        return _dc(it, W)
    if not cap and vc <= 2_000_000:
        return _dv(u, W, tv)
    if cc <= 20_000_000:
        return _dc(_tc(u, W), W)
    if vc <= 20_000_000:
        return _dv(u, W, tv)
    return _fr(u, W)[1][-1]


def solve(items, W):
    u, tw, tv = [], 0, 0
    for w, v in items:
        if v > 0 and w <= W:
            u.append((w, v))
            tw += w
            tv += v
    return _opt(u, W, tw, tv)


def _solve_bytes(data):
    if not data:
        return b""
    nums = list(map(int, data.split()))
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        u, tw, tv = [], 0, 0
        ap = u.append
        for i in range(idx, idx + 2 * n, 2):
            w = nums[i]
            v = nums[i + 1]
            if v > 0 and w <= W:
                ap((w, v))
                tw += w
                tv += v
        idx += 2 * n
        out.append(str(_opt(u, W, tw, tv)))
    return ("\n".join(out) + "\n").encode()


def main():
    inp = O.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = O.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in O.listdir(inp) if f.endswith(".in"))
    except FileNotFoundError:
        names = []
    O.makedirs(outp, exist_ok=True)
    for name in names:
        with open(O.path.join(inp, name), "rb") as fh:
            result = _solve_bytes(fh.read())
        with open(O.path.join(outp, name[:-3] + ".out"), "wb") as fh:
            fh.write(result)


if __name__ == "__main__":
    main()
