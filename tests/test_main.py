# SPDX-License-Identifier: MIT
"""Redo7 solver tests (TDD). Oracle = naive brute force / textbook DP written
independently here (no solver code). Covers known optima, seeded
cross-validation, MITM/dense/sparse/all-fit shapes, adversarial bounds,
and file-IO determinism."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import main


def brute(items, W):
    best = 0
    n = len(items)
    for mask in range(1 << n):
        tw = tv = 0
        for i in range(n):
            if mask & (1 << i):
                tw += items[i][0]
                tv += items[i][1]
        if tw <= W and tv > best:
            best = tv
    return best


def dp_cap(items, W):
    dp = [0] * (W + 1)
    for w, v in items:
        if v <= 0 or w > W:
            continue
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return max(dp)


def batch(cases):
    lines = [str(len(cases))]
    for items, W in cases:
        lines.append(f"{len(items)} {W}")
        lines += [f"{w} {v}" for w, v in items]
    return ("\n".join(lines) + "\n").encode()


def solve_batch(cases):
    out = main._solve_bytes(batch(cases)).decode()
    return [int(ln) for ln in out.splitlines() if ln.strip() != ""]


class TestKnown(unittest.TestCase):
    def test_brief_ex1(self):
        self.assertEqual(main.solve([(5, 10), (4, 40), (6, 30)], 10), 70)

    def test_brief_ex2_eleven_not_six(self):
        self.assertEqual(solve_batch([([(10, 100)], 5), ([(3, 5), (4, 6)], 7)]), [0, 11])

    def test_kit_ex3_vector(self):
        # Mirrors kit ex3-edges.in case for case; answers from its .out.
        kit_cases = [
            ([], 5),
            ([(1, 5), (2, 6)], 0),
            ([(4, 10), (9, 20)], 3),
            ([(8, 13), (9, 50)], 8),
            ([(2, 0), (3, 0), (1, 0)], 6),
            ([(5, 50), (3, 27), (3, 27)], 6),
            ([(3, 4)], 9),
            ([(1000000000000, 1000000000), (999999999999, 999999999),
              (1, 0), (77, 5)], 10 ** 18),
            ([(1000000000000, 3), (1000000000000, 2), (700000000000, 2),
              (800000000000, 1), (600000000000, 1)], 2500000000000),
        ]
        self.assertEqual(solve_batch(kit_cases),
                         [0, 0, 0, 13, 0, 54, 4, 2000000004, 6])

    def test_empty_and_zero(self):
        self.assertEqual(main.solve([], 0), 0)
        self.assertEqual(main.solve([], 10 ** 18), 0)
        self.assertEqual(main.solve([(1, 5)], 0), 0)
        self.assertEqual(main.solve([(5, 100)], 4), 0)

    def test_greedy_loses_and_unbounded_would_win(self):
        # best ratio first loses: (6,60),(5,50)x? classic: W=10 (6,7),(5,6),(5,6) -> 12
        self.assertEqual(main.solve([(6, 7), (5, 6), (5, 6)], 10), 12)
        # taking twice would win but 0/1: W=6 (3,5) twice would be 10, once is 5
        self.assertEqual(main.solve([(3, 5)], 6), 5)

    def test_all_fit(self):
        items = [(10 ** 12, 10 ** 9), (999999999999, 999999999), (1, 0)]
        self.assertEqual(main.solve(items, 3 * 10 ** 12), 1999999999)

    def test_exact_fit_inclusive(self):
        self.assertEqual(main.solve([(4, 9)], 4), 9)
        self.assertEqual(main.solve([(2, 3), (2, 4)], 4), 7)


class TestCrossValidation(unittest.TestCase):
    def test_bruteforce_seeded(self):
        rng = random.Random(77)
        for trial in range(300):
            n = rng.randint(0, 14)
            W = rng.randint(0, 60)
            items = [(rng.randint(1, 40), rng.randint(0, 100)) for _ in range(n)]
            with self.subTest(trial=trial, n=n, W=W):
                self.assertEqual(main.solve(items, W), brute(items, W))

    def test_dp_cap_seeded(self):
        rng = random.Random(99)
        for trial in range(40):
            n = rng.randint(40, 80)
            W = rng.randint(200, 500)
            items = [(rng.randint(1, W), rng.randint(0, 10 ** 6)) for _ in range(n)]
            with self.subTest(trial=trial):
                self.assertEqual(main.solve(items, W), dp_cap(items, W))

    def test_value_dp_seeded(self):
        rng = random.Random(5)
        for trial in range(40):
            n = rng.randint(40, 80)
            items = [(rng.randint(10 ** 8, 10 ** 12), rng.randint(0, 10)) for _ in range(n)]
            W = sum(w for w, _ in items) * 3 // 10
            with self.subTest(trial=trial):
                # independent value DP
                tot = sum(v for _, v in items)
                INF = 10 ** 30
                dp = [INF] * (tot + 1)
                dp[0] = 0
                for w, v in items:
                    for c in range(tot - v, -1, -1):
                        nw = dp[c] + w
                        if nw < dp[c + v]:
                            dp[c + v] = nw
                want = max(c for c in range(tot + 1) if dp[c] <= W)
                self.assertEqual(main.solve(items, W), want)

    def test_mitm_seeded(self):
        rng = random.Random(11)
        for n in (26, 28, 30):
            items = [(rng.randint(10 ** 11, 10 ** 12), rng.randint(10 ** 8, 10 ** 9)) for _ in range(n)]
            W = sum(w for w, _ in items) // 2
            got = main.solve(items, W)
            # frontier oracle (independent, sorted-set merge shape)
            fr = {(0, 0)}
            for w, v in items:
                fr = fr | {(a + w, b + v) for a, b in fr if a + w <= W}
                keep, bv = set(), -1
                for a, b in sorted(fr):
                    if b > bv:
                        keep.add((a, b)); bv = b
                fr = keep
            want = max(b for _, b in fr)
            self.assertEqual(got, want, f"mitm n={n}")

    def test_mitm_equal_ratio(self):
        rng = random.Random(3)
        items = [(rng.randint(10 ** 11, 10 ** 12), rng.randint(10 ** 11, 10 ** 12) // 1000) for _ in range(30)]
        W = sum(w for w, _ in items) // 2
        fr = {(0, 0)}
        for w, v in items:
            fr = fr | {(a + w, b + v) for a, b in fr if a + w <= W}
            keep, bv = set(), -1
            for a, b in sorted(fr):
                if b > bv:
                    keep.add((a, b)); bv = b
            fr = keep
        self.assertEqual(main.solve(items, W), max(b for _, b in fr))

    def test_dense(self):
        rng = random.Random(2026)
        items = []
        for _ in range(150):
            w = rng.randint(1, 4000)
            items.append((w, w + 800 + rng.randint(-5, 5)))
        self.assertEqual(main.solve(items, 8000), dp_cap(items, 8000))

    def test_sparse_usable(self):
        rng = random.Random(4)
        usable = [(rng.randint(1, 4000), rng.randint(0, 10 ** 9)) for _ in range(250)]
        heavy = [(rng.randint(4001, 10 ** 12), rng.randint(0, 10 ** 9)) for _ in range(500)]
        items = usable + heavy
        rng.shuffle(items)
        self.assertEqual(main.solve(items, 4000), dp_cap(usable, 4000))

    def test_smallW_many(self):
        rng = random.Random(8)
        items = [(rng.randint(1, 60), rng.randint(0, 10 ** 9)) for _ in range(3000)]
        self.assertEqual(main.solve(items, 60), dp_cap([it for it in items if it[0] <= 60], 60))

    def test_allfit_mixed_heavy(self):
        rng = random.Random(9)
        light = [(rng.randint(1, 10 ** 8), rng.randint(0, 10 ** 9)) for _ in range(200)]
        heavy = [(rng.randint(9 * 10 ** 11, 10 ** 12), rng.randint(0, 10 ** 9)) for _ in range(50)]
        items = light + heavy
        rng.shuffle(items)
        want = sum(v for w, v in items if w <= 9 * 10 ** 11)
        self.assertEqual(main.solve(items, 9 * 10 ** 11), want)


class TestAdversarial(unittest.TestCase):
    def test_cap_boundary_cells(self):
        # n*(W+1) near 2,000,000 bound shape: n=2000, W=999 -> textbook DP oracle
        rng = random.Random(21)
        items = [(rng.randint(1, 999), rng.randint(0, 1000)) for _ in range(200)]
        self.assertEqual(main.solve(items, 999), dp_cap(items, 999))

    def test_grouped_duplicates_truncation(self):
        # many identical-weight items; keeping only W//w best is exact
        items = [(2, v) for v in range(1, 200)] + [(3, 50)]
        self.assertEqual(main.solve(items, 10), dp_cap(items, 10))

    def test_zero_and_huge_mix(self):
        items = [(1, 0), (10 ** 12, 10 ** 9), (10 ** 12, 10 ** 9 - 1), (5, 7)]
        self.assertEqual(main.solve(items, 10 ** 12), 10 ** 9)

    def test_equal_items(self):
        self.assertEqual(main.solve([(3, 27), (3, 27), (5, 50)], 6), 54)

    def test_value_boundary_small_values(self):
        rng = random.Random(31)
        items = [(rng.randint(10 ** 9, 10 ** 12), rng.randint(1, 4)) for _ in range(300)]
        W = sum(w for w, _ in items) * 3 // 10
        tot = sum(v for _, v in items)
        INF = 10 ** 30
        dp = [INF] * (tot + 1); dp[0] = 0
        for w, v in items:
            for c in range(tot - v, -1, -1):
                if dp[c] + w < dp[c + v]:
                    dp[c + v] = dp[c] + w
        want = max(c for c in range(tot + 1) if dp[c] <= W)
        self.assertEqual(main.solve(items, W), want)


class TestFileIO(unittest.TestCase):
    def test_solve_bytes_deterministic_and_trailing_lf(self):
        data = batch([([(5, 10), (4, 40), (6, 30)], 10), ([], 5)])
        a = main._solve_bytes(data)
        b = main._solve_bytes(data)
        self.assertEqual(a, b)
        self.assertEqual(a, b"70\n0\n")

    def test_empty_input(self):
        self.assertEqual(main._solve_bytes(b""), b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
