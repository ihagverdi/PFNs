import math
from bisect import bisect_left
from statistics import NormalDist

import pytest
import torch
from pfns.model import bar_distribution

from pytest import approx


def test_cdf_out_of_bounds():
    logits = torch.tensor([0.05, 0.05, 0.1, 0.3, 0.5]).log()
    d = bar_distribution.BarDistribution(
        borders=torch.tensor([0.0, 1.0, 2.0, 2.5, 4.0, 6.0])
    )

    # outside range
    assert d.cdf(logits, torch.tensor([-1.0]))[0].item() == approx(0.0)
    assert d.cdf(logits, torch.tensor([7.0]))[0].item() == approx(1.0)

    # on borders
    assert d.cdf(logits, torch.tensor([0.0]))[0].item() == approx(0.0)
    assert d.cdf(logits, torch.tensor([1.0]))[0].item() == approx(0.05)
    assert d.cdf(logits, torch.tensor([2.5]))[0].item() == approx(0.2)
    assert d.cdf(logits, torch.tensor([6.0]))[0].item() == approx(1.0)

    # inside bucket
    assert d.cdf(logits, torch.tensor([1.5]))[0].item() == approx(0.075)


def test_move_to_larger():
    logits = torch.arange(99).float()
    old_d = bar_distribution.BarDistribution(borders=torch.linspace(0, 1, 100))
    new_d = bar_distribution.BarDistribution(borders=torch.linspace(-1, 2, 1000))
    new_logits = old_d.get_probs_for_different_borders(logits, new_d.borders).log()
    assert old_d.median(logits).item() == approx(new_d.median(new_logits).item())
    assert old_d.mean(logits).item() == approx(new_d.mean(new_logits).item(), abs=1e-4)


def test_average_bar_distributions_into_different_one():
    num_bars = [100, 80, 10, 5]
    logits = [torch.arange(nb - 1).float() for nb in num_bars]
    bar_dists = [
        bar_distribution.BarDistribution(borders=torch.linspace(-1, -0.5, num_bars[0])),
        bar_distribution.BarDistribution(borders=torch.linspace(0, 2, num_bars[1])),
        bar_distribution.BarDistribution(borders=torch.linspace(1, 3, num_bars[2])),
        bar_distribution.BarDistribution(borders=torch.linspace(2, 3, num_bars[3])),
    ]

    new_d = bar_distribution.BarDistribution(borders=torch.linspace(-1, 2, 100))
    new_logits = new_d.average_bar_distributions_into_this(bar_dists, logits)

    assert new_d.cdf(new_logits, torch.tensor([-1.0])).item() == approx(0.0)
    assert new_d.cdf(new_logits, torch.tensor([0.0])).item() == approx(0.25)
    assert new_d.cdf(new_logits, torch.tensor([3.0])).item() == approx(1.0)

    new_small_d = bar_distribution.BarDistribution(borders=torch.linspace(-1, 2, 10))
    new_small_logits = new_small_d.average_bar_distributions_into_this(
        bar_dists, logits
    )

    assert new_small_d.cdf(new_small_logits, torch.tensor([-1.0])).item() == approx(0.0)
    assert new_small_d.cdf(new_small_logits, torch.tensor([0.0])).item() == approx(0.25)
    assert new_small_d.cdf(new_small_logits, torch.tensor([2.0])).item() == approx(1.0)
    pos = torch.tensor([new_small_d.borders[-2]])
    assert new_small_d.cdf(new_small_logits, pos).item() == approx(
        sum([bd.cdf(l, pos)[0].item() for bd, l in zip(bar_dists, logits)]) / 4
    )


def test_entropy():
    prob = torch.tensor([0.1, 0.2, 0.3, 0.4])
    d = bar_distribution.BarDistribution(borders=torch.linspace(0, 1, 5))
    logits = prob.log()
    # Manual: H = -sum p * log(p/width) = -sum p log p + sum p log width
    widths = d.borders[1:] - d.borders[:-1]
    manual = -(prob * prob.log()).sum() + (prob * widths.log()).sum()
    val = d.entropy(logits)
    assert val.item() == approx(manual.item(), abs=1e-6)


def test_entropy_full_support():
    # Use three buckets so we have two half-normals and one interior uniform
    borders = torch.tensor([-1.0, 0.0, 1.0, 3.0])
    d = bar_distribution.FullSupportBarDistribution(borders=borders)
    prob = torch.tensor([0.2, 0.5, 0.3])
    logits = prob.log()
    # Component entropies: left/right half-normal at scales set by bucket widths
    left_hn = d.halfnormal_with_p_weight_before(d.bucket_widths[0])
    right_hn = d.halfnormal_with_p_weight_before(d.bucket_widths[-1])
    H_components = torch.tensor(
        [
            left_hn.entropy(),
            torch.log(
                d.bucket_widths[1]
            ),  # no negation needed as bucket_widths = 1/prob
            right_hn.entropy(),
        ]
    )
    manual = (prob * (-prob.log() + H_components)).sum()
    val = d.entropy(logits)
    assert val.item() == approx(manual.item(), abs=1e-6)


# FullSupportBarDistribution against a float64 closed-form reference of the density
# that `forward` (the training loss) defines: inner buckets (b[i], b[i+1]] are
# uniform, the left tail is Y = b[1] - Z and the right tail is Y = b[-2] + Z, with
# Z ~ HalfNormal(s) and s = bucket_width / HalfNormal(1).icdf(0.5).

FS_BORDERS = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]  # outer widths 2 and 1
SPREAD = [0.3, 0.1, 0.1, 0.1, 0.1, 0.3]
LEFT_HEAVY = [0.9, 0.02, 0.02, 0.02, 0.02, 0.02]
RIGHT_HEAVY = [0.02, 0.02, 0.02, 0.02, 0.02, 0.9]
PROBS = {"spread": SPREAD, "left_heavy": LEFT_HEAVY, "right_heavy": RIGHT_HEAVY}
probs_param = pytest.mark.parametrize("probs", PROBS.values(), ids=list(PROBS))

STD_NORMAL = NormalDist()


def _phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _upper(x):  # P(N(0, 1) > x)
    return 0.5 * math.erfc(x / math.sqrt(2))


class FullSupportReference:
    def __init__(self, logits, borders=FS_BORDERS):
        self.p = torch.softmax(torch.as_tensor(logits).double(), -1).tolist()
        self.b = list(borders)
        self.K = len(self.b) - 1
        self.w = [hi - lo for lo, hi in zip(self.b[:-1], self.b[1:])]
        q75 = STD_NORMAL.inv_cdf(0.75)
        self.s_left = self.w[0] / q75
        self.s_right = self.w[-1] / q75
        self.cum = [0.0]
        for p in self.p:
            self.cum.append(self.cum[-1] + p)

    def bucket(self, y):
        return min(max(bisect_left(self.b, y) - 1, 0), self.K - 1)

    def density(self, y):
        k = self.bucket(y)
        if k == 0:
            s = self.s_left
            return self.p[0] * 2 / s * _phi((self.b[1] - y) / s)
        if k == self.K - 1:
            s = self.s_right
            return self.p[-1] * 2 / s * _phi((y - self.b[-2]) / s)
        return self.p[k] / self.w[k]

    def cdf(self, y):
        if y <= self.b[1]:
            return self.p[0] * 2 * _upper((self.b[1] - y) / self.s_left)
        if y > self.b[-2]:
            return 1 - self.p[-1] * 2 * _upper((y - self.b[-2]) / self.s_right)
        k = self.bucket(y)
        return self.cum[k] + self.p[k] * (y - self.b[k]) / self.w[k]

    def quantile(self, q):
        if q <= self.p[0]:
            return self.b[1] + self.s_left * STD_NORMAL.inv_cdf(q / (2 * self.p[0]))
        if q > self.cum[-2]:
            u = (1 - q) / (2 * self.p[-1])
            return self.b[-2] - self.s_right * STD_NORMAL.inv_cdf(u)
        k = next(k for k in range(1, self.K - 1) if q <= self.cum[k + 1])
        return self.b[k] + self.w[k] * (q - self.cum[k]) / self.p[k]

    def ei(self, f):
        """E[(Y - f)^+], integrated bucket by bucket."""
        total = 0.0
        for k in range(self.K):
            lo, hi = self.b[k], self.b[k + 1]
            if k == 0:  # E[(c - Z)^+] with c = b[1] - f
                c, s = self.b[1] - f, self.s_left
                v = 0.0
                if c > 0:
                    v = c * (1 - 2 * _upper(c / s)) - 2 * s * (_phi(0.0) - _phi(c / s))
            elif k == self.K - 1:  # E[(Z - c)^+] with c = f - b[-2]
                c, s = f - self.b[-2], self.s_right
                if c >= 0:
                    v = 2 * (s * _phi(c / s) - c * _upper(c / s))
                else:
                    v = s * math.sqrt(2 / math.pi) - c
            elif f <= lo:
                v = (lo + hi) / 2 - f
            elif f >= hi:
                v = 0.0
            else:
                v = (hi - f) ** 2 / (2 * (hi - lo))
            total += self.p[k] * v
        return total

    def moments(self):
        """(E[Y], E[Y^2])."""
        ez = math.sqrt(2 / math.pi)  # E[Z] / s
        m1 = m2 = 0.0
        for k in range(self.K):
            lo, hi = self.b[k], self.b[k + 1]
            if k == 0:
                a, s = self.b[1], self.s_left
                e1, e2 = a - s * ez, a * a - 2 * a * s * ez + s * s
            elif k == self.K - 1:
                a, s = self.b[-2], self.s_right
                e1, e2 = a + s * ez, a * a + 2 * a * s * ez + s * s
            else:
                e1, e2 = (lo + hi) / 2, (lo * lo + lo * hi + hi * hi) / 3
            m1 += self.p[k] * e1
            m2 += self.p[k] * e2
        return m1, m2


def fs_logits(probs):
    return torch.tensor(probs, dtype=torch.float64).log().float()


def fs_dist():
    return bar_distribution.FullSupportBarDistribution(borders=torch.tensor(FS_BORDERS))


# below b[0], left outer bucket, b[1], inner, inner border, b[-2], right outer
# bucket, above b[-1]
@pytest.mark.parametrize("best_f", [-6.0, -2.0, -1.0, -0.25, 0.5, 1.0, 1.5, 3.5])
@probs_param
def test_full_support_ei(probs, best_f):
    logits = fs_logits(probs)
    expected = FullSupportReference(logits).ei(best_f)
    got = fs_dist().ei(logits[None], best_f).item()
    assert got == approx(expected, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("p", [1e-6, 0.01, 0.15, 0.85, 0.99, 1 - 1e-6])
@probs_param
def test_full_support_icdf(probs, p):
    logits = fs_logits(probs)
    expected = FullSupportReference(logits).quantile(p)
    assert fs_dist().icdf(p, logits).item() == approx(expected, rel=1e-5, abs=1e-5)


def test_full_support_cdf_of_icdf():
    d = fs_dist()
    logits = torch.randn(8, 6, generator=torch.Generator().manual_seed(0)) * 2
    for p in [1e-5, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-5]:
        q = d.icdf(p, logits)
        assert torch.isfinite(q).all()
        c = d.cdf(logits, q[:, None])[:, 0]
        assert torch.allclose(c, torch.full_like(c, p), rtol=0.0, atol=2e-6)


def test_full_support_quantile_median_ucb():
    d = fs_dist()
    logits = torch.stack([fs_logits(p) for p in PROBS.values()])
    refs = [FullSupportReference(row) for row in logits]

    def expected(q):
        return torch.tensor([r.quantile(q) for r in refs])

    q = d.quantile(logits, center_prob=0.9)
    assert torch.allclose(q[:, 0], expected(0.05), atol=1e-5)
    assert torch.allclose(q[:, 1], expected(0.95), atol=1e-5)
    assert torch.allclose(d.median(logits), expected(0.5), atol=1e-5)
    ucb = d.ucb(logits, best_f=None, rest_prob=0.05)
    assert torch.allclose(ucb, expected(0.95), atol=1e-5)
    lcb = d.ucb(logits, best_f=None, rest_prob=0.05, maximize=False)
    assert torch.allclose(lcb, expected(0.05), atol=1e-5)


@probs_param
def test_full_support_pdf(probs):
    ys = [-12.0, -3.0, -2.0, -1.0, -0.75, -0.5, 0.25, 1.0, 1.5, 2.0, 7.0]
    logits = fs_logits(probs)
    ref = FullSupportReference(logits)
    with torch.no_grad():
        got = fs_dist().pdf(logits.expand(len(ys), -1), torch.tensor(ys))
    expected = torch.tensor([ref.density(y) for y in ys])
    assert torch.allclose(got, expected, rtol=1e-5, atol=0.0)


def test_full_support_pdf_integrates_to_one():
    logits = fs_logits(SPREAD)
    ys = torch.linspace(-40.0, 40.0, 200001)
    with torch.no_grad():
        dens = fs_dist().pdf(logits.expand(len(ys), -1), ys)
    assert torch.trapezoid(dens.double(), ys.double()).item() == approx(1.0, abs=1e-4)


@probs_param
def test_full_support_cdf(probs):
    ys = [-20.0, -3.0, -2.0, -1.0, -0.75, -0.5, 0.25, 1.0, 1.5, 2.0, 5.0]
    logits = fs_logits(probs)
    ref = FullSupportReference(logits)
    got = fs_dist().cdf(logits[None], torch.tensor(ys))[0]
    expected = torch.tensor([ref.cdf(y) for y in ys])
    assert torch.allclose(got, expected, rtol=0.0, atol=1e-6)


def test_full_support_cdf_monotone():
    logits = torch.randn(5, 6, generator=torch.Generator().manual_seed(1)) * 2
    c = fs_dist().cdf(logits, torch.linspace(-30.0, 30.0, 20001))
    assert (c[:, 1:] - c[:, :-1] >= -1e-6).all()
    assert c[:, 0].max() < 1e-6
    assert c[:, -1].min() > 1 - 1e-6


def test_full_support_cdf_limits():
    d = fs_dist()
    logits = torch.randn(64, 6, generator=torch.Generator().manual_seed(2)) * 3
    c = d.cdf(logits, torch.tensor([-math.inf, math.inf]))
    assert (c[:, 0] == 0.0).all()
    assert (c[:, 1] == 1.0).all()
    # finite ys at or beyond b[-1] are still inside the right tail
    logits = fs_logits(SPREAD)
    ref = FullSupportReference(logits)
    ys = [2.0, 3.0, 4.0]
    got = d.cdf(logits[None], torch.tensor(ys))[0]
    assert (got < 1.0).all()
    assert torch.allclose(got, torch.tensor([ref.cdf(y) for y in ys]), atol=1e-6)


def test_full_support_sample_shapes():
    d = fs_dist()
    logits = torch.randn(2, 4, 6, generator=torch.Generator().manual_seed(3))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        s3 = d.sample(logits)
        torch.manual_seed(0)
        s2 = d.sample(logits.reshape(8, 6))
        s1 = d.sample(logits[0, 0])
    assert s3.shape == (2, 4)
    assert s2.shape == (8,)
    assert s1.shape == ()
    assert torch.equal(s3.reshape(8), s2)
    assert torch.isfinite(s3).all() and torch.isfinite(s1)


def test_full_support_sample_follows_cdf():
    logits = fs_logits(SPREAD)
    ref = FullSupportReference(logits)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        samples = fs_dist().sample(logits.expand(2000, -1)).sort().values.tolist()
    n = len(samples)
    ks = max(
        max(abs(ref.cdf(y) - i / n), abs(ref.cdf(y) - (i + 1) / n))
        for i, y in enumerate(samples)
    )
    assert ks < 0.04  # Kolmogorov-Smirnov, 1% critical value is 0.036


def test_full_support_mode():
    d = fs_dist()
    rows = [LEFT_HEAVY, [0.05, 0.05, 0.7, 0.1, 0.05, 0.05], RIGHT_HEAVY]
    logits = torch.stack([fs_logits(r) for r in rows])
    mode = d.mode(logits)
    b = d.borders
    assert mode[0] == b[1]
    assert mode[1].item() == approx(-0.25)
    assert mode[2] == torch.nextafter(b[-2], torch.tensor(math.inf))
    # forward assigns each mode to the bucket whose density peak it is
    assert d.map_to_bucket_idx(mode).tolist() == [0, 2, d.num_bars - 1]
    refs = [FullSupportReference(row) for row in logits]
    peaks = [
        refs[0].p[0] * 2 / (refs[0].s_left * math.sqrt(2 * math.pi)),
        refs[1].p[2] / refs[1].w[2],
        refs[2].p[-1] * 2 / (refs[2].s_right * math.sqrt(2 * math.pi)),
    ]
    ys = torch.linspace(-10.0, 10.0, 20001)
    with torch.no_grad():
        at_mode = d.pdf(logits, mode)
        on_grid = d.pdf(logits[:, None].expand(-1, len(ys), -1), ys.expand(3, -1))
    assert torch.allclose(at_mode, torch.tensor(peaks), rtol=1e-5)
    assert (on_grid.max(-1).values <= at_mode * (1 + 1e-6)).all()


def test_full_support_float64_logits():
    d = fs_dist()
    gen = torch.Generator().manual_seed(4)
    logits = torch.randn(2, 3, 6, generator=gen, dtype=torch.float64) * 2
    refs = [FullSupportReference(row) for row in logits.reshape(-1, 6)]
    m1, m2 = (
        torch.tensor(m, dtype=torch.float64).reshape(2, 3)
        for m in zip(*[r.moments() for r in refs])
    )
    for best_f in [-2.0, 0.3, 1.5]:
        ei = d.ei(logits, best_f)
        assert ei.dtype == torch.float64
        expected = torch.tensor([r.ei(best_f) for r in refs], dtype=torch.float64)
        assert torch.allclose(ei, expected.reshape(2, 3), rtol=1e-5, atol=1e-6)
    assert d.mean_of_square(logits).dtype == torch.float64
    assert torch.allclose(d.mean_of_square(logits), m2, rtol=1e-6)
    assert d.variance(logits).dtype == torch.float64
    assert torch.allclose(d.variance(logits), m2 - m1**2, rtol=1e-5)


@probs_param
def test_full_support_icdf_limits(probs):
    d = fs_dist()
    logits = fs_logits(probs)
    ref = FullSupportReference(logits)
    p = 1 - 1e-8  # rounds to 1.0 in float32
    for left_prob in [p, torch.tensor(p, dtype=torch.float64)]:
        q = d.icdf(left_prob, logits)
        assert torch.isfinite(q)
        assert q.item() == approx(ref.quantile(p), rel=1e-5)
    assert d.icdf(1e-30, logits).item() == approx(ref.quantile(1e-30), rel=1e-5)
    batch = torch.stack([logits, torch.zeros(6)])
    assert torch.isneginf(d.icdf(0.0, batch)).all()
    assert torch.isposinf(d.icdf(1.0, batch)).all()


def test_full_support_losses_per_bucket_sums_losses():
    dist = fs_dist()
    torch.manual_seed(0)
    logits = torch.randn(7, 3, dist.num_bars)
    y = 2.0 * torch.randn(7, 3)
    y[0, 0] = float("nan")  # ignored target
    kept = ~torch.isnan(y)
    bucket = dist.map_to_bucket_idx(y[kept]).clamp(0, dist.num_bars - 1)

    expected = torch.zeros(dist.num_bars)
    for _ in range(3):
        nll = dist(logits, y)[kept]
        for b in range(dist.num_bars):
            expected[b] += nll[bucket == b].sum() / kept.sum()

    assert torch.allclose(dist.losses_per_bucket, expected)


def test_bucket_borders_cover_all_ys():
    ys = torch.arange(10.0)[torch.randperm(10)]  # 10 ys for 3 buckets
    borders = bar_distribution.get_bucket_borders(3, ys=ys)
    assert borders.tolist() == [0.0, 2.5, 5.5, 9.0]

    torch.manual_seed(0)
    ys = torch.randn(1003)
    borders = bar_distribution.get_bucket_borders(10, ys=ys)
    assert borders[0] == ys.min() and borders[-1] == ys.max()


def test_widened_bucket_borders_cover_ys_and_keep_inner_borders():
    torch.manual_seed(0)
    ys = 5.0 + torch.rand(1000)  # all ys in (5, 6)
    borders = bar_distribution.get_bucket_borders(10, ys=ys)
    widened = bar_distribution.get_bucket_borders(10, ys=ys, widen_borders_factor=1.2)

    assert torch.equal(widened[1:-1], borders[1:-1])
    width = borders[-1] - borders[0]
    assert widened[0].item() == approx((borders[0] - 0.1 * width).item())
    assert widened[-1].item() == approx((borders[-1] + 0.1 * width).item())
