"""Spec 05: base-only deviation with jumps; the Beta / Beta-binomial algebra of an unknown jump rate and its filter.

Single task (section 3): D = r + J x, r ~ N(0, Sigma_c) the residual of the last calibration, J ~ Bernoulli(p), x ~ the level
prior (D49); the Actor's belief is the matching mixture (1 - p) N(0, Sigma_c) + p N(0, Sigma_c + Sigma_L).

Sequences (section 4): j = the number of jumps since the last calibration after k opportunities, j | lambda ~ Bin(k, lambda),
lambda ~ Beta(a, b) => j ~ BetaBin(k, a, b), P(j >= 1) = p_k = 1 - B(a, b + k) / B(a, b). `LambdaFilter` is the exact filter
of the hidden Markov model over (lambda, j) with binary check outcomes that are independent given j (D50).
"""

from __future__ import annotations

import numpy as np
from scipy.special import betaln, gammaln

from voa_core.sensing.handeye import calib_std, parse_he_label, parse_jump_p, unit_std


def jump_label(s: float, p: float) -> str:
    return f"He{s:g}p{p:g}"


def level_std(exp, s: float) -> np.ndarray:
    """Per-component std (6,) of one jump at scale s (camera part zero under base_only)."""
    return s * unit_std(exp.handeye)


def component_std(exp, s: float, j: int) -> np.ndarray:
    """std (6,) of D after a calibration and j jumps: sqrt(Sigma_c + j Sigma_L)."""
    return np.sqrt(calib_std(exp) ** 2 + j * level_std(exp, s) ** 2)


def single_task_mixture(exp, label: str) -> tuple:
    """((weight, std), ...) of the single-task belief at He<s>p<p> (section 3)."""
    s, p = parse_he_label(label), parse_jump_p(label)
    if p is None:
        raise ValueError(f"not a spec 05 jump label: {label!r}")
    out = []
    if p < 1.0:
        out.append((1.0 - p, tuple(component_std(exp, s, 0))))
    if p > 0.0 and s > 0.0:
        out.append((p, tuple(component_std(exp, s, 1))))
    elif p > 0.0:  # s = 0: a jump does nothing
        out = [(1.0, tuple(component_std(exp, s, 0)))]
    return tuple(out)


def jump_deviation(exp, label: str, seed: int, x: np.ndarray) -> np.ndarray:
    """True D params (6,) of single-task episode `seed` at He<s>p<p>: r + 1[u < p] x (u, r from the stream `jump`)."""
    from voa_core.experiments.seeding import stream_rng
    p = parse_jump_p(label)
    rng = stream_rng(seed, "jump")
    u = rng.uniform()
    r = calib_std(exp) * rng.standard_normal(6)
    d = r + (x if u < p else 0.0)
    return d + 0.0


def jump_count_deviation(exp, label: str, seed: int, x: np.ndarray) -> np.ndarray:
    """Prompt 11 F1 (D57): true D params (6,) of single-task episode `seed` at He<s>j<j>: r + sqrt(j) x, i.e. the residual
    plus j independent jumps (their sum has the law of one draw at scale s sqrt(j)). r is drawn from the stream `jump`
    after the same uniform as jump_deviation, so j = 0 and j = 1 equal the p = 0 and p = 1 cells exactly."""
    from voa_core.experiments.seeding import stream_rng
    from voa_core.sensing.handeye import parse_jump_j
    j = parse_jump_j(label)
    rng = stream_rng(seed, "jump")
    rng.uniform()
    r = calib_std(exp) * rng.standard_normal(6)
    d = r + (np.sqrt(j) * x if j > 0 else 0.0)
    return d + 0.0


def jumped(seed: int, p: float) -> bool:
    """Whether the single-task episode `seed` has a jump at probability p (for the analysis)."""
    from voa_core.experiments.seeding import stream_rng
    return bool(stream_rng(seed, "jump").uniform() < p)


# ---------------------------------------------------------------- Beta / Beta-binomial


def beta_prior(mean: float, strength: float) -> tuple[float, float]:
    return mean * strength, (1.0 - mean) * strength


def p_at_least_one(a: float, b: float, k: int) -> float:
    """p_k = 1 - B(a, b + k) / B(a, b)."""
    return float(1.0 - np.exp(betaln(a, b + k) - betaln(a, b)))


def betabinom_pmf(k: int, a: float, b: float) -> np.ndarray:
    """(k + 1,) BetaBin(j; k, a, b), j = 0..k."""
    j = np.arange(k + 1)
    lc = gammaln(k + 1) - gammaln(j + 1) - gammaln(k - j + 1)
    return np.exp(lc + betaln(j + a, k - j + b) - betaln(a, b))


class LambdaFilter:
    """Exact filter over (lambda, j) as a mixture of Betas: components {(n1, n0, j): weight}, lambda | component ~
    Beta(a0 + n1, b0 + n0), j = jumps since the last calib (D50). `k` = opportunities since the last calib."""

    def __init__(self, a0: float, b0: float, prune: float = 1e-12):
        self.a0, self.b0, self.prune = float(a0), float(b0), prune
        self.comp = {(0, 0, 0): 1.0}
        self.k = 0

    def copy(self) -> "LambdaFilter":
        f = LambdaFilter(self.a0, self.b0, self.prune)
        f.comp, f.k = dict(self.comp), self.k
        return f

    def _norm(self):
        tot = sum(self.comp.values())
        self.comp = {c: w / tot for c, w in self.comp.items() if w / tot > self.prune}
        tot = sum(self.comp.values())
        self.comp = {c: w / tot for c, w in sorted(self.comp.items())}

    def advance(self) -> None:
        """One jump opportunity (before a task)."""
        out: dict = {}
        for (n1, n0, j), w in self.comp.items():
            a, b = self.a0 + n1, self.b0 + n0
            out[(n1 + 1, n0, j + 1)] = out.get((n1 + 1, n0, j + 1), 0.0) + w * a / (a + b)
            out[(n1, n0 + 1, j)] = out.get((n1, n0 + 1, j), 0.0) + w * b / (a + b)
        self.comp = out
        self.k += 1
        self._norm()

    def observe(self, passed: bool, q_pass) -> None:
        """A check outcome; q_pass(j) = P(pass | j jumps since the last calib)."""
        self.comp = {c: w * (q_pass(c[2]) if passed else 1.0 - q_pass(c[2])) for c, w in self.comp.items()}
        if sum(self.comp.values()) <= 0:
            raise ValueError("LambdaFilter: zero likelihood")
        self._norm()

    def observe_lik(self, lik) -> None:
        """A general observation; lik(j) = its likelihood given j jumps since the last calib (prompt 11 F3: residual)."""
        self.comp = {c: w * lik(c[2]) for c, w in self.comp.items()}
        if sum(self.comp.values()) <= 0:
            raise ValueError("LambdaFilter: zero likelihood")
        self._norm()

    def calib(self) -> None:
        out: dict = {}
        for (n1, n0, _j), w in self.comp.items():
            out[(n1, n0, 0)] = out.get((n1, n0, 0), 0.0) + w
        self.comp = out
        self.k = 0
        self._norm()

    def lambda_mixture(self) -> list[tuple[float, float, float]]:
        """[(weight, a, b)]: the lambda posterior."""
        out: dict = {}
        for (n1, n0, _j), w in self.comp.items():
            out[(n1, n0)] = out.get((n1, n0), 0.0) + w
        return [(w, self.a0 + n1, self.b0 + n0) for (n1, n0), w in sorted(out.items())]

    def lambda_mean(self) -> float:
        return float(sum(w * a / (a + b) for w, a, b in self.lambda_mixture()))

    def p_jump(self, k: int | None = None) -> float:
        """p_k under the current lambda posterior (D43-style: j | lambda ~ Bin(k, lambda), checks of the interval unused)."""
        k = self.k if k is None else k
        return float(sum(w * p_at_least_one(a, b, k) for w, a, b in self.lambda_mixture()))

    def jump_pmf(self, k: int | None = None) -> np.ndarray:
        """(k + 1,) P(j) = E_post[Bin(j; k, lambda)] (the start-of-task belief weights, section 4)."""
        k = self.k if k is None else k
        out = np.zeros(k + 1)
        for w, a, b in self.lambda_mixture():
            out += w * betabinom_pmf(k, a, b)
        return out


    def j_pmf(self) -> np.ndarray:
        """(k + 1,) the filter's own posterior over j (prompt 11 F2: includes the check outcomes since the last calib)."""
        out = np.zeros(self.k + 1)
        for (_n1, _n0, j), w in self.comp.items():
            out[j] += w
        return out / out.sum()

    def p_jump_post(self) -> float:
        """P(j >= 1) under the filter's own j posterior (prompt 11 F2)."""
        return float(1.0 - self.j_pmf()[0])


def sequence_mixture(exp, s: float, pmf: np.ndarray, prune: float = 1e-9) -> tuple:
    """((weight, std), ...) = sum_j P(j) N(0, Sigma_c + j Sigma_L) (section 4)."""
    if s == 0 or len(pmf) == 1:
        return ((1.0, tuple(component_std(exp, s, 0))),)
    out = [(float(w), tuple(component_std(exp, s, j))) for j, w in enumerate(pmf) if w > prune]
    tot = sum(w for w, _ in out)
    return tuple((w / tot, sd) for w, sd in out)


class PassTable:
    """q_j = P(pass | D ~ N(0, Sigma_c + j Sigma_L)) at scale s (Monte Carlo, fixed seed, cached; D50)."""

    def __init__(self, exp, lab, s: float, n_draws: int):
        from voa_core.sensing.handeye import geometry_from_config
        self.exp, self.lab, self.s, self.n = exp, lab, s, n_draws
        self.geom = geometry_from_config(exp.handeye, lab)
        self._q: dict = {}

    def __call__(self, j: int) -> float:
        if j not in self._q:
            from voa_core.sensing.handeye import HandEyeDevBelief
            aw = self.exp.aware
            b = HandEyeDevBelief.gaussian(self.geom, component_std(self.exp, self.s, j), aw.check.p_ref,
                                          aw.check.pos_std, self.exp.handeye.check_test.theta, 1)
            self._q[j] = b.p_pass_marginal(self.n, np.random.default_rng([j, 0]))
        return self._q[j]


class ResidualLik:
    """Prompt 11 F3 (D60): likelihood of an estimator-check point z given j jumps since the last calib, linearized at D = 0:
    z - p_ref ~ N(0, J Sigma_j J^T + s_c^2 I), Sigma_j = diag(Sigma_c + j Sigma_L), J = d residual / d D (2 x 6)."""

    def __init__(self, exp, lab, s: float):
        from voa_core.sensing.handeye import _residual_jacobian, make_dev_prior
        self.exp, self.s = exp, s
        b = make_dev_prior(exp, lab, f"He{s:g}")
        self.jac = _residual_jacobian(b)
        self.p_ref = np.array(b.p_ref, float)
        self.s_c = float(b.check_std)
        self._cov: dict = {}

    def cov(self, j: int) -> np.ndarray:
        if j not in self._cov:
            sd = component_std(self.exp, self.s, j)
            self._cov[j] = self.jac @ np.diag(sd ** 2) @ self.jac.T + self.s_c ** 2 * np.eye(2)
        return self._cov[j]

    def __call__(self, z):
        r = np.asarray(z, float) - self.p_ref

        def lik(j: int) -> float:
            c = self.cov(j)
            return float(np.exp(-0.5 * r @ np.linalg.solve(c, r)) / (2 * np.pi * np.sqrt(np.linalg.det(c))))
        return lik
