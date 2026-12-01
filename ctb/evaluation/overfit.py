"""Charge the search for the result: deflated Sharpe, PBO, and how many trials were run.

A forward test is a search even when it looks like a measurement. Every model swapped in, every
threshold moved, every symbol added is a trial, and the harness reports the best of them. That is
the failure mode the books warn about in one voice:

    "Most discoveries in finance are false, due to multiple testing and selection bias."
        — López de Prado, Advances in Financial Machine Learning, PDF p. 38
    "It typically takes about 20 such iterations to discover a (false) investment strategy subject
     to the standard significance level of 5%."
        — ibid., PDF p. 140
    "A good backtester incorporates ... meta-information regarding how the strategy came about ...
     the number of trials it took to distill the strategy."
        — ibid., PDF p. 35

So this module adds the three numbers the rest of the evaluation cannot supply:

- `psr` — probabilistic Sharpe ratio: P(true SR > benchmark | observed SR, n, skew, kurtosis).
  A Sharpe of 1.2 over 300 trades is a different claim when the returns are fat-tailed and skewed.
- `deflated_sharpe` — the same probability against the Sharpe the *best of N trials* would show by
  luck (Bailey & López de Prado 2014). With one trial it equals the PSR against zero; with a
  thousand it is the number that decides whether the result is a discovery or a search artifact.
- `pbo_cscv` — probability of backtest overfitting, by combinatorially symmetric cross-validation
  (Bailey, Borwein, López de Prado & Zhu 2015): split the record into blocks, choose the best
  configuration in-sample on half of them, and see where it ranks out-of-sample on the other half.
  A PBO near 0.5 means the in-sample winner is a coin flip.

Everything is stdlib and exact where it can be: no scipy, no numpy, no simulation except where a
distribution is genuinely needed. `statistics.NormalDist` supplies the normal quantiles.
"""
from __future__ import annotations

import itertools
import json
import math
import statistics
from typing import Any, Sequence

from ..db import DB

# Euler–Mascheroni: the constant in the expected-maximum-of-N-Gaussians approximation.
EULER = 0.5772156649015329
MIN_RETURNS = 30
MIN_CONFIGS = 3
MIN_BLOCKS = 4
DEFAULT_BLOCKS = 10


def _moments(xs: Sequence[float]) -> tuple[float, float, float, float]:
    """mean, stdev, skew, kurtosis (not excess) of a sample."""
    n = len(xs)
    mean = statistics.fmean(xs)
    var = sum((x - mean) ** 2 for x in xs) / n
    sd = math.sqrt(var) if var > 0 else 0.0
    if sd == 0:
        return mean, 0.0, 0.0, 3.0
    m3 = sum((x - mean) ** 3 for x in xs) / n
    m4 = sum((x - mean) ** 4 for x in xs) / n
    return mean, sd, m3 / sd**3, m4 / sd**4


def sharpe(returns: Sequence[float]) -> float | None:
    """Per-period Sharpe, unannualised: the unit the deflation is defined in."""
    if len(returns) < MIN_RETURNS:
        return None
    mean, sd, _, _ = _moments(returns)
    return mean / sd if sd > 0 else None


def psr(returns: Sequence[float], sr_star: float = 0.0) -> float | None:
    """Probabilistic Sharpe ratio: P(SR > sr_star), Bailey & López de Prado (2012).

    The correction terms matter here and nowhere else: a strategy that sells tail risk has a high
    Sharpe, a strong negative skew and fat tails, and the denominator shrinks the claim accordingly.
    """
    if len(returns) < MIN_RETURNS:
        return None
    mean, sd, skew, kurt = _moments(returns)
    if sd == 0:
        return None
    sr = mean / sd
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom <= 0:
        # A distribution so pathological that the variance of the Sharpe estimate is undefined;
        # reporting a probability would be inventing one.
        return None
    z = (sr - sr_star) * math.sqrt(len(returns) - 1) / math.sqrt(denom)
    return statistics.NormalDist().cdf(z)


def expected_max_sr(n_trials: int, sr_std: float) -> float:
    """The Sharpe the best of `n_trials` independent null strategies would show by luck.

    E[max] ≈ sr_std · [(1-γ)·Φ⁻¹(1 - 1/N) + γ·Φ⁻¹(1 - 1/(N·e))], Bailey & López de Prado (2014).
    """
    if n_trials < 2 or sr_std <= 0:
        return 0.0
    nd = statistics.NormalDist()
    a = nd.inv_cdf(1.0 - 1.0 / n_trials)
    b = nd.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sr_std * ((1.0 - EULER) * a + EULER * b)


def deflated_sharpe(returns: Sequence[float], n_trials: int, sr_std: float | None = None) -> dict[str, Any]:
    """Probability that the observed Sharpe is not the best of `n_trials` lucky draws.

    `sr_std` is the dispersion of Sharpe ratios across the trials. It is not knowable from a single
    series, so unless the caller passes the trials' own spread it is the standard error of *this*
    Sharpe estimate, `sqrt(denom/(n-1))`, with the same skew and kurtosis correction `psr` applies.
    The iid Gaussian yardstick `1/√n` ignores those moments: too small whenever the returns are
    left-tailed or fat-tailed, which are the cases where a Sharpe overstates what was earned, so it
    is only used when the correction is undefined. Which yardstick was used is stated in the
    output, because a deflation whose yardstick is hidden is not a measurement.
    """
    n = len(returns)
    if n < MIN_RETURNS:
        return {"status": "insufficient", "n": n, "need": MIN_RETURNS}
    mean, sd, skew, kurt = _moments(returns)
    if sd == 0:
        return {"status": "insufficient", "n": n, "reason": "no dispersion"}
    sr = mean / sd
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if sr_std is not None:
        scale, yardstick = sr_std, "supplied"
    elif denom > 0:
        scale = math.sqrt(denom / (n - 1))
        yardstick = "standard error of this Sharpe estimate, corrected for skew and kurtosis"
    else:
        scale = 1.0 / math.sqrt(n)
        yardstick = "sampling error of a Sharpe estimate under the null (1/sqrt(n))"
    sr0 = expected_max_sr(max(1, int(n_trials)), scale)
    value = psr(returns, sr_star=sr0)
    return {
        "status": "ok",
        "n": n,
        "n_trials": int(n_trials),
        "sharpe": round(sr, 4),
        # Per-period, deliberately: annualising a Sharpe assumes an iid series and a bar count the
        # caller may not share. The report annualises where it knows the decision frequency.
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "sr_std": round(scale, 6),
        "sr_std_basis": yardstick,
        "sr_benchmark": round(sr0, 4),
        "deflated_sharpe": round(value, 4) if value is not None else None,
        "verdict": _dsr_verdict(value),
    }


def _dsr_verdict(value: float | None) -> str:
    if value is None:
        return "undecided"
    if value >= 0.95:
        return "survives the search"
    if value <= 0.5:
        return "indistinguishable from the best of the trials"
    return "undecided"


def _blocks_of(series: Sequence[float], blocks: int) -> list[list[float]]:
    """Split a series into `blocks` contiguous chunks, as evenly as the length allows."""
    n = len(series)
    size = n // blocks
    out = []
    for b in range(blocks):
        lo = b * size
        hi = (b + 1) * size if b < blocks - 1 else n
        out.append(list(series[lo:hi]))
    return out


def _sr(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mean, sd, _, _ = _moments(xs)
    return mean / sd if sd > 0 else 0.0


def pbo_cscv(matrix: Sequence[Sequence[float]], blocks: int = DEFAULT_BLOCKS) -> dict[str, Any]:
    """Probability of backtest overfitting by CSCV, Bailey, Borwein, López de Prado & Zhu (2015).

    `matrix` is one row per configuration, one column per period, in time order. For every split of
    the blocks into an in-sample half and an out-of-sample half, the configuration with the best
    in-sample Sharpe is chosen, its out-of-sample Sharpe is ranked against the others, and the
    logit of that rank is recorded. PBO is the share of splits where the in-sample winner lands in
    the bottom half out of sample — i.e. where the selection was worse than picking at random.

    A configuration that did not trade a block earns 0 for it. That is the honest fill: the
    alternative, dropping the block, silently compares configurations on different periods.
    """
    configs = len(matrix)
    if configs < MIN_CONFIGS:
        return {"status": "insufficient", "configs": configs, "need_configs": MIN_CONFIGS}
    periods = len(matrix[0])
    if any(len(row) != periods for row in matrix):
        return {"status": "invalid", "reason": "ragged matrix"}
    if blocks % 2 or blocks < MIN_BLOCKS:
        return {"status": "invalid", "reason": "blocks must be even and >= 4"}
    if periods < blocks * 2:
        return {"status": "insufficient", "periods": periods, "need_periods": blocks * 2}

    # Pre-slice each configuration into blocks once; the splits then concatenate slices.
    sliced = [_blocks_of(row, blocks) for row in matrix]
    halves = list(itertools.combinations(range(blocks), blocks // 2))
    logits: list[float] = []
    winners: list[int] = []
    for is_idx in halves:
        oos_idx = [b for b in range(blocks) if b not in is_idx]
        is_sr = [_sr([v for b in is_idx for v in sliced[c][b]]) for c in range(configs)]
        oos_sr = [_sr([v for b in oos_idx for v in sliced[c][b]]) for c in range(configs)]
        best = max(range(configs), key=lambda c: is_sr[c])
        winners.append(best)
        # Rank of the chosen configuration out of sample, 1 = worst, `configs` = best.
        rank = 1 + sum(1 for c in range(configs) if oos_sr[c] < oos_sr[best])
        omega = rank / (configs + 1)
        logits.append(math.log(omega / (1.0 - omega)))
    overfit = sum(1 for l in logits if l <= 0)
    counts = {c: winners.count(c) for c in set(winners)}
    return {
        "status": "ok",
        "pbo": round(overfit / len(logits), 4),
        "chance": round(_pbo_chance(configs), 4),
        "splits": len(logits),
        "configs": configs,
        "periods": periods,
        "blocks": blocks,
        "median_logit": round(statistics.median(logits), 4),
        "chosen_share": {str(k): round(v / len(logits), 3) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:5]},
        "verdict": _pbo_verdict(overfit / len(logits), configs),
    }


def _pbo_chance(configs: int) -> float:
    """The PBO a selection with no skill shows: the bottom-half share of `M` discrete ranks.

    Under the null the in-sample winner's out-of-sample rank is uniform over `M` values, so chance
    is `floor((M+1)/2)/M` — 0.50 at ten configurations, 0.60 at five, 0.67 at three. Comparing a
    PBO against a flat 0.5 therefore calls chance "a coin flip" exactly where the rank granularity
    is coarsest; five seeded random configurations measure 0.66, which is the floor, not a failure.
    """
    return math.floor((configs + 1) / 2) / configs


def _pbo_verdict(pbo: float, configs: int) -> str:
    chance = _pbo_chance(configs)
    if pbo <= chance + 1e-9:
        return "selection holds: no worse than the chance floor"
    if pbo <= chance + 0.10:
        return "at chance: consistent with a selection that has no skill"
    return "the in-sample winner underperforms out of sample more often than chance"


def count_trials(db: DB, *, run_id: int | None = None) -> dict[str, Any]:
    """How many configurations this harness has been asked to judge.

    Counted from `runs.config_json`, which the terminal writes when a run starts: two runs with the
    same configuration are one trial, not two. When no configuration was recorded, the number of
    runs is the floor — understating the search is the one error that flatters a result, so the
    output says which basis was used.
    """
    rows = db.query("SELECT id, config_json FROM runs" + (" WHERE id=?" if run_id else ""), [run_id] if run_id else [])
    seen: set[str] = set()
    configured = 0
    for r in rows:
        key = _config_key(r.get("config_json"))
        if key is None:
            seen.add(f"run:{r['id']}")
        else:
            configured += 1
            seen.add(key)
    distinct = len(seen)
    if not rows:
        basis = "no runs recorded"
    elif configured == len(rows):
        basis = "distinct run configurations"
    elif configured:
        basis = "distinct run configurations where recorded, run count for the rest"
    else:
        basis = "run count (configurations not recorded)"
    return {
        "n_trials": max(1, distinct),
        "runs": len(rows),
        "basis": basis,
        "configurations_recorded": configured,
    }


def _config_key(cfg: Any) -> str | None:
    """A stable key for one run configuration, or None when none was recorded.

    `DB.query` decodes JSON columns, so `config_json` arrives as a dict from the real database and
    as a string from a raw row or a fixture. Both have to key the same way. The first version of
    this function called `json.loads` on whatever it was given: against the real database that
    raised `TypeError` on every row, the handler read it as "no configuration", and every run was
    counted as its own trial — so the deduplication this function exists for never executed. The
    test passed because its fixture handed back a string, encoding an assumption the database does
    not hold.
    """
    if cfg is None or cfg == "":
        return None
    if isinstance(cfg, (bytes, bytearray)):
        cfg = cfg.decode("utf-8", "replace")
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except ValueError:
            return None
    try:
        return json.dumps(cfg, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return None


def matrix_from_trades(db: DB, *, run_id: int | None = None, blocks: int = DEFAULT_BLOCKS,
                       min_trades: int = 20) -> tuple[list[list[float]], list[str]]:
    """Per-configuration R by time block, from closed trades. Empty blocks are 0.0 (no position).

    A run with fewer than `min_trades` closed trades is dropped: its column would be mostly zeros
    and would win or lose the ranking on one trade.
    """
    where = ["status='closed'", "risk_usd>0"]
    params: list[Any] = []
    if run_id:
        where.append("run_id=?")
        params.append(run_id)
    rows = db.query(
        "SELECT run_id, closed_ts, realized_pnl, risk_usd FROM trades "
        f"WHERE {' AND '.join(where)} AND closed_ts IS NOT NULL ORDER BY closed_ts",
        params,
    )
    by_run: dict[int, list[tuple[float, float]]] = {}
    for r in rows:
        by_run.setdefault(r["run_id"] or 0, []).append((r["closed_ts"], r["realized_pnl"] / r["risk_usd"]))
    runs = [k for k, v in by_run.items() if len(v) >= min_trades]
    if len(runs) < MIN_CONFIGS:
        return [], [f"run {k}" for k in runs]
    # Common time axis: every run is scored on the same blocks, spanning the union of its trades.
    t0 = min(v[0][0] for v in by_run.values())
    t1 = max(v[-1][0] for v in by_run.values())
    width = (t1 - t0) / blocks if t1 > t0 else 1.0
    matrix: list[list[float]] = []
    for k in runs:
        cells = [0.0] * blocks
        for ts, r in by_run[k]:
            b = min(blocks - 1, max(0, int((ts - t0) / width)))
            cells[b] += r
        matrix.append(cells)
    return matrix, [f"run {k}" for k in runs]


def compute(db: DB, *, run_id: int | None = None, blocks: int = DEFAULT_BLOCKS) -> dict[str, Any]:
    """The overfitting block of the evaluation: trials, deflated Sharpe, PBO."""
    trials = count_trials(db, run_id=run_id)
    where = "status='closed' AND risk_usd>0" + (" AND run_id=?" if run_id else "")
    rows = db.query(f"SELECT realized_pnl, risk_usd FROM trades WHERE {where} ORDER BY closed_ts",
                    [run_id] if run_id else [])
    returns = [r["realized_pnl"] / r["risk_usd"] for r in rows if r["risk_usd"]]
    dsr = deflated_sharpe(returns, trials["n_trials"])
    matrix, labels = matrix_from_trades(db, run_id=run_id, blocks=blocks)
    pbo = pbo_cscv(matrix, blocks=blocks) if matrix else {"status": "insufficient", "configs": len(labels)}
    return {
        "trials": trials,
        "deflated_sharpe": dsr,
        "pbo": pbo,
        "method": ("trials counted from runs.config_json; DSR against the expected best-of-N Sharpe; "
                   "PBO by CSCV over closed-trade R per run per time block"),
    }
