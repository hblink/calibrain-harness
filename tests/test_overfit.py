"""Tests for the multiple-testing block: does it behave like the statistics it claims to be?

Each test pins a property that a plausible-but-wrong implementation would fail, not a number that
would have to be updated whenever the code changes.
"""
import math
import random
import statistics

import pytest

from ctb.evaluation import overfit


def returns(mean, sd, n, seed=1, skew_shift=0.0):
    rng = random.Random(seed)
    xs = [rng.gauss(mean, sd) for _ in range(n)]
    if skew_shift:
        xs = [x - skew_shift * (x - mean) ** 2 / sd for x in xs]
    return xs


# ---------- probabilistic Sharpe ----------

def test_psr_of_noise_is_uniform_not_centred():
    # Under the null the PSR is a p-value: uniform on (0,1), not clustered at 0.5. A single draw
    # can be 0.95 and be correct, so the assertion has to be on the distribution — which is also
    # the only way to catch a formula that is off by a factor of sqrt(n).
    ps = [overfit.psr(returns(0.0, 1.0, 500, seed=s), 0.0) for s in range(120)]
    ps = [p for p in ps if p is not None]
    assert 0.42 < statistics.fmean(ps) < 0.58
    qs = sorted(ps)
    assert 0.02 < qs[int(0.10 * len(qs))] < 0.22
    assert 0.78 < qs[int(0.90 * len(qs))] < 0.98


def test_psr_rises_with_sample_size_at_a_fixed_sharpe():
    small = overfit.psr(returns(0.1, 1.0, 100), 0.0)
    large = overfit.psr(returns(0.1, 1.0, 2000), 0.0)
    assert large > small


def test_psr_against_its_own_sharpe_is_one_half():
    xs = returns(0.1, 1.0, 400)
    sr = overfit.sharpe(xs)
    assert overfit.psr(xs, sr) == pytest.approx(0.5, abs=0.02)


def test_negative_skew_penalises_the_same_sharpe():
    """Selling tail risk: same mean and sd, a fatter left tail, a weaker claim."""
    base = returns(0.1, 1.0, 1500, seed=3)
    skewed = [x - 0.35 * (x - 0.1) ** 2 for x in base]
    assert overfit.psr(skewed, 0.0) < overfit.psr(base, 0.0)


# ---------- expected maximum of N trials ----------

def test_expected_max_grows_with_trials_and_is_zero_for_one():
    assert overfit.expected_max_sr(1, 0.1) == 0.0
    a = overfit.expected_max_sr(10, 0.1)
    b = overfit.expected_max_sr(1000, 0.1)
    assert 0 < a < b


def test_expected_max_matches_the_gaussian_order_statistic():
    """For 10,000 trials the expected max of N(0,1) is ~3.85; the approximation must be close."""
    assert overfit.expected_max_sr(10_000, 1.0) == pytest.approx(3.85, abs=0.15)


# ---------- deflated Sharpe ----------

def test_deflation_is_monotone_in_trials():
    xs = returns(0.08, 1.0, 600, seed=5)
    one = overfit.deflated_sharpe(xs, 1)["deflated_sharpe"]
    many = overfit.deflated_sharpe(xs, 5000)["deflated_sharpe"]
    assert one > many


def test_a_strong_result_survives_a_search_and_a_weak_one_does_not():
    strong = overfit.deflated_sharpe(returns(0.30, 1.0, 1200, seed=7), 200)
    weak = overfit.deflated_sharpe(returns(0.05, 1.0, 1200, seed=8), 200)
    assert strong["verdict"] == "survives the search"
    assert weak["verdict"] != "survives the search"
    assert strong["deflated_sharpe"] > weak["deflated_sharpe"]


def test_deflation_reports_its_yardstick():
    out = overfit.deflated_sharpe(returns(0.1, 1.0, 300), 50)
    assert "corrected for skew and kurtosis" in out["sr_std_basis"]
    assert out["sr_benchmark"] > 0


def test_the_default_yardstick_is_the_moment_corrected_standard_error():
    """The default must be sqrt(denom/(n-1)) with the same correction psr applies, so that the
    deflation and the PSR make the same claim. It is not uniformly larger than 1/sqrt(n): the sign
    follows the skew, and it is the left-tailed, fat-tailed case — the one where a Sharpe overstates
    what was earned — that must come out more conservative than the Gaussian yardstick."""
    xs = returns(0.15, 1.0, 500, seed=11)
    out = overfit.deflated_sharpe(xs, 100)
    n = len(xs)
    mean, sd = statistics.fmean(xs), statistics.pstdev(xs)
    sr = mean / sd
    skew = sum((x - mean) ** 3 for x in xs) / n / sd**3
    kurt = sum((x - mean) ** 4 for x in xs) / n / sd**4
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    assert out["sr_std"] == pytest.approx(math.sqrt(denom / (n - 1)), rel=1e-3)
    # Left-tailed and fat-tailed: the corrected yardstick must be the larger, more cautious one.
    risky = [x - 0.15 * (x - 0.3) ** 2 for x in returns(0.3, 1.0, 500, seed=11)]
    assert statistics.fmean(risky) > 0 and (sum((x - statistics.fmean(risky)) ** 3 for x in risky) < 0)
    out = overfit.deflated_sharpe(risky, 100)
    assert out["sr_std"] > 1.0 / math.sqrt(len(risky))


def test_insufficient_data_is_said_not_guessed():
    out = overfit.deflated_sharpe(returns(0.1, 1.0, 5), 10)
    assert out["status"] == "insufficient"
    assert "deflated_sharpe" not in out


# ---------- PBO ----------

def test_pbo_of_pure_noise_is_a_coin_flip():
    # Ten configurations, all noise: the in-sample winner should be worthless out of sample.
    # Ten, not five: the rank is discrete and with few configurations PBO is biased upward
    # (measured null means: 0.63 at N=3, 0.55 at N=5, 0.48 at N=10, 0.50 at N=20).
    # Averaged over ten matrices, because the 252 splits share blocks and are therefore strongly
    # correlated: a single matrix ranges from 0.02 to 0.92 under the null, so one draw proves
    # nothing. The mean is the property.
    vals = []
    for s in range(10):
        rng = random.Random(100 + s)
        matrix = [[rng.gauss(0, 1) for _ in range(400)] for _ in range(10)]
        out = overfit.pbo_cscv(matrix, blocks=10)
        assert out["status"] == "ok"
        vals.append(out["pbo"])
    assert 0.35 <= statistics.fmean(vals) <= 0.62


def test_pbo_of_one_dominant_configuration_is_low():
    rng = random.Random(12)
    good = [rng.gauss(0.4, 1.0) for _ in range(600)]
    matrix = [good] + [[rng.gauss(0.0, 1.0) for _ in range(600)] for _ in range(4)]
    out = overfit.pbo_cscv(matrix, blocks=10)
    assert out["pbo"] <= 0.1
    assert out["chosen_share"]["0"] == 1.0


def test_pbo_split_count_is_the_binomial_coefficient():
    rng = random.Random(13)
    matrix = [[rng.gauss(0, 1) for _ in range(400)] for _ in range(4)]
    out = overfit.pbo_cscv(matrix, blocks=10)
    assert out["splits"] == math.comb(10, 5)


def test_pbo_refuses_what_it_cannot_answer():
    assert overfit.pbo_cscv([[0.1] * 100, [0.2] * 100])["status"] == "insufficient"
    assert overfit.pbo_cscv([[0.1] * 100] * 3, blocks=5)["status"] == "invalid"
    assert overfit.pbo_cscv([[0.1] * 10] * 3, blocks=10)["status"] == "insufficient"


def test_the_chance_floor_follows_the_discrete_rank():
    """With M configurations the bottom-half share of M ranks is floor((M+1)/2)/M, not 0.5."""
    assert overfit._pbo_chance(3) == pytest.approx(2 / 3)
    assert overfit._pbo_chance(5) == pytest.approx(0.6)
    assert overfit._pbo_chance(10) == pytest.approx(0.5)


def test_pbo_at_the_floor_is_called_chance_not_a_coin_flip():
    """Five random configurations measure about 0.60, which is the floor. Judging them against a
    flat 0.5 would call a selection with no skill a failure."""
    assert "chance" in overfit._pbo_verdict(0.60, 5)
    assert "coin" not in overfit._pbo_verdict(0.60, 5)
    assert "underperforms" in overfit._pbo_verdict(0.85, 5)


def test_pbo_reports_the_floor_it_is_judged_against():
    rng = random.Random(21)
    matrix = [[rng.gauss(0, 1) for _ in range(400)] for _ in range(5)]
    out = overfit.pbo_cscv(matrix, blocks=10)
    assert out["status"] == "ok"
    assert out["chance"] == pytest.approx(0.6)


# ---------- trials ----------

def runs_db(tmp_path, configs, name="runs.db"):
    """A real database with one run per configuration, so the test drives the contract DB.query has.

    The first version of these tests used a fixture that returned `config_json` as a JSON string.
    The real column is decoded on the way out, so the fixture asserted a contract the database does
    not hold — and the deduplication could be broken without a test noticing.
    """
    from ctb.db import DB
    db = DB(tmp_path / name)
    for i, cfg in enumerate(configs, start=1):
        db.conn.execute("INSERT INTO runs (id, name, config_json) VALUES (?,?,?)", (i, f"run{i}", cfg))
    return db


def test_identical_configurations_are_one_trial(tmp_path):
    db = runs_db(tmp_path, ['{"model":"jev","tf":"5m"}', '{"model":"jev","tf":"5m"}', '{"model":"jev","tf":"15m"}'])
    out = overfit.count_trials(db)
    assert out["n_trials"] == 2
    assert out["runs"] == 3
    assert out["basis"] == "distinct run configurations"
    assert out["configurations_recorded"] == 3


def test_a_parsed_configuration_and_a_string_one_key_the_same():
    assert overfit._config_key({"model": "jev", "tf": "5m"}) == overfit._config_key('{"tf":"5m","model":"jev"}')


def test_missing_configuration_falls_back_to_the_run_count(tmp_path):
    out = overfit.count_trials(runs_db(tmp_path, [None, None]))
    assert out["n_trials"] == 2
    assert out["basis"] == "run count (configurations not recorded)"
    assert out["configurations_recorded"] == 0


def test_a_mixed_record_says_which_basis_it_used(tmp_path):
    out = overfit.count_trials(runs_db(tmp_path, ['{"a":1}', None]))
    assert out["n_trials"] == 2
    assert "where recorded" in out["basis"]


def test_a_trial_count_never_drops_below_one(tmp_path):
    from ctb.db import DB
    assert overfit.count_trials(DB(tmp_path / "empty.db"))["n_trials"] == 1


# ---------- wiring: the block reaches the report ----------

def test_compute_says_insufficient_rather_than_zero_on_an_empty_db(tmp_path):
    """A fresh harness must not report a deflated Sharpe of 0 or a PBO of 0 — it must say it has nothing."""
    from ctb.db import DB
    out = overfit.compute(DB(tmp_path / "empty.db"))
    assert out["trials"]["n_trials"] == 1
    assert out["deflated_sharpe"]["status"] == "insufficient"
    assert out["pbo"]["status"] == "insufficient"


def test_compute_reads_closed_trades_as_R(tmp_path):
    from ctb.db import DB
    db = DB(tmp_path / "t.db")
    db.conn.execute("INSERT INTO runs (id, name, config_json) VALUES (1,'a','{\"tf\":\"5m\"}')")
    rng = random.Random(3)
    for i in range(200):
        r = rng.gauss(0.1, 1.0)
        db.conn.execute(
            "INSERT INTO trades (run_id, symbol, side, status, closed_ts, realized_pnl, risk_usd) "
            "VALUES (1,'BTCUSDT','long','closed',?,?,10.0)",
            (1_760_000_000 + i * 3600, r * 10.0),
        )
    out = overfit.compute(db)
    assert out["deflated_sharpe"]["status"] == "ok"
    assert out["deflated_sharpe"]["n"] == 200
    assert abs(out["deflated_sharpe"]["sharpe"] - 0.1) < 0.15
    # One configuration is not a search: PBO must refuse rather than invent a number.
    assert out["pbo"]["status"] == "insufficient"


def test_the_report_states_the_search_and_its_absence():
    from ctb.evaluation import report
    ok = {"decisions": 0, "labelled": 0, "independent_windows": 0, "method": "m", "per_symbol": {},
          "overfit": {"trials": {"n_trials": 40, "basis": "distinct run configurations", "runs": 44},
                      "deflated_sharpe": {"status": "ok", "n": 900, "n_trials": 40, "sharpe": 0.08, "skew": -0.4,
                                          "kurtosis": 5.2, "sr_std": 0.033, "sr_std_basis": "sampling error of a Sharpe estimate under the null (1/sqrt(n))",
                                          "sr_benchmark": 0.19, "deflated_sharpe": 0.03, "verdict": "indistinguishable from the best of the trials"},
                      "pbo": {"status": "ok", "pbo": 0.62, "splits": 252, "blocks": 10, "configs": 6,
                              "median_logit": -0.4, "chosen_share": {"0": 0.3}, "verdict": "the in-sample winner is a coin flip"}}}
    text = "\n".join(report.validation_section(ok))
    assert "Is this a discovery" in text
    assert "Trials: 40" in text
    assert "deflated" in text.lower() or "Deflated" in text
    assert "coin flip" in text

    empty = {"decisions": 0, "labelled": 0, "independent_windows": 0, "method": "m", "per_symbol": {},
             "overfit": {"trials": {"n_trials": 1, "basis": "no runs recorded", "runs": 0},
                         "deflated_sharpe": {"status": "insufficient", "n": 4, "need": 30},
                         "pbo": {"status": "insufficient", "configs": 1, "need_configs": 3}}}
    text = "\n".join(report.validation_section(empty))
    assert "not computable yet" in text
    assert "nothing to deflate against" in text
