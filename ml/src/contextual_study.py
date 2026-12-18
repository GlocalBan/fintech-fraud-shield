"""Reproducible offline study. JSON goes to stdout and Markdown is opt-in."""

import argparse
import hashlib
import json

from ml.src import contextual_exploration as ce
from ml.src import contextual_ope as ope
from ml.src import debiased_retrain as dr
from ml.src import sequential_evaluation as seq
from ml.src.closed_loop_sim import table
from scripts.ml_test_score_audit import audit
from shared.feature_spec import ROOT

REPORT = ROOT / "docs/04-ml-reports/contextual-exploration-v3.2.md"
EVIDENCE = "L2_TEST_PROOF (Offline Contextual Simulation)"
UNKNOWN = "INSUFFICIENT_EVIDENCE"


def direction(ci):
    if ci is None or ci[0] <= 0 <= ci[1]:
        return UNKNOWN
    return "PASS" if ci[1] < 0 else "FALSIFIED"


def _all(criteria):
    if "FALSIFIED" in criteria:
        return "FALSIFIED"
    return UNKNOWN if UNKNOWN in criteria else "PASS"


def _governance():
    report = audit()
    scores = {row["id"]: row["score"] for row in report["tests"]}
    gaps = report["production_observation_gap"]
    if (
        (scores["Model 2"], scores["Model 4"], report["overall_score"]) != (0, 0.5, 3.0)
        or len(gaps) != 5
        or set(gaps.values()) != {"NOT_VERIFIED"}
    ):
        raise ValueError("Unexpected governance evidence")
    return {
        "Model 2": scores["Model 2"],
        "Model 4": scores["Model 4"],
        "Overall": report["overall_score"],
        "production_observation_gap": len(gaps),
        "status": "NOT_VERIFIED",
    }


def run_study(*, fast=False):
    """The test profile omits development retraining and cannot issue a real-data verdict."""
    cfg = ce.config()
    bootstrap, families = (20, 12) if fast else (1000, 1000)
    seed = cfg["seed"]
    efficiency = ce.efficiency_study(cfg)
    eligible = ce.eligibility_probe(cfg)
    capacity = ce.capacity_study(cfg)
    panels = {"synthetic": ope.panel_study(dr.synthetic_panel(cfg, 24000 if fast else 60000), cfg, bootstrap)}
    if not fast:
        panels["development"] = ope.panel_study(dr.development_panel(cfg), cfg, bootstrap)
    policy = ope.policy_experiment(seed, bootstrap, 4200 if fast else 16800)
    curve = seq.contraction_study(seed, 4000 if fast else 40000)
    fdr = seq.fdr_study(seed, families)
    a, b = efficiency["static"], efficiency["contextual"]
    capped = capacity["capped"]
    gain = (
        b["yield"] > a["yield"]
        and b["variance"] < a["variance"]
        and a["reviews"] == b["reviews"]
        and a["cents"] == b["cents"]
    )
    protected = (
        not capped["breaches"]
        and not capped["duplicates"]
        and not capped["final"]
        and capped["served"] == capped["count"]
        and capped["peak"] < capacity["static"]["peak"]
    )
    contraction = all(r["contraction"] < min(r["imputation"], r["blind_dr"]) for r in curve if r["beta"] > 0)
    controlled = all(max(r["BY"], r["BY_early"]) <= 0.05 and (k == "correlated" or max(r["BH"], r["BH_early"]) <= 0.05) for k, r in fdr.items())
    verdicts = {
        "H6": UNKNOWN if eligible["status"] != "OK" else ("PASS" if gain else "FALSIFIED"),
        "H7": "PASS" if protected else "FALSIFIED",
        "H8": UNKNOWN if fast else direction(panels["development"]["h8"]["es_dfm"]["ci"]),
        "H9": UNKNOWN
        if fast
        else _all(
            [
                direction(policy["arms"]["poem"]["ci"]),
                *(direction(study["generations"][-1]["ci"]["usd"]) for study in panels.values()),
            ]
        ),
        "H10": "PASS" if contraction and controlled else "FALSIFIED",
    }
    return {
        "evidence": EVIDENCE,
        "fast": fast,
        "seed": seed,
        "bootstrap": bootstrap,
        "families": families,
        "development_sha256": cfg["development_sha256"],
        "config_sha256": hashlib.sha256((ROOT / "ml/configs/contextual_study.yaml").read_bytes()).hexdigest(),
        "efficiency": efficiency,
        "eligibility": eligible,
        "capacity": capacity,
        "panels": panels,
        "policy": policy,
        "contraction": curve,
        "sensitivity": seq.contraction_study(seed, 4000 if fast else 40000, stochastic=True),
        "fdr": fdr,
        "verdicts": verdicts,
        "governance": _governance(),
    }


def _ci(pair):
    return "NO_EVIDENCE" if pair is None else f"[{pair[0]:.7g}, {pair[1]:.7g}]"


def markdown(result):
    lines = [
        "# Contextual exploration and retraining v3.2",
        f"**{EVIDENCE}**",
        "Test profile only."
        if result["fast"]
        else "Full offline profile. No serving, promotion or Holdout evaluation.",
        "## Design and decision criteria",
        (f"Seed {result['seed']}. Base days [0, 42), three-day embargo, IVAP validation [45, 59), "
        "30-day maturity. Forward windows [92, 106), [106, 120), [120, 134). "
        "The separate canary spans [137, 149). All intervals are half-open."),
        (f"Two-sided 95% percentile intervals use {result['bootstrap']} paired resamples of whole calendar days "
        "with replacement. Dollar differences are totals over the original number of days. "
        "Intervals condition on fixed fits, ignore between-day dependence and do not adjust for multiple contrasts. "
        "A primary USD contrast passes below zero, fails above zero and remains inconclusive when its interval includes zero."),
        table(
            [
                {"Study": k, "Criterion": criterion, "Verdict": result["verdicts"][k]}
                for k, criterion in [
                    (
                        "H6",
                        "More information and lower variance at equal budgets, with at least 312 eligible development events",
                    ),
                    ("H7", "No breaches or double debits, full service and a smaller peak"),
                    ("H8", "Lower development loss for ES-DFM than naive"),
                    ("H9", "Lower POEM loss than IPS and lower generation 2 accumulation loss on both canaries"),
                    (
                        "H10",
                        "Lower contraction MAE than both baselines at each positive beta and empirical FDR at most 5% for independent BH and all BY scenarios",
                    ),
                ]
            ]
        ),
        ("H9 requires all three primary contrasts. Any contrary interval falsifies the joint claim. "
        "The H10 criterion applies only to the simulated scenarios."),
        "## H6 · Contextual assignment",
        ("A synthetic $50 cohort uses the active cost boundary. Yield is the share of reviews "
        "within 0.05 probability above that boundary. Variance is the predictable Horvitz–Thompson "
        "mean variance on the common supported prefix. ESS uses inverse observation probabilities."),
        table([{"Policy": name, **row} for name, row in result["efficiency"].items()]),
        table([{"Panel": "development", **result["eligibility"]}]),
        ("Eligible events are model BLOCK decisions at or below $150. Structural zeros prevent extrapolation. "
        "Eligibility alone cannot establish observed benefit."),
        "## H7 · Defensive review capacity",
        ("20,000 offers and one retry per offer. Both arms use 3% assignment. A tumbling hour allows "
        "60 reviews, 300,000 cents and two reviews per card. The queue serves ten per tick. "
        "Breaches count checks over a limit, including repeated checks after an uncapped excess."),
        table([{"Policy": name, **row} for name, row in result["capacity"].items()]),
        "## H8 · Delayed feedback",
        ("All five trees use class_weight=None. Synthetic follow-up freezes at 7–14 days until maturity. "
        "Development outcomes are real, while delays and standard alerts are simulated on both panels. "
        "Dual feedback uses equal mixing and no raw IPS on standard reviews. "
        "AP is average precision, ECE uses 15 bins, CP and NCP are daily means at 100 cards. "
        "USD uses realized v1.1 costs at zero queue penalty. Differences are relative to naive."),
    ]
    for name, panel in result["panels"].items():
        lines.extend(
            [
                f"### {name} · {panel['events']} forward events",
                table(
                    [
                        {"Learner": k, **{m: v for m, v in row.items() if m != "ci"}, "95% CI (USD)": _ci(row["ci"])}
                        for k, row in panel["h8"].items()
                    ]
                ),
            ]
        )
        if name == "development":
            row = panel["h8"]["es_dfm"]
            lines.append(
                f"ES-DFM minus naive = {row['delta']:.2f} USD, 95% CI {_ci(row['ci'])}. "
                + (
                    "The interval includes zero. The difference is not distinguishable from zero."
                    if direction(row["ci"]) == UNKNOWN
                    else "The interval excludes zero."
                )
            )
    policy = result["policy"]
    best = min(policy["arms"], key=lambda arm: policy["arms"][arm]["usd"])
    lines.extend(
        [
            "## H9 · Logged policy learning",
            (f"Synthetic binary APPROVE/REVIEW experiment with {policy['n']} training and {policy['n']} "
            "independent evaluation events in 42 equal blocks. The logging policy exposes action costs "
            "but only reviews supply classifier labels. No development BLOCK inference is implied."),
            ("Signed loss = (USD − 100) / 100. The logistic optimizer uses L-BFGS-B with coefficient bounds "
            "of ±6 and a cap derived from training propensities. All arms include signal times scaled amount. "
            "The plugin_mar logistic classifier learns from review labels missing at random conditional on X. "
            "The objective adds lambda times the sample standard error "
            "of weighted losses. Lambda is 2 for POEM and 0 for IPS. "
            f"Logging-policy CRM = {policy['logging_crm']:.8f}. "
            "Realized costs use shared random draws. Pooled NCP@100 ranks by review probability. "
            "The reported contrast subtracts IPS."),
            table(
                [
                    {
                        "Policy": name,
                        "USD": r["usd"],
                        "NCP@100": r["ncp"],
                        "ESS": r["ess"],
                        "Delta": r["delta"],
                        "95% CI": _ci(r["ci"]),
                    }
                    for name, r in policy["arms"].items()
                ]
            ),
            (f"The {best} arm has the lowest realized cost. "
            f"POEM versus IPS receives {direction(policy['arms']['poem']['ci'])} on the paired USD criterion."),
            ("Evaluation uses the target probability of the logged action divided by its logging propensity. "
            "M is p90/p10 of supported logging propensities on each split. Only weights above M change. IPS and "
            "SNIPS are USD per event. "
            "Any unsupported cell withholds the full estimate."),
            table(
                [
                    {
                        "Policy": name,
                        "M": val["cap"],
                        "Above M": val["above_cap"],
                        "Zero": val["zero_fraction"],
                        "Unsupported": val["unsupported_fraction"],
                        **val["raw"],
                        **{"Capped " + k: v for k, v in val["clipped"].items()},
                    }
                    for name, r in policy["arms"].items()
                    for val in [r["ope"]]
                ]
            ),
            "### Rare-tail canary",
            ("Train-only cutoffs select amounts at or above p95 and 24-hour card velocity at or below p25. "
            "Each expanding fit retains resolved labels and audits their first admission. Replacement starts "
            "from the base tree and keeps only the latest 14 days, with verified alerts and Bernoulli pseudo-labels "
            "from its previous tree elsewhere. Pseudo-labels never enter the evidence ledger. "
            "Recall counts REVIEW or BLOCK among positives. Policy v1.1 lowers the review threshold as exposure "
            "rises. At or above p95 all observed positives clear it here, saturating recall at one. High-risk "
            "recall requires a score of at least 0.10. All three generations score the same frozen canary. "
            "Differences subtract replacement from accumulation. AP and recall omit draws with no positives."),
        ]
    )
    for name, panel in result["panels"].items():
        lines.extend(
            [
                f"#### {name} · {panel['canary']} events, {panel['positives']} positives",
                table(
                    [
                        {"Generation": g, "History": arm, "Rows": row[arm + "_n"], **row[arm]}
                        for g, row in enumerate(panel["generations"])
                        for arm in ("accumulation", "replacement")
                    ]
                ),
                table(
                    [
                        {
                            "Generation": g,
                            **{key + " 95% CI": _ci(v) for key, v in row["ci"].items()},
                            "Valid AP draws": row["valid"]["ap"],
                        }
                        for g, row in enumerate(panel["generations"])
                    ]
                ),
            ]
        )
        last = panel["generations"][-1]
        delta = last["accumulation"]["usd"] - last["replacement"]["usd"]
        lines.append(
            f"Generation 2 accumulation minus replacement = {delta:.2f} USD "
            f"({direction(last['ci']['usd'])}). This comparison changes both history size and "
            "label quality. It cannot isolate the effect of pseudo-labels."
        )
    misses = [
        str(r["beta"])
        for r in result["contraction"]
        if r["beta"] > 0 and r["contraction"] >= min(r["imputation"], r["blind_dr"])
    ]
    lines.extend(
        [
            "## H10 · Selective labels and sequential monitoring",
            ("Random assignment creates high and low acceptance investigators. X contains two observables. "
            "The private Z affects both selection and outcomes. A separate pilot trains X-only predictors. "
            "At five equally spaced acceptance rates between the arms, contraction keeps the lowest-risk "
            "observed acceptances of the high arm. Failures are divided by all high-arm cases. "
            "The oracle instead ranks all high-arm cases by X and uses complete outcomes. "
            "This difference in eligible sets can itself bias contraction. The last three columns are MAE "
            "against that oracle curve. Blind DR estimates acceptance and outcomes without Z."),
            "### Primary deterministic thresholds",
            "Investigators accept when risk + beta times Z falls below 2.4 or -0.6. Only this curve determines the MAE verdict.",
            table(result["contraction"]),
            (
                "Contraction fails the lower-MAE criterion at beta = " + ", ".join(misses) + "."
                if misses
                else "Contraction has lower MAE than both baselines at all positive beta values."
            ),
            "### Stochastic sensitivity",
            "Logistic draws can remove low-risk cases even at zero confounding. X, Z and outcomes remain fixed per beta.",
            table(result["sensitivity"]),
            "### Sequential monitoring",
            (f"Each scenario uses {result['families']} independent repetitions of six fixed mSPRT comparisons "
            "over 100 looks. Raw APPROVE versus BLOCK at $25 has zero mean savings at 50% fraud. "
            "Mixed families have four nulls and two alternatives at 70%. Correlated families share "
            "a uniform transaction draw across hypotheses. Exploration overrides never enter the test."),
            ("Each running p-value is the reciprocal of the maximum mixture likelihood ratio so far, capped at one. "
            "BH and BY adjust the running minima at 5%. The table gives mean false discovery proportions "
            "at the final look and at each method's first rejection by look 100 (zero if none). Both looks "
            "enter the FDR criterion. Counts are final rejections. BH is descriptive under dependence. "
            "BY uses the harmonic correction. Finite simulations cannot certify FDR control."),
            table([{"Family": k, **v} for k, v in result["fdr"].items()]),
            "## Provenance and limits",
            (f"- `ml/data/processed/v20/development.parquet` SHA-256 `{result['development_sha256']}`\n"
            f"- `ml/configs/contextual_study.yaml` SHA-256 `{result['config_sha256']}`"),
            table([result["governance"]]),
            ("All five production gaps remain NOT_VERIFIED. They cover mature chargebacks, 312 audited "
            "explorations, long-run cost and workload, distributional impact and continuous operational monitoring."),
            ("Reproduce with `uv run --frozen --all-groups python -m ml.src.contextual_study --markdown`. "
            "Omit the flag for JSON only."),
            ("Method references include [CRM](https://arxiv.org/abs/1502.02362), "
            "[contraction](https://dl.acm.org/doi/10.1145/3097983.3098066) and "
            "[always-valid inference](https://arxiv.org/abs/1512.04922)."),
        ]
    )
    return "\n\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = run_study()
    output = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if args.markdown:
        REPORT.write_text(markdown(result), encoding="utf-8", newline="\n")
    print(output)


if __name__ == "__main__":
    main()
