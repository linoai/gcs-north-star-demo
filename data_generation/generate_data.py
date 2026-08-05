"""
Synthetic B2B SaaS committed-consumption dataset generator.
Implements /specs/data_generation_spec.md (Spec 01).

Usage:
    python generate_data.py --seed 42 --outdir ../output/raw

Outputs (CSV, BigQuery-ready):
    CSM_rep.csv, Accounts.csv, Contracts.csv, Account_Health.csv, Daily_Usage_Logs.csv
Ground truth (LOCAL ONLY, never uploaded to BigQuery):
    ground_truth/account_archetypes.csv
"""

import argparse
import os
import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------- constants
SIM_START = date(2025, 7, 1)
SIM_END = date(2026, 6, 30)
CREDIT_RATE = 0.10                            # $ per committed credit (Spec 01 SS2)
RAMP = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]   # contract months 1..6

REGION_POOL = ["AMER"] * 45 + ["EMEA"] * 30 + ["APAC"] * 15 + ["LATAM"] * 10
INDUSTRIES = ["Financial Services", "Healthcare", "Retail", "Manufacturing",
              "Technology", "Public Sector", "Energy", "Telecom", "Media", "Logistics"]

ARCHETYPES = {                                # target shares (Spec 01 SS4)
    "healthy_ramp": 0.55, "spike_drop": 0.05, "shelfware": 0.10,
    "overage": 0.15, "volatile": 0.10, "churn_decay": 0.05,
}

# weekly health-colour Markov chains, rows = current state g/y/r (Spec 01 SS5)
HEALTH_TM = {
    "healthy": np.array([[0.93, 0.06, 0.01], [0.60, 0.35, 0.05], [0.40, 0.40, 0.20]]),
    "overage": np.array([[0.82, 0.15, 0.03], [0.50, 0.40, 0.10], [0.35, 0.45, 0.20]]),
    "quiet":   np.array([[0.90, 0.08, 0.02], [0.70, 0.25, 0.05], [0.50, 0.35, 0.15]]),
    "mixed":   np.array([[0.80, 0.15, 0.05], [0.45, 0.40, 0.15], [0.30, 0.40, 0.30]]),
    "decay":   np.array([[0.55, 0.35, 0.10], [0.20, 0.55, 0.25], [0.05, 0.35, 0.60]]),
}
COLOURS = np.array(["green", "yellow", "red"])


# ---------------------------------------------------------------- helpers
def months_between(d1: date, d2: date) -> int:
    return (d2.year - d1.year) * 12 + (d2.month - d1.month)


def month_iter(start: date, end: date):
    d = date(start.year, start.month, 1)
    while d <= end:
        yield d
        d = date(d.year + (d.month == 12), (d.month % 12) + 1, 1)


def month_end(m0: date) -> date:
    return (m0 + timedelta(days=32)).replace(day=1) - timedelta(days=1)


# ---------------------------------------------------------------- entities
def gen_reps(fake, rng) -> pd.DataFrame:
    return pd.DataFrame([{
        "csm_id": f"CSM-{i:04d}",
        "name": fake.name(),
        "region": REGION_POOL[rng.integers(0, len(REGION_POOL))],
        "segment": "Enterprise" if rng.random() < 0.40 else "Mid-Market",
    } for i in range(1, 51)])


def gen_accounts(fake, rng, reps) -> pd.DataFrame:
    ent = reps[reps.segment == "Enterprise"].csm_id.tolist()
    mm = reps[reps.segment == "Mid-Market"].csm_id.tolist()
    rows = []
    for i in range(1, 1001):
        is_ent = rng.random() < 0.40
        pool = ent if is_ent else mm
        rows.append({"account_id": f"ACC-{i:05d}",
                     "company_name": fake.company(),
                     "industry": INDUSTRIES[rng.integers(0, len(INDUSTRIES))],
                     "rep_id": pool[rng.integers(0, len(pool))],
                     "_segment": "Enterprise" if is_ent else "Mid-Market"})
    return pd.DataFrame(rows)


def assign_archetypes(rng, accounts) -> pd.Series:
    names, probs = list(ARCHETYPES), np.array(list(ARCHETYPES.values()))
    return pd.Series(rng.choice(names, size=len(accounts), p=probs / probs.sum()),
                     index=accounts.account_id, name="archetype")


def monthly_credit_size(rng, is_ent: bool) -> int:
    mu, sig = (13.8, 0.5) if is_ent else (12.4, 0.5)
    lo, hi = (200_000, 5_000_000) if is_ent else (30_000, 600_000)
    return int(np.clip(rng.lognormal(mu, sig), lo, hi))


def gen_contracts(rng, accounts, arch):
    """Primary contract per account + mid-year expansions (overlapping) + renewals."""
    rows, cid = [], 0
    for _, a in accounts.iterrows():
        cid += 1
        start = date(2024, 10, 1) + timedelta(days=int(rng.integers(0, 547)))  # ..2026-03-31
        term_days = 36 * 30 if rng.random() < 0.15 else 365
        mc = monthly_credit_size(rng, a._segment == "Enterprise")
        if arch[a.account_id] == "shelfware":
            mc = int(mc * rng.uniform(1.3, 2.0))                     # oversized shelfware commits
        rows.append({"contract_id": f"CTR-{cid:05d}", "account_id": a.account_id,
                     "start_date": start, "end_date": start + timedelta(days=term_days),
                     "annual_commit_dollars": round(mc * 12 * CREDIT_RATE * rng.uniform(0.9, 1.1), 2),
                     "included_monthly_compute_credits": mc})
    base = pd.DataFrame(rows)

    # expansion overlay: 30-50 healthy/overage accounts sign a bigger overlapping contract
    eligible = [aid for aid in arch.index if arch[aid] in ("healthy_ramp", "overage")]
    n_exp = int(rng.integers(30, 51))
    expansion_ids = sorted(rng.choice(eligible, size=n_exp, replace=False).tolist())
    for aid in expansion_ids:
        c0 = base[base.account_id == aid].iloc[0]
        s2 = c0.start_date + timedelta(days=int(rng.integers(4, 10)) * 30)
        if s2 >= c0.end_date - timedelta(days=30):
            s2 = c0.end_date - timedelta(days=90)                     # guarantee a real overlap
        f = rng.uniform(1.5, 2.5)
        cid += 1
        rows.append({"contract_id": f"CTR-{cid:05d}", "account_id": aid,
                     "start_date": s2, "end_date": s2 + timedelta(days=365),
                     "annual_commit_dollars": round(c0.annual_commit_dollars * f, 2),
                     "included_monthly_compute_credits": int(c0.included_monthly_compute_credits * f)})

    # renewals: 12-mo primaries ending mid-window renew (healthy families only, non-expansion)
    for _, c0 in base.iterrows():
        aid = c0.account_id
        if aid in set(expansion_ids):
            continue
        if (c0.end_date - c0.start_date).days > 400:                  # 36-mo deals don't renew yet
            continue
        if c0.end_date >= date(2026, 5, 1):                           # renewal falls after window
            continue
        if arch[aid] not in ("healthy_ramp", "overage", "volatile"):
            continue
        if rng.random() > 0.75:
            continue
        f = rng.uniform(1.0, 1.15)                                    # modest uplift at renewal
        cid += 1
        rows.append({"contract_id": f"CTR-{cid:05d}", "account_id": aid,
                     "start_date": c0.end_date + timedelta(days=1),
                     "end_date": c0.end_date + timedelta(days=366),
                     "annual_commit_dollars": round(c0.annual_commit_dollars * f, 2),
                     "included_monthly_compute_credits": int(c0.included_monthly_compute_credits * f)})
    return pd.DataFrame(rows), expansion_ids


# ---------------------------------------------------------------- behaviour
def plan_credits(rng, archetype, mc_gov, cm_first, m0):
    """Planned credits for one calendar month against the governing commit."""
    if archetype == "shelfware":
        return 0.0
    ramp = RAMP[cm_first] if 0 <= cm_first < 6 else 1.0
    if archetype == "healthy_ramp":
        base = ramp * rng.uniform(0.85, 1.05)
    elif archetype == "spike_drop":
        base = 10.8 * rng.uniform(1.0, 1.05) if cm_first == 0 else rng.uniform(0.0, 0.05)
    elif archetype == "overage":
        base = max(ramp, 0.6) * rng.uniform(1.20, 1.60)
    elif archetype == "volatile":
        base = rng.uniform(0.20, 1.40)
    elif archetype == "churn_decay":
        frac = min(1.0, max(0, months_between(SIM_START, m0)) / 11)
        base = (0.90 - 0.80 * frac) * rng.uniform(0.9, 1.1)
    else:
        base = ramp
    return max(0.0, base * mc_gov)


def gen_usage_and_health(rng, accounts, contracts, arch):
    usage_rows, health_rows = [], []
    contracts_by_acct = {aid: g.sort_values("start_date").to_dict("records")
                         for aid, g in contracts.groupby("account_id")}
    for _, a in accounts.iterrows():
        aid, at = a.account_id, arch[a.account_id]
        clist = contracts_by_acct[aid]
        first_start = clist[0]["start_date"]
        daily = {}
        for m0 in month_iter(SIM_START, SIM_END):
            m_end = min(month_end(m0), SIM_END)
            active = [c for c in clist if c["start_date"] <= m_end and c["end_date"] >= m0]
            if not active:
                continue
            gov = max(active, key=lambda c: (c["start_date"], c["annual_commit_dollars"]))
            plan = plan_credits(rng, at, gov["included_monthly_compute_credits"],
                                months_between(first_start, m0), m0)
            if plan <= 0:
                continue
            span_start = max(m0, min(c["start_date"] for c in active))
            days = [d for d in pd.date_range(span_start, m_end, freq="D")
                    if any(c["start_date"] <= d.date() <= c["end_date"] for c in active)]
            if not days:
                continue
            days = pd.DatetimeIndex(days)
            w = np.array([0.35 if d.weekday() >= 5 else 1.0 for d in days])
            w *= (rng.random(len(days)) < 0.85)                       # ~85% of days log
            if w.sum() == 0:
                continue
            w = w * rng.lognormal(0, 0.25, len(days))
            alloc = plan * w / w.sum()
            for d, v in zip(days, alloc):
                if v > 0:
                    daily[d.date()] = round(float(v), 2)
        for d, v in daily.items():
            usage_rows.append({"log_id": str(uuid.UUID(bytes=rng.bytes(16))),
                               "account_id": aid, "date": d,
                               "compute_credits_consumed": v})
        fam = ("quiet" if at in ("spike_drop", "shelfware") else
               "overage" if at == "overage" else
               "decay" if at == "churn_decay" else
               "mixed" if at == "volatile" else "healthy")
        tm, state = HEALTH_TM[fam], 0
        d = SIM_START + timedelta(days=(7 - SIM_START.weekday()) % 7)  # first Monday
        while d <= SIM_END:
            m = tm @ tm if (fam == "decay" and d >= SIM_END - timedelta(days=90)) else tm
            state = rng.choice(3, p=m[state])
            wk = sum(v for dd, v in daily.items() if d <= dd < d + timedelta(days=7))
            if rng.random() < 0.05:
                wk *= rng.uniform(0.98, 1.02)                          # SS6 reconciliation drift
            health_rows.append({"account_id": aid, "date": d,
                                "health_color": COLOURS[state],
                                "compute_credits_consumed": round(wk, 2)})
            d += timedelta(days=7)
    return pd.DataFrame(usage_rows), pd.DataFrame(health_rows)


def inject_rogue(rng, usage, contracts, arch):
    n = int(rng.integers(300, 501))
    rows = []
    for _ in range(n // 2):                                            # (a) orphan account ids
        rows.append({"log_id": str(uuid.UUID(bytes=rng.bytes(16))),
                     "account_id": f"ACC-9{rng.integers(1000, 9999)}",
                     "date": SIM_START + timedelta(days=int(rng.integers(0, 365))),
                     "compute_credits_consumed": round(float(rng.uniform(50, 5000)), 2)})
    win = contracts.groupby("account_id").agg(s=("start_date", "min"), e=("end_date", "max"))
    # keep shelfware pristine: the spec requires COMPLETELY empty Daily_Usage_Logs
    # for that cohort, so out-of-window rogue rows never target shelfware accounts
    shelf = {aid for aid in arch.index if arch[aid] == "shelfware"}
    ids = win.index[~win.index.isin(shelf)].to_numpy()
    date_cap = date(2026, 12, 31)                                      # keep anomaly dates plausible
    for _ in range(n - n // 2):                                        # (b) outside contract windows
        aid = ids[rng.integers(0, len(ids))]
        before = rng.random() < 0.5
        delta = int(rng.integers(30, 181))
        if not before and win.loc[aid, "e"] + timedelta(days=delta) > date_cap:
            before = True                                              # 36-mo tails would land in 2029
        anchor = win.loc[aid, "s"] if before else win.loc[aid, "e"]
        rows.append({"log_id": str(uuid.UUID(bytes=rng.bytes(16))),
                     "account_id": aid,
                     "date": anchor + timedelta(days=-delta if before else delta),
                     "compute_credits_consumed": round(float(rng.uniform(50, 5000)), 2)})
    return pd.concat([usage, pd.DataFrame(rows)], ignore_index=True), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="../output/raw")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    fake = Faker()
    Faker.seed(args.seed)

    reps = gen_reps(fake, rng)
    accounts = gen_accounts(fake, rng, reps)
    arch = assign_archetypes(rng, accounts)
    contracts, expansion_ids = gen_contracts(rng, accounts, arch)
    usage, health = gen_usage_and_health(rng, accounts, contracts, arch)
    usage, n_rogue = inject_rogue(rng, usage, contracts, arch)

    gt = arch.reset_index()
    gt["is_expansion"] = gt.account_id.isin(expansion_ids)

    os.makedirs(args.outdir, exist_ok=True)
    reps.to_csv(f"{args.outdir}/CSM_rep.csv", index=False)
    accounts.drop(columns=["_segment"]).to_csv(f"{args.outdir}/Accounts.csv", index=False)
    contracts.to_csv(f"{args.outdir}/Contracts.csv", index=False)
    health.to_csv(f"{args.outdir}/Account_Health.csv", index=False)
    usage.to_csv(f"{args.outdir}/Daily_Usage_Logs.csv", index=False)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_truth"), exist_ok=True)
    gt.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "ground_truth", "account_archetypes.csv"), index=False)

    print(f"CSM_rep            {len(reps):>8,}")
    print(f"Accounts           {len(accounts):>8,}")
    print(f"Contracts          {len(contracts):>8,}")
    print(f"Account_Health     {len(health):>8,}")
    print(f"Daily_Usage_Logs   {len(usage):>8,}  (incl. {n_rogue} rogue rows)")
    print("\nArchetype mix:")
    print(gt.archetype.value_counts(normalize=True).round(3).to_string())
    print(f"\nExpansion accounts: {len(expansion_ids)}")


if __name__ == "__main__":
    main()
