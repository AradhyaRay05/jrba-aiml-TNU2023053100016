"""Task 1 - load, clean and explore the Malligai Fibernet customer data."""
import os
import sys

import matplotlib

matplotlib.use("Agg")  # no window needed, we only save a PNG
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_PATH = "data/customers.csv"


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    """Apply the 8 cleaning rules in order and return a NEW DataFrame."""
    columns = list(raw.columns)
    df = raw.copy()

    # R1: strip spaces from every value
    for col in columns:
        df[col] = df[col].str.strip()

    # R2: Title case for plan and area_type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: monthly_fee -> whole number ("Rs 1,099" -> 1099)
    fee = (
        df["monthly_fee"]
        .str.replace(r"(?i)rs\.?", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(fee, errors="coerce")

    # R4: churned -> 1/0, drop anything else (outcome not known yet)
    answer = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df[answer.notna()].copy()
    df["churned"] = answer[answer.notna()].astype(int)

    # R5: repeated customer ids, keep the first one
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: tenure must be a whole number >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    keep = tenure.notna() & (tenure >= 1) & (tenure == tenure.round())
    df = df[keep].copy()
    df["tenure_months"] = tenure[keep].astype(int)

    # R7: speed is numeric, missing stays NaN (imputed later in the pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")

    # R8: count columns become ints
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = pd.to_numeric(df[col]).astype(int)
    df["monthly_fee"] = df["monthly_fee"].astype(int)

    return df[columns].reset_index(drop=True)


def churn_rate_by(df, column):
    """Churn rate in % for each value of `column`, rounded to 1 decimal."""
    rates = df.groupby(column)["churned"].mean() * 100
    return rates.round(1).sort_index()


# AI-assisted (Claude), checked by me
def rows_removed(raw):
    """Count how many rows each dropping rule removes (used for the report table)."""
    counts = {}
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].str.strip()
    ok = df["churned"].str.lower().isin(["yes", "no"])
    counts["R4"] = int((~ok).sum())
    df = df[ok]
    dup = df.duplicated(subset="customer_id", keep="first")
    counts["R5"] = int(dup.sum())
    df = df[~dup]
    t = pd.to_numeric(df["tenure_months"], errors="coerce")
    counts["R6"] = int((~(t.notna() & (t >= 1) & (t == t.round()))).sum())
    return counts


# AI-assisted (Claude), checked by me
def make_chart(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    by_pay = churn_rate_by(df, "payment_mode")
    by_pay.plot.bar(ax=axes[0], color="#2f5d8a", rot=0)
    axes[0].set_title("Churn % by payment mode")
    axes[0].set_ylabel("Churn %")
    by_calls = churn_rate_by(df, "support_calls_last_3m")
    by_calls.plot.bar(ax=axes[1], color="#c0623b", rot=0)
    axes[1].set_title("Churn % by support calls (last 3 months)")
    axes[1].set_xlabel("support calls")
    axes[1].set_ylabel("Churn %")
    for ax in axes:
        for bar in ax.patches:
            ax.annotate(f"{bar.get_height():.1f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else DEFAULT_PATH
    raw = load_raw(path)
    clean = clean_customers(raw)

    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    make_chart(clean, "out/eda.png")

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {int(clean['avg_speed_mbps'].isna().sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
