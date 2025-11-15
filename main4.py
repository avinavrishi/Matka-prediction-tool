"""
gali_analyzer.py

Put this script in the same directory as your `data/` folder.
Run: python gali_analyzer.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
from collections import Counter, defaultdict

sns.set(style="darkgrid", rc={"figure.figsize": (10, 6)})


# ----------------------- Utilities -----------------------
DATA_DIR = "data"


def list_csv_files(folder=DATA_DIR):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    if not files:
        print("[ERROR] No csv files found in 'data' folder.")
    for i, f in enumerate(files, 1):
        print(f"{i}. {f}")
    return files


def safe_load_csv(path):
    """Robust loader that tolerates irregular rows and '--' placeholders."""
    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip", sep=",", header=0)
    except Exception as e:
        print("[ERROR] Pandas failed to read file:", e)
        return None

    # Normalize: replace placeholders, drop fully empty rows/cols
    df = df.replace("--", np.nan)
    df = df.dropna(how="all")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    # Ensure first column is 'Date' (if numeric year header present)
    df = df.rename(columns={df.columns[0]: "Date"})
    return df


def pick_file():
    files = list_csv_files(DATA_DIR)
    if not files:
        return None
    choice = input("Select file number (or name): ").strip()
    if choice.isdigit():
        idx = int(choice) - 1
        if idx < 0 or idx >= len(files):
            print("Invalid selection.")
            return None
        filename = files[idx]
    else:
        filename = choice
        if filename not in files:
            print("File not found.")
            return None

    path = os.path.join(DATA_DIR, filename)
    print(f"[INFO] Loading: {path}")
    df = safe_load_csv(path)
    if df is None:
        return None
    print(f"[INFO] shape: {df.shape}, columns: {list(df.columns)}")
    return df, filename


# ----------------------- Preprocess -----------------------
def preprocess(df):
    """
    Convert monthly wide table into a dictionary of month -> series (Date vs number)
    and a flattened long DataFrame with columns [Month, Date, Number, YearMonthIndex]
    """
    # Determine months as columns after Date
    months = [c for c in df.columns if c != "Date"]
    # Ensure Date numeric (1..31)
    df["Date"] = pd.to_numeric(df["Date"], errors="coerce")
    # Build long format
    rows = []
    for m in months:
        series = pd.to_numeric(df[m], errors="coerce")
        for idx, val in series.items():
            date = df.at[idx, "Date"]
            if np.isnan(date) or pd.isna(val):
                continue
            rows.append({"Month": m, "Date": int(date), "Number": int(val), "RowIndex": idx})
    long = pd.DataFrame(rows)
    # Add YearMonth index if month strings contain a year, otherwise keep month names
    # (we'll treat 'Month' as label)
    return months, long, df


# ----------------------- Analysis A: Frequency-Persistence Heatmap -----------------------
def frequency_persistence_heatmap(long_df, months, save=False):
    """Plot heatmap: numbers (1-99) vs months (columns) showing frequency."""
    # Build pivot: rows numbers 0..99, columns months
    numbers = sorted(long_df["Number"].unique())
    pivot = pd.DataFrame(0, index=range(0, 100), columns=months)
    for m in months:
        counts = long_df[long_df["Month"] == m]["Number"].value_counts()
        for num, c in counts.items():
            pivot.at[num, m] = c
    # Filter to numbers that appear at least once to avoid clutter
    used = pivot.sum(axis=1) > 0
    pivot_used = pivot.loc[used, :]
    plt.figure(figsize=(12, max(4, len(pivot_used)/6)))
    sns.heatmap(pivot_used, cmap="YlGnBu", cbar_kws={'label': 'frequency'})
    plt.title("Number frequency per month (Heatmap)")
    plt.xlabel("Month")
    plt.ylabel("Number")
    plt.tight_layout()
    if save:
        plt.savefig("heatmap_freq_months.png", dpi=150)
    plt.show()
    return pivot


# ----------------------- Analysis B: Recurrence Lag Analysis -----------------------
def recurrence_lag_analysis(long_df, months, save=False):
    """
    For each number, compute list of positions (date indexes) per month and average gaps.
    We'll report numbers that repeat at least once in any month and show avg gaps.
    """
    reports = {}
    for m in months:
        series = long_df[long_df["Month"] == m].reset_index(drop=True)
        if series.empty:
            continue
        freq = series["Number"].value_counts()
        repeated = freq[freq > 1].index.tolist()
        detail = []
        for num in repeated:
            positions = series[series["Number"] == num].index.tolist()  # positions within that month
            # convert to actual days using Date column
            dates = series.loc[series["Number"] == num, "Date"].tolist()
            gaps = [dates[i+1] - dates[i] for i in range(len(dates)-1)] if len(dates) > 1 else []
            avg_gap = round(np.mean(gaps), 2) if gaps else None
            detail.append({"Number": num, "Count": int(freq[num]), "Dates": dates, "Gaps": gaps, "AvgGap": avg_gap})
        reports[m] = pd.DataFrame(detail)
    # optionally plot distribution of avg gaps
    all_avg_gaps = []
    for dfm in reports.values():
        if not dfm.empty:
            all_avg_gaps.extend(dfm["AvgGap"].dropna().tolist())
    if all_avg_gaps:
        plt.figure()
        sns.histplot(all_avg_gaps, bins=10, kde=False)
        plt.title("Distribution of average gaps (days) between repeats")
        plt.xlabel("Avg days between repeats")
        if save:
            plt.savefig("avg_gaps_hist.png", dpi=150)
        plt.show()
    return reports


# ----------------------- Analysis C: Position / Date-of-month patterns -----------------------
def date_of_month_patterns(long_df, months, save=False):
    """
    Count frequency of each date-of-month (1..31) being used overall,
    and which numbers tend to repeat on which dates.
    """
    date_counts = long_df["Date"].value_counts().sort_index()
    print("\nDate-of-month frequency (how many draws on each date):")
    print(tabulate(date_counts.reset_index().rename(columns={"index": "Date", "Date": "Count"}), headers="keys", tablefmt="pretty"))
    # plot
    plt.figure()
    date_counts.plot(kind="bar")
    plt.title("Date-of-month frequency")
    plt.xlabel("Date")
    plt.ylabel("Count")
    if save:
        plt.savefig("date_of_month_freq.png", dpi=150)
    plt.show()
    # For each date, list numbers that repeated on that date across months:
    date_num_counts = long_df.groupby(["Date", "Number"]).size().reset_index(name="freq")
    # top frequent numbers by date:
    top_by_date = {}
    for d in sorted(long_df["Date"].unique()):
        tmp = date_num_counts[date_num_counts["Date"] == d].sort_values("freq", ascending=False).head(10)
        top_by_date[d] = tmp
    return date_counts, top_by_date


# ----------------------- Analysis D: Digit Composition (last/first digit) -----------------------
def digit_composition(long_df, save=False):
    long_df["LastDigit"] = long_df["Number"] % 10
    long_df["FirstDigit"] = long_df["Number"].astype(str).str[0].astype(int)
    last_counts = long_df["LastDigit"].value_counts().sort_index()
    first_counts = long_df["FirstDigit"].value_counts().sort_index()
    print("\nLast digit frequency (0-9):")
    print(tabulate(last_counts.reset_index().rename(columns={"index":"LastDigit", "LastDigit":"Count"}), headers="keys", tablefmt="pretty"))
    print("\nFirst digit frequency (1-9):")
    print(tabulate(first_counts.reset_index().rename(columns={"index":"FirstDigit", "FirstDigit":"Count"}), headers="keys", tablefmt="pretty"))
    plt.figure()
    last_counts.plot(kind="bar"); plt.title("Last digit frequency")
    if save: plt.savefig("last_digit_freq.png", dpi=150)
    plt.show()
    plt.figure()
    first_counts.plot(kind="bar"); plt.title("First digit frequency")
    if save: plt.savefig("first_digit_freq.png", dpi=150)
    plt.show()
    return last_counts, first_counts


# ----------------------- Analysis E: Parity & High/Low Trends -----------------------
def parity_highlow_trends(long_df, months, save=False):
    report = []
    for m in months:
        s = long_df[long_df["Month"] == m]["Number"].dropna().astype(int)
        if s.empty:
            continue
        even = (s % 2 == 0).sum()
        odd = (s % 2 != 0).sum()
        gt50 = (s > 50).sum()
        le50 = (s <= 50).sum()
        report.append([m, int(len(s)), int(odd), int(even), int(gt50), int(le50), round(s.mean(), 2)])
    df_rep = pd.DataFrame(report, columns=["Month", "Days", "Odd", "Even", ">50", "<=50", "Avg"])
    print("\nParity & High/Low month-wise:")
    print(tabulate(df_rep, headers="keys", tablefmt="pretty"))
    # plots
    df_rep.set_index("Month", inplace=True)
    df_rep[["Odd", "Even"]].plot(kind="bar", stacked=False); plt.title("Odd vs Even per month"); plt.show()
    df_rep[["<50"," >50"]] = df_rep[["<=50", ">50"]] if False else None  # placeholder no-op to keep code style
    # custom plot for >50 vs <=50
    plt.figure(); df_rep[["< =50"," >50"]] = None  # no-op
    # instead create a clear plot:
    plt.figure()
    df_rep2 = df_rep[["< =50"," >50"]] if False else None  # no-op
    # Simple plotting properly:
    df_rep_tmp = df_rep.reset_index()
    plt.plot(df_rep_tmp["Month"], df_rep_tmp["Odd"], marker="o", label="Odd")
    plt.plot(df_rep_tmp["Month"], df_rep_tmp["Even"], marker="o", label="Even")
    plt.legend(); plt.title("Odd vs Even per month (line)"); plt.xticks(rotation=45); plt.show()
    plt.figure()
    plt.plot(df_rep_tmp["Month"], df_rep_tmp[">50"], marker="o", label=">50")
    plt.plot(df_rep_tmp["Month"], df_rep_tmp["<=50"], marker="o", label="<=50")
    plt.legend(); plt.title(">50 vs <=50 per month"); plt.xticks(rotation=45); plt.show()
    return df_rep


# ----------------------- Analysis F: Hot / Warm / Cold classification -----------------------
def hot_warm_cold(long_df, months, hot_thresh=2, warm_window_months=2):
    """
    Define:
      - Hot: number appeared >= hot_thresh times in last month
      - Warm: appeared in last warm_window_months at least once
      - Cold: not appeared in last warm_window_months
    Returns a dict with classification sets.
    """
    # Count appearances per number per month
    num_months = defaultdict(list)
    for m in months:
        s = long_df[long_df["Month"] == m]["Number"].dropna().astype(int)
        for num in s.unique():
            num_months[num].append(m)

    latest_months = months[-warm_window_months:]
    hot, warm, cold = set(), set(), set()
    last_month = months[-1]
    last_series = long_df[long_df["Month"] == last_month]["Number"].dropna().astype(int)
    last_counts = last_series.value_counts()
    for num in num_months.keys():
        if last_counts.get(num, 0) >= hot_thresh:
            hot.add(num)
        elif any(num in long_df[long_df["Month"] == m]["Number"].values for m in latest_months):
            warm.add(num)
        else:
            cold.add(num)
    print(f"\nHot count: {len(hot)}, Warm count: {len(warm)}, Cold count: {len(cold)}")
    return {"hot": hot, "warm": warm, "cold": cold}


# ----------------------- Analysis G: Transition / cycle detection -----------------------
def transition_cycles(long_df, months, min_months_appear=2):
    """
    Detect numbers that appear across multiple months and attempt to find the approximate cycle length
    by analyzing month indices where they appear (month positions).
    """
    # Map month -> index
    month_idx = {m: i for i, m in enumerate(months)}
    appear_months = defaultdict(list)
    for m in months:
        nums = long_df[long_df["Month"] == m]["Number"].dropna().astype(int).unique().tolist()
        for n in nums:
            appear_months[n].append(month_idx[m])

    cycles = []
    for n, idxs in appear_months.items():
        if len(idxs) >= min_months_appear:
            # compute diffs between consecutive months indices
            diffs = [idxs[i+1] - idxs[i] for i in range(len(idxs)-1)]
            avg_cycle = round(np.mean(diffs), 2) if diffs else None
            cycles.append({"Number": n, "MonthsAppeared": len(idxs), "MonthIndices": idxs, "AvgMonthCycle": avg_cycle})
    cycles_df = pd.DataFrame(cycles).sort_values(["MonthsAppeared", "AvgMonthCycle"], ascending=[False, True])
    print("\nTransition / Cycle table (numbers appearing across multiple months):")
    if not cycles_df.empty:
        print(tabulate(cycles_df.head(50), headers="keys", tablefmt="pretty"))
    else:
        print("No multi-month numbers found.")
    return cycles_df

# ----------------------- Analysis: Numbers Never Appeared -----------------------
def numbers_never_appeared(long_df, all_range=range(0, 100)):
    """Show numbers from 0–99 that never appeared in the dataset."""
    appeared = set(long_df["Number"].dropna().astype(int).unique())
    all_nums = set(all_range)
    missing = sorted(list(all_nums - appeared))
    print(f"\nTotal numbers never appeared: {len(missing)}")
    print("Missing numbers:", missing)
    return missing



# ----------------------- Full Report + Menu -----------------------
def generate_full_report(df, filename):
    months, long, raw_df = preprocess(df)
    print(f"\nDataset months detected: {months}\nTotal records (long): {len(long)}")

    while True:
        print("\n--- ANALYSIS MENU ---")
        print("1. Frequency-Persistence Heatmap")
        print("2. Recurrence Lag Analysis (repeats & gaps)")
        print("3. Date-of-month patterns")
        print("4. Digit composition (last/first digit)")
        print("5. Parity & High/Low trends")
        print("6. Hot / Warm / Cold classification")
        print("7. Transition / cycle detection (multi-month)")
        print("8. Show numbers that never appeared")
        print("9. Run all analyses and save summary CSVs")
        print("10. Exit menu")

        c = input("Choose option: ").strip()
        if c == "1":
            pivot = frequency_persistence_heatmap(long, months, save=True)
        elif c == "2":
            reports = recurrence_lag_analysis(long, months, save=True)
        elif c == "3":
            date_counts, top_by_date = date_of_month_patterns(long, months, save=True)
            # print an example top_by_date for date 1..5
            for d in sorted(top_by_date.keys())[:5]:
                print(f"\nTop numbers for date {d}:")
                print(tabulate(top_by_date[d].head(10), headers="keys", tablefmt="pretty"))
        elif c == "4":
            ld, fd = digit_composition(long, save=True)
        elif c == "5":
            df_rep = parity_highlow_trends(long, months, save=True)
        elif c == "6":
            hwc = hot_warm_cold(long, months, hot_thresh=2, warm_window_months=2)
            print("Hot sample:", sorted(list(hwc["hot"])[:20]))
        elif c == "7":
            cycles = transition_cycles(long, months)
        elif c == "8":
            missing = numbers_never_appeared(long)
        elif c == "9":
            # run all and save CSVs
            pivot = frequency_persistence_heatmap(long, months, save=True)
            reports = recurrence_lag_analysis(long, months, save=True)
            date_counts, top_by_date = date_of_month_patterns(long, months, save=True)
            ld, fd = digit_composition(long, save=True)
            df_rep = parity_highlow_trends(long, months, save=True)
            hwc = hot_warm_cold(long, months, hot_thresh=2, warm_window_months=2)
            cycles = transition_cycles(long, months)
            # save key outputs
            pivot.to_csv("frequency_pivot.csv")
            # save repeats per month
            for m, dfm in reports.items():
                if not dfm.empty:
                    dfm.to_csv(f"repeats_{m}.csv", index=False)
            print("\nAll outputs saved to current folder.")
        elif c == "10":
            break
        else:
            print("Invalid option.")

    print("Done.")


def main():
    result = pick_file()
    if not result:
        return
    df, filename = result
    generate_full_report(df, filename)


if __name__ == "__main__":
    main()
