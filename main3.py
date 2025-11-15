import os
import pandas as pd
import numpy as np
from tabulate import tabulate
import matplotlib.pyplot as plt

# ====================== Utility Functions ======================

def list_csv_files(folder="data"):
    files = [f for f in os.listdir(folder) if f.endswith(".csv")]
    if not files:
        print("[ERROR] No CSV files found in /data folder.")
        return []
    print("\nAvailable CSV files:")
    for i, f in enumerate(files):
        print(f"{i+1}. {f}")
    return files

def load_csv(folder="data"):
    files = list_csv_files(folder)
    if not files:
        return None
    try:
        choice = int(input("\nSelect file number: "))
        path = os.path.join(folder, files[choice-1])
        print(f"\n[INFO] Loading file: {path}\n")

        df = pd.read_csv(
            path,
            engine="python",
            on_bad_lines="skip",
            sep=",",
            header=0
        )
        df = df.replace("--", np.nan)
        df = df.dropna(how="all")
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        print(f"[INFO] Loaded shape: {df.shape}")
        return df

    except Exception as e:
        print(f"[ERROR] Could not load CSV: {e}")
        return None


# ====================== Analysis Helpers ======================

def base_stats(df):
    print("\n[DEBUG] Generating monthly stats...")
    months = df.columns[1:]
    results = []
    for m in months:
        month_series = pd.to_numeric(df[m], errors="coerce").dropna().astype(int)
        if month_series.empty:
            continue
        odd = (month_series % 2 != 0).sum()
        even = (month_series % 2 == 0).sum()
        gt_50 = (month_series > 50).sum()
        lt_50 = (month_series <= 50).sum()
        avg = round(month_series.mean(), 2)
        results.append([m, len(month_series), odd, even, gt_50, lt_50, avg])
    stats = pd.DataFrame(results, columns=["Month", "Total", "Odd", "Even", ">50", "<=50", "Avg"])
    print(tabulate(stats, headers="keys", tablefmt="pretty"))
    return stats


# ====================== Repeated Number Finder ======================

def repeated_numbers(df):
    print("\n[INFO] Analyzing repeated numbers (within & across months)...\n")

    months = df.columns[1:]
    all_month_repeats = {}  # store which numbers repeat in which months

    # 1️⃣ First pass: find repeated numbers per month
    month_repeat_details = {}
    for m in months:
        month_series = pd.to_numeric(df[m], errors="coerce").dropna().astype(int)
        if month_series.empty:
            continue

        freq = month_series.value_counts()
        repeated_nums = freq[freq > 1].index.tolist()
        month_repeat_details[m] = repeated_nums

        for n in repeated_nums:
            all_month_repeats.setdefault(n, []).append(m)

    # 2️⃣ Second pass: print detailed table for each month
    for m in months:
        month_series = pd.to_numeric(df[m], errors="coerce").dropna().astype(int)
        if month_series.empty:
            continue

        print(f"\n📅 {m} — Detailed Repetition Report")
        freq = month_series.value_counts()
        repeated = freq[freq > 1]

        if repeated.empty:
            print("   No repeated numbers found in this month.")
            continue

        data = []
        for num in repeated.index:
            positions = month_series[month_series == num].index.tolist()
            gaps = [positions[i+1] - positions[i] for i in range(len(positions)-1)]
            avg_gap = round(np.mean(gaps), 2) if gaps else "-"
            months_appeared = len([mo for mo in months if num in pd.to_numeric(df[mo], errors="coerce").dropna().astype(int).values])
            months_repeated = len(all_month_repeats.get(num, []))

            data.append([
                num,
                int(repeated[num]),
                avg_gap,
                months_appeared,
                months_repeated
            ])

        df_rep = pd.DataFrame(data, columns=[
            "Number", 
            "Times Repeated", 
            "Avg Days Between", 
            "Months Appeared In", 
            "Months Repeated In"
        ])
        print(tabulate(df_rep, headers="keys", tablefmt="pretty"))



# ====================== Strategy Simulator ======================

def simulate_strategy(df, strategy_name):
    print(f"\n[INFO] Running Strategy: {strategy_name}")
    months = df.columns[1:]
    pl_results = []
    for m in months:
        month_series = pd.to_numeric(df[m], errors="coerce").dropna().astype(int)
        if month_series.empty:
            continue

        total_days = len(month_series)
        stake_per_day = 5 * 50  # Played 50 numbers daily
        total_stake = total_days * stake_per_day

        if strategy_name == "even_all":
            condition = (month_series % 2 == 0)
        elif strategy_name == "even_gt50":
            condition = (month_series % 2 == 0) & (month_series > 50)
        elif strategy_name == "hot_numbers":
            freq = month_series.value_counts().head(10).index
            condition = month_series.isin(freq)
        elif strategy_name == "hybrid_even_gt50_recent":
            recent_nums = month_series.tail(30).unique()
            exclude_recent3 = month_series.tail(3).unique()
            playable = [n for n in recent_nums if n not in exclude_recent3 and n > 50 and n % 2 == 0]
            condition = month_series.isin(playable)
        else:
            continue

        wins = condition.sum()
        profit = wins * (5 * 100)
        net = profit - total_stake
        pl_results.append([m, total_days, wins, total_stake, profit, net])

    df_res = pd.DataFrame(pl_results, columns=["Month", "Days", "Wins", "Stake", "Profit", "Net P/L"])
    print(tabulate(df_res, headers="keys", tablefmt="pretty"))
    print(f"\nTotal Net P/L for {strategy_name}: ₹{df_res['Net P/L'].sum():,.2f}\n")

    return df_res


# ====================== Chart ======================

def plot_pl(results_dict):
    plt.figure(figsize=(10,6))
    for name, df in results_dict.items():
        plt.plot(df["Month"], df["Net P/L"], marker="o", label=name)
    plt.title("Monthly Profit/Loss Comparison by Strategy")
    plt.xlabel("Month")
    plt.ylabel("Net P/L (₹)")
    plt.legend()
    plt.grid(True)
    plt.show()


# ====================== Main Menu ======================

def main():
    print("\n=== 📊 Matka Strategy Analyzer ===\n")
    df = load_csv()
    if df is None:
        return

    while True:
        print("\n1. View Base Stats")
        print("2. Run Strategy Simulations")
        print("3. Show Repeated Numbers")
        print("4. Exit")

        choice = input("\nSelect an option: ")

        if choice == "1":
            base_stats(df)
        elif choice == "2":
            results = {}
            for s in ["even_all", "even_gt50", "hot_numbers", "hybrid_even_gt50_recent"]:
                results[s] = simulate_strategy(df, s)
            plot_pl(results)
        elif choice == "3":
            repeated_numbers(df)
        elif choice == "4":
            print("Exiting...")
            break
        else:
            print("Invalid option! Try again.")

if __name__ == "__main__":
    main()
