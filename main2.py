# ====================== Import Libraries ======================
import os
import pandas as pd
import matplotlib.pyplot as plt
from tabulate import tabulate

# ====================== Config ======================
DATA_DIR = "data"  # folder where your CSVs are stored

# ====================== Load Data ======================
def load_city_year_data(data_dir):
    print("\n[DEBUG] Looking for CSV files in:", data_dir)
    files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    print("[DEBUG] Found", len(files), "CSV files:", files)

    city_data = {}

    for file in files:
        print(f"\n[DEBUG] --- Loading file: {file} ---")
        file_path = os.path.join(data_dir, file)

        city_name = ''.join([c for c in file if not c.isdigit()]).replace(".csv", "")
        year_from_name = ''.join([c for c in file if c.isdigit()])

        df = pd.read_csv(file_path, on_bad_lines="skip", encoding="utf-8-sig")
        print(f"[DEBUG] CSV read successfully: shape={df.shape}")
        print("[DEBUG] Columns before processing:", list(df.columns))

        # ✅ Extract year from first header cell if possible
        try:
            year_from_file = int(df.columns[0])
            df.rename(columns={df.columns[0]: "Date"}, inplace=True)
            year = year_from_file
            print(f"[DEBUG] Detected year from header: {year}")
        except:
            year = int(year_from_name)
            df.rename(columns={df.columns[0]: "Date"}, inplace=True)

        # ✅ Clean "--" and convert to numbers
        print("[DEBUG] Cleaning data and converting numeric columns...")
        df = df.replace("--", pd.NA)
        for col in df.columns:
            if col != "Date":
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["Year"] = year
        df["City"] = city_name.capitalize()

        print("[DEBUG] Processed columns:", list(df.columns))
        print("[DEBUG] Sample data:")
        print(df.head(3))

        # ✅ Store
        if city_name not in city_data:
            city_data[city_name] = {}
        city_data[city_name][year] = df

    print("\n[DEBUG] Finished loading all CSV files.\n")
    return city_data



# ====================== Month Selection ======================
def select_months():
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    print("\nAvailable months:")
    for i, m in enumerate(months, 1):
        print(f"{i}. {m}")
    start = int(input("Enter start month number (1-12): "))
    end = int(input("Enter end month number (1-12): "))
    selected = months[start-1:end]
    print(f"[DEBUG] Selected months: {selected}")
    return selected


# ====================== Stats Function ======================
# ====================== Stats Function (Enhanced) ======================
def month_wise_stats(df, months):
    print("\n[DEBUG] Calculating month-wise stats...")
    results = []

    for m in months:
        if m not in df.columns:
            print(f"[WARNING] Month {m} not found in columns, skipping.")
            continue

        month_series = df[m].dropna().astype(int)
        if month_series.empty:
            print(f"[WARNING] Month {m} has no data.")
            continue

        total = len(month_series)
        odd = (month_series % 2 != 0).sum()
        even = (month_series % 2 == 0).sum()
        gt_50 = (month_series > 50).sum()
        lt_50 = (month_series <= 50).sum()
        avg = month_series.mean()

        # ✅ New Calculations
        odd_gt_50 = ((month_series % 2 != 0) & (month_series > 50)).sum()
        even_lt_50 = ((month_series % 2 == 0) & (month_series <= 50)).sum()

        results.append([
            m, total, odd, even, gt_50, lt_50, odd_gt_50, even_lt_50, round(avg, 2)
        ])

    if not results:
        print("[ERROR] No valid data found for selected months.")
        return pd.DataFrame()

    # ✅ Updated Table Columns
    stats = pd.DataFrame(
        results,
        columns=[
            "Month", "Total", "Odd", "Even", ">50", "<=50",
            "Odd>50", "Even<=50", "Avg"
        ]
    )

    print("\n=== Month-wise Stats ===")
    print(tabulate(stats, headers='keys', tablefmt='pretty'))
    return stats


# ====================== Frequency Analysis ======================
# ====================== Frequency Analysis (Month-wise) ======================
def number_frequency_analysis(df, months):
    print("\n[DEBUG] Performing frequency analysis month-wise...")

    all_results = {}

    for m in months:
        if m not in df.columns:
            print(f"[WARNING] {m} not found in data, skipping.")
            continue

        series = df[m].dropna().astype(int)
        if series.empty:
            print(f"[WARNING] No data for month {m}, skipping.")
            continue

        freq = series.value_counts().sort_values(ascending=False)
        top10 = freq.head(10)
        result = pd.DataFrame({"Number": top10.index, "Frequency": top10.values})
        all_results[m] = result

        print(f"\n=== 🔥 Top 10 Most Frequent Numbers for {m} ===")
        print(tabulate(result, headers='keys', tablefmt='pretty'))

        # Optional: Plot month-wise frequency chart
        plt.figure(figsize=(8,4))
        plt.bar(result["Number"].astype(str), result["Frequency"])
        plt.title(f"Top 10 Frequencies - {m}")
        plt.xlabel("Number")
        plt.ylabel("Frequency")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()

    if not all_results:
        print("[ERROR] No valid month data found for frequency analysis.")

    return all_results



# ====================== Plot Function ======================
def plot_month_data(df, months, title):
    print("\n[DEBUG] Plotting month data...")
    plt.figure(figsize=(12,6))
    for m in months:
        if m in df.columns:
            plt.plot(df["Date"], df[m], marker='o', label=m)
        else:
            print(f"[WARNING] {m} not found in dataframe.")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Number")
    plt.xticks(df["Date"])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ====================== Repeat Gap Analysis ======================
def repeat_gap_analysis(df, months):
    print("\n[DEBUG] Performing repeat gap analysis (day gaps between repeated numbers)...")

    for m in months:
        if m not in df.columns:
            print(f"[WARNING] {m} not found in data, skipping.")
            continue

        series = df[["Date", m]].dropna()
        series[m] = series[m].astype(int)

        repeated_numbers = series[m].value_counts()
        repeated_numbers = repeated_numbers[repeated_numbers > 1]  # only numbers that repeat

        if repeated_numbers.empty:
            print(f"[INFO] No repeated numbers found in {m}.")
            continue

        results = []

        for num in repeated_numbers.index:
            dates = series.loc[series[m] == num, "Date"].astype(int).sort_values().tolist()
            if len(dates) > 1:
                # Calculate gaps between repeated appearances
                gaps = [dates[i+1] - dates[i] for i in range(len(dates)-1)]
                avg_gap = sum(gaps) / len(gaps)
                results.append([num, len(dates), len(gaps), round(avg_gap, 2)])
        
        results_df = pd.DataFrame(results, columns=["Number", "Total_Appearances", "Repetitions", "Avg_Day_Gap"])
        results_df = results_df.sort_values(by="Repetitions", ascending=False)

        print(f"\n=== 🔁 Repeat Gap Analysis for {m} ===")
        print(tabulate(results_df, headers='keys', tablefmt='pretty', showindex=False))

        # Optional: plot top repeated numbers for that month
        plt.figure(figsize=(8,4))
        plt.bar(results_df["Number"].astype(str), results_df["Repetitions"])
        plt.title(f"Repetitions per Number - {m}")
        plt.xlabel("Number")
        plt.ylabel("Repetitions Count")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()

    print("\n[DEBUG] Repeat gap analysis completed.\n")



# ====================== Main Function ======================
def main():
    print("\n==================== Starting Program ====================")
    city_data = load_city_year_data(DATA_DIR)
    if not city_data:
        print("[ERROR] No city data loaded. Exiting.")
        return

    print("\n[DEBUG] Cities loaded:", list(city_data.keys()))

    # --- Choose City ---
    available_cities = list(city_data.keys())
    print("\nAvailable Games / Cities:")
    for i, city in enumerate(available_cities, 1):
        print(f"{i}. {city.capitalize()}")
    city_choice = int(input("Select a city/game number: "))
    selected_city = available_cities[city_choice-1]
    print(f"[DEBUG] Selected city: {selected_city}")

    # --- Choose Year ---
    available_years = sorted(city_data[selected_city].keys())
    print("\nAvailable Years:")
    for i, yr in enumerate(available_years, 1):
        print(f"{i}. {yr}")
    year_choice = int(input("Select a year number: "))
    selected_year = available_years[year_choice-1]
    print(f"[DEBUG] Selected year: {selected_year}")

    df = city_data[selected_city][selected_year]
    print(f"[DEBUG] DataFrame shape: {df.shape}")
    print(f"[DEBUG] Columns: {list(df.columns)}")

    # --- Choose Months ---
    months = select_months()

    print(f"\n=== Showing data for {selected_city.capitalize()} ({selected_year}, {months[0]} to {months[-1]}) ===")
    cols_to_show = ["Date"] + [m for m in months if m in df.columns]
    print(f"[DEBUG] Columns to display: {cols_to_show}")
    print(df[cols_to_show].head(10))

    # --- Stats + Plot + Frequency ---
    stats = month_wise_stats(df, months)
    if stats.empty:
        print("[ERROR] No valid monthly stats found. Skipping plots and frequency.")
        return

    plot_month_data(df, months, f"{selected_city.capitalize()} {selected_year} ({months[0]}-{months[-1]})")
    number_frequency_analysis(df, months)
    print("\n==================== Program Completed ====================")
    


# ====================== Run ======================
if __name__ == "__main__":
    main()
