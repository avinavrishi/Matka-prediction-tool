# ====================== Import Libraries ======================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tabulate import tabulate  # for console tables

# ====================== Data Loading ======================
def load_data(csv_file):
    """Load data from CSV"""
    df = pd.read_csv(csv_file)
    return df

# ====================== City Selection ======================
def select_cities(all_cities):
    """Ask user to select cities by number"""
    print("\nSelect city/cities to visualize (you can select multiple by comma):")
    for idx, city in enumerate(all_cities, start=1):
        print(f"{idx}. {city}")
    print(f"{len(all_cities)+1}. All Cities")

    user_input = input("Enter your choice numbers (e.g., 1,3 or 6 for all): ")
    selected_cities = []
    choices = [choice.strip() for choice in user_input.split(",")]
    for choice in choices:
        if choice.isdigit():
            choice_num = int(choice)
            if 1 <= choice_num <= len(all_cities):
                selected_cities.append(all_cities[choice_num-1])
            elif choice_num == len(all_cities)+1:
                selected_cities = all_cities
                break

    if not selected_cities:
        print("No valid city selected. Defaulting to all cities.")
        selected_cities = all_cities

    return selected_cities

# ====================== Chart Selection ======================
def select_chart_type():
    print("\nSelect chart/graph type:")
    print("1. Line Chart (Number vs Date)")
    print("2. Frequency Bar Chart")
    print("3. Both Charts")
    choice = input("Enter your choice number: ")
    return {"1": "line", "2": "frequency"}.get(choice, "both")

# ====================== Line Chart Features ======================
def select_line_features():
    print("\nSelect line chart features (enter Y for Yes, N for No):")
    show_annotations = (input("Show annotations on points? (Y/N) [default N]: ").strip().upper() or 'N') == 'Y'
    show_max_min = (input("Highlight Max/Min points? (Y/N) [default N]: ").strip().upper() or 'N') == 'Y'
    show_repeated = (input("Highlight repeated numbers? (Y/N) [default N]: ").strip().upper() or 'N') == 'Y'
    show_moving_avg = (input("Show moving average line? (Y/N) [default N]: ").strip().upper() or 'N') == 'Y'
    return show_annotations, show_max_min, show_repeated, show_moving_avg

def plot_line_chart(df, selected_cities, show_annotations=True, show_max_min=True,
                    show_repeated=True, show_moving_avg=True):
    plt.figure(figsize=(12,6))
    for city in selected_cities:
        numbers = df[city]
        dates = df["Date"]

        plt.plot(dates, numbers, marker='o', label=city)

        if show_annotations:
            for x, y in zip(dates, numbers):
                if not pd.isna(y):
                    plt.text(x, y + 0.5, str(int(y)), fontsize=9, ha='center')

        if show_max_min and not numbers.dropna().empty:
            max_val, min_val = numbers.max(), numbers.min()
            max_date, min_date = dates[numbers.idxmax()], dates[numbers.idxmin()]
            plt.scatter(max_date, max_val, color='green', s=100, edgecolor='black', zorder=5,
                        label=f'{city} Max' if city == selected_cities[0] else "")
            plt.scatter(min_date, min_val, color='red', s=100, edgecolor='black', zorder=5,
                        label=f'{city} Min' if city == selected_cities[0] else "")

        if show_repeated:
            repeated_numbers = numbers[numbers.duplicated(keep=False)].dropna().unique()
            for num in repeated_numbers:
                repeated_dates = dates[numbers == num]
                plt.scatter(repeated_dates, [num]*len(repeated_dates), color='orange', s=80, marker='D', zorder=5,
                            label=f'{city} Repeated' if city == selected_cities[0] else "")

        if show_moving_avg:
            moving_avg = numbers.rolling(window=3, min_periods=1).mean()
            plt.plot(dates, moving_avg, linestyle='--', alpha=0.6)

    plt.xlabel("Date")
    plt.ylabel("Number")
    plt.title("Numbers Trend by City")
    plt.xticks(df["Date"], rotation=45)
    y_ticks = [0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
    plt.yticks(y_ticks)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ====================== Frequency Chart ======================
def plot_frequency_chart(df, selected_cities):
    for city in selected_cities:
        freq = df[city].value_counts().sort_index()
        print(f"\n{city} Frequency:\n{freq}")
        plt.figure(figsize=(10,4))
        sns.barplot(x=freq.index, y=freq.values, palette="viridis")
        plt.title(f"Frequency of Numbers in {city}")
        plt.xlabel("Number")
        plt.ylabel("Count")
        plt.show()

# ====================== Predictions ======================
def predict_next(df, cities_to_predict):
    predictions = {}
    for city in cities_to_predict:
        known_values = df[city].dropna()
        predictions[city] = int(np.round(known_values.mean()))
    return predictions

# ====================== Descriptive Stats ======================
def descriptive_stats(df, selected_cities):
    stats = df[selected_cities].describe().T[['mean','50%','std','min','max']]
    stats.rename(columns={'50%':'median'}, inplace=True)
    print("\n=== Descriptive Statistics ===")
    print(tabulate(stats, headers='keys', tablefmt='pretty'))

# ====================== Correlation Analysis ======================
def correlation_analysis(df, selected_cities):
    corr = df[selected_cities].corr()
    print("\n=== Correlation Matrix ===")
    print(tabulate(corr, headers='keys', tablefmt='pretty'))
    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.show()

# ====================== Top N Frequent Numbers ======================
def top_frequent_numbers(df, selected_cities, top_n=5):
    for city in selected_cities:
        freq = df[city].value_counts().sort_values(ascending=False).head(top_n)
        print(f"\nTop {top_n} frequent numbers in {city}:\n{freq}")

# ====================== Rolling Average Forecast ======================
def plot_rolling_forecast(df, selected_cities, window=3):
    plt.figure(figsize=(12,6))
    for city in selected_cities:
        numbers = df[city]
        dates = df["Date"]
        plt.plot(dates, numbers, marker='o', label=city)
        rolling_avg = numbers.rolling(window=window, min_periods=1).mean()
        plt.plot(dates, rolling_avg, linestyle='--', alpha=0.6, label=f'{city} Rolling Avg (window={window})')
    plt.xlabel("Date")
    plt.ylabel("Number")
    plt.title(f"Rolling Average Forecast (window={window})")
    plt.xticks(df["Date"], rotation=45)
    y_ticks = [0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95]
    plt.yticks(y_ticks)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def number_distribution_stats(df, selected_cities):
    print("\n=== Odd/Even and >50/<50 Counts by City ===")
    results = []
    for city in selected_cities:
        series = df[city].dropna().astype(int)
        odd_count = (series % 2 != 0).sum()
        even_count = (series % 2 == 0).sum()
        greater_50 = (series > 50).sum()
        less_50 = (series < 50).sum()
        results.append([city, odd_count, even_count, greater_50, less_50])

    table = pd.DataFrame(results, columns=["City", "Odd Count", "Even Count", ">50 Count", "<50 Count"])
    print(tabulate(table, headers='keys', tablefmt='pretty'))


# ====================== Main Function ======================
def main():
    csv_file = "numbers_data_nov.csv"  # replace with your CSV file path
    df = load_data(csv_file)

    print("=== First 5 Rows ===")
    print(df.head())
    print("\n=== Check Missing Values ===")
    print(df.isnull().sum())

    all_cities = ["FARIDABAD","GHAZIABAD","GALI","DISAWAR","DAY DELHI"]
    selected_cities = select_cities(all_cities)
    chart_type = select_chart_type()

    if chart_type in ["line", "both"]:
        show_annotations, show_max_min, show_repeated, show_moving_avg = select_line_features()
        plot_line_chart(df, selected_cities, show_annotations, show_max_min, show_repeated, show_moving_avg)

    if chart_type in ["frequency", "both"]:
        plot_frequency_chart(df, selected_cities)

    # Additional analysis
    if input("\nShow descriptive statistics? (Y/N): ").strip().upper() == 'Y':
        descriptive_stats(df, selected_cities)
    if input("Show correlation analysis? (Y/N): ").strip().upper() == 'Y':
        correlation_analysis(df, selected_cities)

    # Top N frequent numbers
    if input("Show Top N frequent numbers? (Y/N): ").strip().upper() == 'Y':
        try:
            n = int(input("Enter N (default 5): ").strip())
            n = n if n > 0 else 5
        except:
            n = 5
        top_frequent_numbers(df, selected_cities, top_n=n)

    # Rolling average forecast
    if input("Show rolling average forecast chart? (Y/N): ").strip().upper() == 'Y':
        try:
            window = int(input("Enter rolling average window (default 3): ").strip())
            window = window if window > 0 else 3
        except:
            window = 3
        plot_rolling_forecast(df, selected_cities, window=window)

    # Predict next day
    cities_to_predict = ["GHAZIABAD","GALI","DISAWAR"]
    predictions = predict_next(df, cities_to_predict)
    print("\n=== Predicted Numbers for Next Day (e.g., Date 26) ===")
    for city, num in predictions.items():
        print(f"{city}: {num}")
    
    number_distribution_stats(df, selected_cities)




# ====================== Run Program ======================
if __name__ == "__main__":
    main()
