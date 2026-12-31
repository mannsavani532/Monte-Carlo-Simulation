#!/usr/bin/env python
# coding: utf-8

# In[2]:


import yfinance as yf
import pandas as pd
import numpy as np

ticker = "RELIANCE.NS"

data = yf.download(
    ticker,
    period="5y",
    interval="1d",
    auto_adjust=False,
    actions=True,
    progress=False,
    multi_level_index=False
)

# Remove today's incomplete candle, if present
now = pd.Timestamp.now(tz="Asia/Kolkata")

if (
    data.index[-1].date() == now.date()
    and (now.hour < 15 or (now.hour == 15 and now.minute < 30))
):
    data = data.iloc[:-1].copy()

print("Data downloaded successfully!")
print("Shape:", data.shape)
print("Latest date:", data.index[-1].date())

print(data.tail())


# In[3]:


returns = data["Close"].pct_change().dropna()

mc_data = pd.DataFrame({
    "Close": data["Close"].loc[returns.index],
    "Daily_Return": returns
})

print("MONTE CARLO DATA PREPARATION")
print("Total observations:", len(mc_data))
print("Start date:", mc_data.index.min().date())
print("End date:", mc_data.index.max().date())

print("\nReturn statistics:")
print(mc_data["Daily_Return"].describe().round(5))


# In[4]:


mc_data["Trend"] = (
    mc_data["Daily_Return"]
    .rolling(window=20)
    .mean()
)

print("20-day rolling return calculated.")
print(mc_data.tail(10).round(5))


# In[5]:


mc_data["Volatility"] = (
    mc_data["Daily_Return"]
    .rolling(window=20)
    .std()
)

print("TREND DISTRIBUTION")
print(mc_data["Trend"].describe().round(5))

print("\nVOLATILITY DISTRIBUTION")
print(mc_data["Volatility"].describe().round(5))


# In[6]:


# Calculate data-driven trend thresholds
lower_threshold = mc_data["Trend"].quantile(0.25)
upper_threshold = mc_data["Trend"].quantile(0.75)

# Assign market states
mc_data["Market_State"] = np.select(
    [
        mc_data["Trend"] < lower_threshold,
        mc_data["Trend"] > upper_threshold
    ],
    [
        "Bear",
        "Bull"
    ],
    default="Normal"
)

print("MARKET STATE THRESHOLDS")
print("Bear threshold:", round(lower_threshold, 5))
print("Bull threshold:", round(upper_threshold, 5))

print("\nMARKET STATE DISTRIBUTION")
print(
    mc_data["Market_State"]
    .value_counts()
    .to_frame("Number of Days")
)

print("\nMARKET STATE PERCENTAGES")
print(
    (mc_data["Market_State"].value_counts(normalize=True) * 100)
    .round(2)
    .to_frame("Percentage")
)


# In[7]:


# Identify the previous day's market state
mc_data["Previous_State"] = mc_data["Market_State"].shift(1)

# Count transitions between states
transition_counts = pd.crosstab(
    mc_data["Previous_State"],
    mc_data["Market_State"]
)

# Remove the first row containing NaN
transition_counts = transition_counts.reindex(
    index=["Bull", "Bear", "Normal"],
    columns=["Bull", "Bear", "Normal"]
).fillna(0).astype(int)

print("MARKET STATE TRANSITION COUNTS")
print(transition_counts)

# Count total state changes
state_changes = (
    mc_data["Market_State"] != mc_data["Previous_State"]
).sum() - 1

print("\nTotal market state changes:", state_changes)


# In[8]:


# Calculate transition probabilities
transition_matrix = transition_counts.div(
    transition_counts.sum(axis=1),
    axis=0
)

print("MARKOV TRANSITION PROBABILITY MATRIX")
print(transition_matrix.round(4))

print("\nTRANSITION PROBABILITIES (%)")
print((transition_matrix * 100).round(2))


# In[9]:


# Calculate return statistics for each market state
state_statistics = mc_data.groupby("Market_State")["Daily_Return"].agg(
    ["count", "mean", "std", "min", "max"]
)

print("RETURN STATISTICS BY MARKET STATE")
print(state_statistics.round(5))

print("\nRETURN STATISTICS IN PERCENTAGE")
print((state_statistics * 100).round(3))


# In[10]:


# Store historical returns separately for each market state
state_returns = {
    state: mc_data.loc[
        mc_data["Market_State"] == state,
        "Daily_Return"
    ].to_numpy()
    for state in ["Bull", "Bear", "Normal"]
}

print("HISTORICAL RETURN DISTRIBUTIONS")

for state, returns_array in state_returns.items():
    print(f"\n{state} Market:")
    print("Observations:", len(returns_array))
    print("Mean return:", round(np.mean(returns_array) * 100, 3), "%")
    print("Volatility:", round(np.std(returns_array) * 100, 3), "%")


# In[11]:


# Monte Carlo simulation configuration

NUM_SIMULATIONS = 5000
NUM_DAYS = 252

INITIAL_PRICE = float(mc_data["Close"].iloc[-1])
INITIAL_STATE = mc_data["Market_State"].iloc[-1]

STATES = ["Bull", "Bear", "Normal"]

print("MONTE CARLO SIMULATION CONFIGURATION")
print("Number of simulations:", NUM_SIMULATIONS)
print("Trading days per simulation:", NUM_DAYS)
print("Initial stock price:", round(INITIAL_PRICE, 2))
print("Initial market state:", INITIAL_STATE)


# In[14]:


# Initialize simulation arrays
np.random.seed(42)

simulated_prices = np.zeros((NUM_DAYS + 1, NUM_SIMULATIONS))
simulated_states = np.empty(
    (NUM_DAYS + 1, NUM_SIMULATIONS),
    dtype=object
)

# Set initial conditions
simulated_prices[0, :] = INITIAL_PRICE
simulated_states[0, :] = INITIAL_STATE

# Run simulations
for simulation in range(NUM_SIMULATIONS):

    current_state = INITIAL_STATE
    current_price = INITIAL_PRICE

    for day in range(1, NUM_DAYS + 1):

        # Determine next market state
        probabilities = transition_matrix.loc[STATES].loc[
            current_state, STATES
        ].to_numpy()

        current_state = np.random.choice(
            STATES,
            p=probabilities
        )

        # Sample return from the selected market state
        daily_return = np.random.choice(
            state_returns[current_state]
        )

        # Update stock price
        current_price *= (1 + daily_return)

        # Store results
        simulated_prices[day, simulation] = current_price
        simulated_states[day, simulation] = current_state

print("MONTE CARLO SIMULATION COMPLETED!")
print("Simulated paths:", NUM_SIMULATIONS)
print("Trading days:", NUM_DAYS)
print("Total simulated price observations:", simulated_prices.size)


# In[15]:


# Extract final prices from all simulations
final_prices = simulated_prices[-1, :]

print("MONTE CARLO FINAL PRICE ANALYSIS")

print("Initial stock price:", round(INITIAL_PRICE, 2))
print("Mean final price:", round(np.mean(final_prices), 2))
print("Median final price:", round(np.median(final_prices), 2))
print("Minimum final price:", round(np.min(final_prices), 2))
print("Maximum final price:", round(np.max(final_prices), 2))
print("Standard deviation:", round(np.std(final_prices), 2))

print("\nPERCENTILE ANALYSIS")

percentiles = np.percentile(
    final_prices,
    [5, 25, 50, 75, 95]
)

for percentile, value in zip([5, 25, 50, 75, 95], percentiles):
    print(f"{percentile}th percentile: ₹{value:.2f}")

print("\nPROBABILITY ANALYSIS")

prob_profit = np.mean(final_prices > INITIAL_PRICE) * 100
prob_loss = np.mean(final_prices < INITIAL_PRICE) * 100

print(f"Probability of ending above initial price: {prob_profit:.2f}%")
print(f"Probability of ending below initial price: {prob_loss:.2f}%")


# In[25]:


import matplotlib.pyplot as plt

plt.figure(figsize=(14, 7))

# Plot 100 sample paths
for i in range(100):
    plt.plot(
        simulated_prices[:, i],
        alpha=0.12,
        linewidth=1.5
    )

# Calculate daily percentiles
median_path = np.percentile(simulated_prices, 50, axis=1)
lower_path = np.percentile(simulated_prices, 5, axis=1)
upper_path = np.percentile(simulated_prices, 95, axis=1)

# Plot median and confidence range
plt.plot(
    median_path,
    color="black",
    linewidth=2,
    label="Median Price"
)

plt.fill_between(
    range(NUM_DAYS + 1),
    lower_path,
    upper_path,
    alpha=0.15,
    label="5th–95th Percentile Range"
)

plt.axhline(
    INITIAL_PRICE,
    linestyle="--",
    label="Initial Price"
)

plt.title("Monte Carlo Simulation - RELIANCE.NS")
plt.xlabel("Trading Days")
plt.ylabel("Stock Price (₹)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("results/simulation.png", dpi=150, bbox_inches="tight")
plt.show()


# In[17]:


print("SIMULATION PATH SUMMARY")

print("Initial median:", round(median_path[0], 2))
print("Final median:", round(median_path[-1], 2))

print("\n5th–95th percentile range:")
print("Initial:", round(lower_path[0], 2), "-", round(upper_path[0], 2))
print("Final:", round(lower_path[-1], 2), "-", round(upper_path[-1], 2))

print("\nMedian price at selected intervals:")

for day in [0, 63, 126, 189, 252]:
    print(
        f"Day {day}: ₹{median_path[day]:.2f}"
        f" | Range: ₹{lower_path[day]:.2f} – ₹{upper_path[day]:.2f}"
    )


# In[18]:


# Analyze simulated market states

print("SIMULATED MARKET STATE DISTRIBUTION")

all_states = simulated_states[1:, :].flatten()

state_counts = pd.Series(all_states).value_counts()

state_percentages = (
    pd.Series(all_states)
    .value_counts(normalize=True) * 100
)

state_summary = pd.DataFrame({
    "Number of Observations": state_counts,
    "Percentage": state_percentages
})

print(state_summary.round(2))


# Analyze ending market states
print("\nENDING MARKET STATE DISTRIBUTION")

ending_states = pd.Series(
    simulated_states[-1, :]
).value_counts()

print(ending_states.to_frame("Number of Simulations"))


# Calculate state changes per simulation
state_changes_per_path = np.sum(
    simulated_states[1:, :] != simulated_states[:-1, :],
    axis=0
)

print("\nMARKET STATE CHANGE ANALYSIS")
print("Average state changes per year:",
      round(np.mean(state_changes_per_path), 2))
print("Minimum state changes:",
      np.min(state_changes_per_path))
print("Maximum state changes:",
      np.max(state_changes_per_path))


# In[19]:


# Flatten consecutive states from all simulated paths
previous_sim_states = simulated_states[:-1, :].ravel()
next_sim_states = simulated_states[1:, :].ravel()

# Calculate simulated transition counts
sim_transition_counts = pd.crosstab(
    previous_sim_states,
    next_sim_states
).reindex(
    index=STATES,
    columns=STATES,
    fill_value=0
)

# Calculate simulated transition probabilities
sim_transition_matrix = sim_transition_counts.div(
    sim_transition_counts.sum(axis=1),
    axis=0
)

print("SIMULATED TRANSITION PROBABILITIES (%)")
print((sim_transition_matrix * 100).round(2))

print("\nHISTORICAL TRANSITION PROBABILITIES (%)")
print((transition_matrix * 100).round(2))


# In[20]:


# Calculate annual return and risk statistics

initial_price = INITIAL_PRICE

mean_final_price = np.mean(final_prices)
median_final_price = np.median(final_prices)

mean_return = (mean_final_price / initial_price - 1) * 100
median_return = (median_final_price / initial_price - 1) * 100

annual_returns = (final_prices / initial_price - 1) * 100

print("MONTE CARLO ANNUAL PERFORMANCE")
print("--------------------------------")
print(f"Mean Annual Return: {mean_return:.2f}%")
print(f"Median Annual Return: {median_return:.2f}%")
print(f"Best Simulated Return: {np.max(annual_returns):.2f}%")
print(f"Worst Simulated Return: {np.min(annual_returns):.2f}%")
print(f"Standard Deviation of Returns: {np.std(annual_returns):.2f}%")

print("\nPROBABILITY ANALYSIS")
print("--------------------------------")
print(f"Probability of Positive Return: {np.mean(annual_returns > 0) * 100:.2f}%")
print(f"Probability of Negative Return: {np.mean(annual_returns < 0) * 100:.2f}%")


# In[21]:


# Check required results before Excel export

print("FINAL MONTE CARLO RESULTS CHECK")
print("--------------------------------")

print("Historical data:", mc_data.shape)
print("Simulated price matrix:", simulated_prices.shape)
print("Simulated state matrix:", simulated_states.shape)

print("Initial price:", INITIAL_PRICE)
print("Initial market state:", INITIAL_STATE)

print("Number of simulations:", NUM_SIMULATIONS)
print("Simulation horizon:", NUM_DAYS, "days")

print("\nAll major simulation outputs are available.")


# In[23]:


with pd.ExcelWriter("results/Problem_3_Monte_Carlo_Results.xlsx") as w:
    pd.DataFrame({"Percentile": [5, 25, 50, 75, 95], "Final Price": percentiles}).to_excel(w, sheet_name="Percentiles", index=False)
    pd.DataFrame({"Initial Price": [INITIAL_PRICE], "Mean Final Price": [mean_final_price], "Prob Profit %": [prob_profit], "Prob Loss %": [prob_loss]}).to_excel(w, sheet_name="Summary", index=False)
    transition_matrix.to_excel(w, sheet_name="Transition Matrix")
    state_statistics.to_excel(w, sheet_name="State Statistics")
    mc_data.to_excel(w, sheet_name="Historical Data")

from openpyxl import load_workbook

wb = load_workbook("results/Problem_3_Monte_Carlo_Results.xlsx", read_only=True)

print("Workbook verification")
print("---------------------")
print("Number of sheets:", len(wb.sheetnames))
print("Sheet names:")

for sheet in wb.sheetnames:
    ws = wb[sheet]
    print(f"{sheet}: {ws.max_row} rows × {ws.max_column} columns")

wb.close()


# In[ ]:




