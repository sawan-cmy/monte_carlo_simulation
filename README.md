# Monte Carlo Simulation for Portfolio Analysis

A Python project demonstrating Monte Carlo simulations for analyzing portfolio risk and returns using real stock market data.

## 📚 Learning Objectives

This project teaches you:

- **Monte Carlo Simulations**: Understanding random sampling methods for risk analysis
- **Portfolio Theory**: How to analyze diversified investment portfolios
- **Statistical Risk Metrics**: Value at Risk (VaR) and Conditional Value at Risk (CVaR)
- **Financial Data**: Working with real stock data using `yfinance`
- **NumPy & Linear Algebra**: Matrix operations, Cholesky decomposition, covariance matrices
- **Data Visualization**: Plotting simulation results with Matplotlib

## 🎯 What It Does

The simulation:

1. **Fetches Historical Data**: Downloads 5 years of stock price data for AAPL, MSFT, GOOGL, and AMZN
2. **Calculates Returns**: Computes daily percentage returns and covariance matrix
3. **Generates Random Weights**: Creates random portfolio allocations
4. **Runs Monte Carlo Simulations**: 
   - Simulates 100 possible portfolio trajectories
   - Projects 100 days into the future
   - Uses Cholesky decomposition to maintain correlation between stocks
5. **Calculates Risk Metrics**:
   - **VaR (Value at Risk)**: Maximum loss at 95% confidence level
   - **CVaR (Conditional Value at Risk)**: Average loss in worst-case scenarios

## 📊 Key Concepts

### Monte Carlo Method
Instead of calculating exact outcomes, we generate thousands of random scenarios based on historical data patterns. This helps us understand the range of possible outcomes.

### Cholesky Decomposition
```
L = np.linalg.cholesky(cov_matrix)
```
Decomposes the covariance matrix so we can generate correlated random returns that match historical relationships between stocks.

### Value at Risk (VaR)
The maximum loss you can expect with 95% confidence over your time horizon.

### Conditional Value at Risk (CVaR)
The average loss in scenarios worse than the VaR threshold—better for understanding tail risk.

## 🚀 Installation

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Setup

```bash
# Clone or navigate to project directory
cd monte_carlo_simulation

# Create virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install numpy matplotlib pandas yfinance
```

## 📁 Project Structure

```
monte_carlo_simulation/
├── main.py          # Complete working version with all fixes
├── main1.py         # Version with intentional bugs for learning
└── README.md        # This file
```

## 💻 Usage

### Run the simulation:

```bash
python main.py
```

### Expected Output:

```
VaR $X,XXX.XX
CVaR $X,XXX.XX
```

Plus a visualization showing 100 possible portfolio trajectories over 100 days.

## 🔍 Code Walkthrough

### 1. Data Retrieval
```python
def get_data(stocks, start, end):
    stock_data = yf.download(stocks, start=start, end=end, auto_adjust=True)['Close']
    returns = stock_data.pct_change().dropna()
    mean_return = returns.mean()
    cov_matrix = returns.cov()
    return mean_return, cov_matrix
```
Downloads historical prices and calculates statistics needed for simulation.

### 2. Random Portfolio Weights
```python
weights = np.random.random(len(mean_return))
weights /= np.sum(weights)
```
Creates random allocations that sum to 100%.

### 3. Monte Carlo Loop
```python
for m in range(mc_simulations):
    Z = np.random.normal(size=(T, len(weights)))      # Random normal values
    daily_returns = mean_return.values + (Z @ L.T)    # Apply correlation
    portfolio_returns = daily_returns @ weights       # Apply allocation weights
    portfolio_sims[:, m] = np.cumprod(portfolio_returns + 1) * initial_portfolio
```
Generates each simulation path by compounding daily returns.

### 4. Risk Metrics
```python
def mcVaR(returns, alpha=5):
    """Returns the (alpha)th percentile of returns."""
    return np.percentile(returns, alpha)

def mcCVaR(returns, alpha=5):
    """Returns the average of returns below VaR."""
    belowVar = returns <= mcVaR(returns, alpha=alpha)
    return returns[belowVar].mean()
```

## 🛠️ Customization

Modify these parameters in the code:

```python
stock_list = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']  # Change stocks
mc_simulations = 100    # More simulations = higher accuracy, slower runtime
T = 100                 # Projection period in days
initial_portfolio = 10000  # Starting capital
alpha = 5               # Risk confidence level (5% tail)
```

## 📈 Interpreting Results

- **Higher VaR/CVaR** = Riskier portfolio
- **More spread in simulations** = Higher volatility
- **Different random seeds** = Different results (this is expected in Monte Carlo methods)

## 🎓 Differences Between Files

**main.py**: Production-ready with correct implementations

**main1.py**: Contains intentional bugs to practice debugging:
- Missing imports
- Incorrect return statements
- Missing raise keywords

## 🔗 References

- [Value at Risk (VaR)](https://en.wikipedia.org/wiki/Value_at_risk)
- [Conditional Value at Risk (CVaR)](https://en.wikipedia.org/wiki/Expected_shortfall)
- [Monte Carlo Method](https://en.wikipedia.org/wiki/Monte_Carlo_method)
- [NumPy Linear Algebra](https://numpy.org/doc/stable/reference/routines.linalg.html)
- [yfinance Documentation](https://github.com/ranaroussi/yfinance)

## 📝 Learning Exercises

1. **Change the portfolio stocks** and observe how VaR changes
2. **Increase mc_simulations** to 1000 and compare accuracy
3. **Extend T to 250 days** (1 trading year) and see long-term risk
4. **Plot the distribution** of final portfolio values with `plt.hist(portfolio_sims[-1, :])`
5. **Add a new risk metric** like Sharpe Ratio or Maximum Drawdown
6. **Compare results** with equal-weight portfolio vs. random weights

## ⚠️ Disclaimer

This is for educational purposes only. Real investment decisions should consider many more factors and professional financial advice.

## 🤝 Contributing

Improvements welcome! Potential enhancements:
- Add more risk metrics (Sharpe Ratio, Drawdown, etc.)
- Implement different weight optimization methods
- Add parametric VaR for comparison
- Create interactive visualization

---

**Happy Learning! 📊**
