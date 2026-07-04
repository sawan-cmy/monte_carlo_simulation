import numpy as np
import matplotlib.pyplot as plt
import pandas as pd                          # FIX 1: missing import
import yfinance as yf
import datetime as dt


def get_data(stocks, start, end):
    stock_data = yf.download(stocks, start=start, end=end, auto_adjust=True)['Close']
    returns = stock_data.pct_change().dropna()
    mean_return = returns.mean()
    cov_matrix = returns.cov()
    return mean_return, cov_matrix


stock_list = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
end_date = dt.datetime.now()
start_date = end_date - dt.timedelta(days=365 * 5)

mean_return, cov_matrix = get_data(stock_list, start_date, end_date)

weights = np.random.random(len(mean_return))
weights /= np.sum(weights)

mc_simulations = 100
T = 100
initial_portfolio = 10000

L = np.linalg.cholesky(cov_matrix)
portfolio_sims = np.full(shape=(T, mc_simulations), fill_value=0.0)

for m in range(mc_simulations):
    Z = np.random.normal(size=(T, len(weights)))
    daily_returns = mean_return.values + (Z @ L.T)
    portfolio_returns = daily_returns @ weights
    portfolio_sims[:, m] = np.cumprod(portfolio_returns + 1) * initial_portfolio

plt.plot(portfolio_sims)
plt.ylabel("Portfolio Value ($)")
plt.xlabel("Days")
plt.title("Monte Carlo Simulation of Portfolio Value")
#plt.show()


def mcVaR(returns, alpha=5):
    """Input: pandas Series of returns.
    Output: percentile on returns distribution at confidence level alpha."""
    if isinstance(returns, pd.Series):
        return np.percentile(returns, alpha)   # FIX 2: return, not returns
    else:
        raise TypeError("Expected a data type of pandas Series")  # FIX 3: raise


def mcCVaR(returns, alpha=5):
    """Input: pandas Series of returns.
    Output: CVaR (expected shortfall) at confidence level alpha."""
    if isinstance(returns, pd.Series):
        belowVar = returns <= mcVaR(returns, alpha=alpha)
        return returns[belowVar].mean()        # FIX 4: return, not returns =
    else:
        raise TypeError("Expected a data type of pandas Series")  # FIX 3: raise


portresults = pd.Series(portfolio_sims[-1, :])

VaR  = initial_portfolio - mcVaR(portresults, alpha=5)
CVaR = initial_portfolio - mcCVaR(portresults, alpha=5)

print('VaR ${}'.format(round(VaR, 2)))
print('CVaR ${}'.format(round(CVaR, 2)))