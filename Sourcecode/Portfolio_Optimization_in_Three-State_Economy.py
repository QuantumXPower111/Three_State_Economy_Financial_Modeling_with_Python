class PortfolioOptimizer:
    """
    Implements portfolio optimization in three-state economy
    """
    
    def __init__(self, economy):
        self.economy = economy
        self.expected_returns = economy.calculate_expected_returns()
        self.covariance = economy.calculate_covariance_matrix()
    
    def minimum_variance_portfolio(self):
        """
        Calculate minimum variance portfolio
        Returns weights that minimize portfolio variance
        """
        n = self.economy.assets
        
        # Objective function: portfolio variance
        def portfolio_variance(weights):
            return weights.T @ self.covariance @ weights
        
        # Constraints: weights sum to 1
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        
        # Bounds: weights between -1 and 1 (allowing short selling)
        bounds = [(-1, 1) for _ in range(n)]
        
        # Initial guess: equal weights
        initial_weights = np.ones(n) / n
        
        # Optimize
        result = minimize(portfolio_variance, initial_weights,
                         constraints=constraints, bounds=bounds)
        
        if result.success:
            mvp_weights = result.x
            mvp_variance = result.fun
            mvp_return = mvp_weights @ self.expected_returns
            
            print("\nMinimum Variance Portfolio:")
            print(f"Weights: {mvp_weights}")
            print(f"Expected Return: {mvp_return:.2%}")
            print(f"Variance: {mvp_variance:.6f}")
            print(f"Volatility: {np.sqrt(mvp_variance):.2%}")
            
            return mvp_weights
        else:
            print("Optimization failed")
            return None
    
    def efficient_frontier(self, target_returns=None):
        """
        Calculate efficient frontier
        Returns weights for portfolios on efficient frontier
        """
        n = self.economy.assets
        
        if target_returns is None:
            # Generate target returns between min and max expected returns
            min_return = np.min(self.expected_returns)
            max_return = np.max(self.expected_returns)
            target_returns = np.linspace(min_return, max_return, 20)
        
        efficient_portfolios = []
        
        for target in target_returns:
            # Objective: minimize variance
            def portfolio_variance(weights):
                return weights.T @ self.covariance @ weights
            
            # Constraints: return = target, weights sum to 1
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w: w @ self.expected_returns - target}
            ]
            
            bounds = [(-1, 1) for _ in range(n)]
            initial_weights = np.ones(n) / n
            
            result = minimize(portfolio_variance, initial_weights,
                            constraints=constraints, bounds=bounds)
            
            if result.success:
                efficient_portfolios.append({
                    'weights': result.x,
                    'return': target,
                    'variance': result.fun,
                    'volatility': np.sqrt(result.fun)
                })
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(efficient_portfolios)
        
        print("\nEfficient Frontier Samples:")
        print(df[['return', 'volatility']].head())
        
        return df
    
    def capital_market_line(self, risk_free_rate):
        """
        Calculate Capital Market Line
        Requires risk-free asset
        """
        # Find tangency portfolio (maximize Sharpe ratio)
        n = self.economy.assets
        
        def negative_sharpe(weights):
            portfolio_return = weights @ self.expected_returns
            portfolio_vol = np.sqrt(weights.T @ self.covariance @ weights)
            sharpe = (portfolio_return - risk_free_rate) / portfolio_vol
            return -sharpe  # Negative for minimization
        
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
        bounds = [(-1, 1) for _ in range(n)]
        initial_weights = np.ones(n) / n
        
        result = minimize(negative_sharpe, initial_weights,
                         constraints=constraints, bounds=bounds)
        
        if result.success:
            tangency_weights = result.x
            tangency_return = tangency_weights @ self.expected_returns
            tangency_vol = np.sqrt(tangency_weights.T @ self.covariance @ tangency_weights)
            sharpe_ratio = (tangency_return - risk_free_rate) / tangency_vol
            
            print("\nTangency Portfolio (Market Portfolio):")
            print(f"Weights: {tangency_weights}")
            print(f"Return: {tangency_return:.2%}")
            print(f"Volatility: {tangency_vol:.2%}")
            print(f"Sharpe Ratio: {sharpe_ratio:.3f}")
            
            # CML equation: E(r_p) = r_f + (E(r_m) - r_f) / σ_m * σ_p
            def cml_return(volatility):
                return risk_free_rate + sharpe_ratio * volatility
            
            return {
                'tangency_weights': tangency_weights,
                'sharpe_ratio': sharpe_ratio,
                'cml_function': cml_return
            }
        
        return None

# Example usage
optimizer = PortfolioOptimizer(economy)
mvp = optimizer.minimum_variance_portfolio()
efficient_df = optimizer.efficient_frontier()

# Assuming we found a risk-free rate
risk_free = economy.find_risk_free_rate()
if risk_free is not None:
    cml = optimizer.capital_market_line(risk_free)