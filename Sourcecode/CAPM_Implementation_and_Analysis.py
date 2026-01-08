class CAPMAnalyzer:
    """
    Implements Capital Asset Pricing Model analysis
    """
    
    def __init__(self, economy, market_weights):
        self.economy = economy
        self.market_weights = market_weights
        self.returns = (economy.payoffs.T / economy.prices).T - 1
        self.market_returns = self.calculate_market_returns()
    
    def calculate_market_returns(self):
        """Calculate market portfolio returns in each state"""
        market_payoff = self.market_weights @ self.economy.payoffs
        market_price = self.market_weights @ self.economy.prices
        market_returns = market_payoff / market_price - 1
        
        return market_returns
    
    def calculate_beta(self, asset_index):
        """
        Calculate beta for a specific asset
        β = Cov(asset_returns, market_returns) / Var(market_returns)
        """
        asset_returns = self.returns[asset_index]
        
        # Weight by probabilities
        weighted_asset = asset_returns * np.sqrt(self.economy.probabilities)
        weighted_market = self.market_returns * np.sqrt(self.economy.probabilities)
        
        covariance = np.dot(weighted_asset, weighted_market)
        market_variance = np.dot(weighted_market, weighted_market)
        
        beta = covariance / market_variance if market_variance != 0 else 0
        
        return beta
    
    def security_market_line(self, risk_free_rate):
        """
        Security Market Line: E(r_i) = r_f + β_i * (E(r_m) - r_f)
        """
        market_return = np.dot(self.market_returns, self.economy.probabilities)
        market_premium = market_return - risk_free_rate
        
        print(f"\nSecurity Market Line:")
        print(f"Risk-free rate: {risk_free_rate:.2%}")
        print(f"Market return: {market_return:.2%}")
        print(f"Market risk premium: {market_premium:.2%}")
        
        betas = []
        capm_returns = []
        
        for i in range(self.economy.assets):
            beta = self.calculate_beta(i)
            expected_capm = risk_free_rate + beta * market_premium
            actual_return = self.economy.calculate_expected_returns()[i]
            
            betas.append(beta)
            capm_returns.append(expected_capm)
            
            print(f"\nAsset {i+1}:")
            print(f"  Beta: {beta:.3f}")
            print(f"  CAPM Expected Return: {expected_capm:.2%}")
            print(f"  Actual Expected Return: {actual_return:.2%}")
            print(f"  Alpha (Actual - CAPM): {actual_return - expected_capm:.2%}")
        
        return betas, capm_returns
    
    def test_capm_assumptions(self):
        """
        Test CAPM assumptions and limitations
        """
        print("\n" + "="*50)
        print("CAPM ASSUMPTIONS TEST")
        print("="*50)
        
        # 1. Check if market portfolio is efficient
        print("\n1. Market Portfolio Efficiency:")
        # This would require checking if market portfolio lies on efficient frontier
        
        # 2. Check if only systematic risk is priced
        print("\n2. Systematic vs. Idiosyncratic Risk:")
        market_variance = np.var(self.market_returns)
        
        for i in range(self.economy.assets):
            asset_variance = np.var(self.returns[i])
            beta = self.calculate_beta(i)
            systematic_risk = (beta**2) * market_variance
            idiosyncratic_risk = asset_variance - systematic_risk
            
            print(f"Asset {i+1}:")
            print(f"  Total Variance: {asset_variance:.6f}")
            print(f"  Systematic: {systematic_risk:.6f} ({systematic_risk/asset_variance:.1%})")
            print(f"  Idiosyncratic: {idiosyncratic_risk:.6f} ({idiosyncratic_risk/asset_variance:.1%})")
        
        # 3. Example of limitation: same statistics, different preferences
        print("\n3. CAPM Limitation Example:")
        print("Consider two assets with same expected return and volatility,")
        print("but different state payoffs. CAPM treats them identically,")
        print("but investors might have strong preferences for one over the other.")
        
        # Create example
        example_payoffs = np.array([
            [20, 0, 0],   # Asset A: pays in state 1
            [0, 20, 0]    # Asset B: pays in state 2
        ])
        
        example_prices = np.array([10, 10])  # Same price
        example_probs = np.array([0.33, 0.33, 0.34])
        
        example_returns = (example_payoffs.T / example_prices).T - 1
        
        print(f"\nExample Assets:")
        print(f"Asset A returns by state: {example_returns[0]}")
        print(f"Asset B returns by state: {example_returns[1]}")
        print(f"Asset A expected return: {np.dot(example_returns[0], example_probs):.2%}")
        print(f"Asset B expected return: {np.dot(example_returns[1], example_probs):.2%}")
        print(f"Asset A volatility: {np.std(example_returns[0]):.2%}")
        print(f"Asset B volatility: {np.std(example_returns[1]):.2%}")
        print("\nDespite identical risk-return statistics,")
        print("investors might prefer Asset A if they need payoff in state 1,")
        print("or Asset B if they need payoff in state 2.")

# Example usage
market_weights = np.array([0.4, 0.3, 0.3])  # Example market portfolio weights
capm = CAPMAnalyzer(economy, market_weights)
betas, capm_returns = capm.security_market_line(risk_free=0.03)
capm.test_capm_assumptions()