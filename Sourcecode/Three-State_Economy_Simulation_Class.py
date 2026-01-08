import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class ThreeStateEconomy:
    """
    Simulates a three-state economy with multiple financial assets
    """
    
    def __init__(self, states=3, assets=2):
        """
        Initialize a three-state economy
        
        Parameters:
        -----------
        states : int
            Number of possible future states (default: 3)
        assets : int
            Number of financial assets
        """
        self.states = states
        self.assets = assets
        
        # Generate random asset payoffs (positive values)
        np.random.seed(42)  # For reproducibility
        self.payoffs = np.random.rand(assets, states) * 100
        self.prices = np.random.rand(assets) * 50 + 20
        
        # Equal probability measure (can be customized)
        self.probabilities = np.ones(states) / states
        
        print(f"Created {states}-state economy with {assets} assets")
        print(f"Asset prices: {self.prices}")
        print(f"Payoff matrix:\n{self.payoffs}")
    
    def is_market_complete(self):
        """
        Check if market is complete by examining rank of payoff matrix
        Market is complete if payoff matrix has full row rank = number of states
        """
        rank = np.linalg.matrix_rank(self.payoffs)
        is_complete = rank >= min(self.states, self.assets)
        
        print(f"Payoff matrix rank: {rank}")
        print(f"States: {self.states}, Assets: {self.assets}")
        print(f"Market is {'COMPLETE' if is_complete else 'INCOMPLETE'}")
        
        return is_complete
    
    def calculate_expected_returns(self):
        """Calculate expected returns for each asset"""
        expected_payoffs = self.payoffs @ self.probabilities
        expected_returns = expected_payoffs / self.prices - 1
        
        print("\nExpected Returns:")
        for i, er in enumerate(expected_returns):
            print(f"Asset {i+1}: {er:.2%}")
        
        return expected_returns
    
    def calculate_covariance_matrix(self):
        """Calculate covariance matrix of asset returns"""
        # Calculate returns in each state
        returns = (self.payoffs.T / self.prices).T - 1
        
        # Weight by probabilities
        weighted_returns = returns * np.sqrt(self.probabilities)[np.newaxis, :]
        
        covariance = weighted_returns @ weighted_returns.T
        
        print("\nCovariance Matrix:")
        print(covariance)
        
        return covariance
    
    def find_risk_free_rate(self):
        """
        Find risk-free rate if it exists (martingale measure)
        Returns risk-free rate if found, None otherwise
        """
        try:
            # Solve for state prices that reproduce asset prices
            state_prices = np.linalg.lstsq(self.payoffs.T, self.prices, rcond=None)[0]
            
            # Risk-free rate = 1 / sum(state_prices) - 1
            risk_free = 1 / np.sum(state_prices) - 1
            
            print(f"\nRisk-free rate: {risk_free:.2%}")
            return risk_free
            
        except np.linalg.LinAlgError:
            print("\nNo risk-free asset found (market may be incomplete)")
            return None
    
    def check_arbitrage(self):
        """
        Check for arbitrage opportunities using state prices
        Returns True if arbitrage exists
        """
        try:
            # Find state prices using linear programming approach
            from scipy.optimize import linprog
            
            # Objective: minimize sum of state prices
            c = np.ones(self.states)
            
            # Constraints: payoff * state_prices = asset_prices
            A_eq = self.payoffs.T
            b_eq = self.prices
            
            # State prices must be non-negative
            bounds = [(0, None) for _ in range(self.states)]
            
            result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
            
            if result.success:
                state_prices = result.x
                # Arbitrage exists if state prices are negative or inconsistent
                has_arbitrage = np.any(state_prices < -1e-10)
                
                print(f"\nState prices: {state_prices}")
                print(f"Arbitrage {'EXISTS' if has_arbitrage else 'DOES NOT EXIST'}")
                return has_arbitrage
            else:
                print("\nCould not determine arbitrage status")
                return None
                
        except Exception as e:
            print(f"\nError checking arbitrage: {e}")
            return None

# Example usage
economy = ThreeStateEconomy(states=3, assets=3)
economy.is_market_complete()
economy.calculate_expected_returns()
economy.calculate_covariance_matrix()
economy.find_risk_free_rate()
economy.check_arbitrage()