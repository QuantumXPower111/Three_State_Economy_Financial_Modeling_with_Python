class ThreeStateVisualizer:
    """
    Visualization tools for three-state economy analysis
    """
    
    @staticmethod
    def plot_payoff_space(economy):
        """Visualize payoff vectors in 3D space"""
        fig = plt.figure(figsize=(12, 10))
        
        # 3D plot of payoff vectors
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot payoff vectors
        for i in range(economy.assets):
            ax.quiver(0, 0, 0,
                     economy.payoffs[i, 0],
                     economy.payoffs[i, 1],
                     economy.payoffs[i, 2],
                     arrow_length_ratio=0.1,
                     label=f'Asset {i+1}')
        
        # Plot attainable claims (span of vectors)
        # Generate points in the span
        if economy.assets >= economy.states:
            # Market is complete or overcomplete
            span_color = 'green'
            alpha = 0.1
        else:
            # Market is incomplete
            span_color = 'red'
            alpha = 0.05
        
        # Create grid of weights
        weights = np.linspace(-1, 1, 10)
        attainable = []
        
        for w1 in weights:
            for w2 in weights:
                if economy.assets >= 2:
                    payoff = w1 * economy.payoffs[0] + w2 * economy.payoffs[1]
                    attainable.append(payoff)
        
        if attainable:
            attainable = np.array(attainable)
            ax.scatter(attainable[:, 0], attainable[:, 1], attainable[:, 2],
                      c=span_color, alpha=alpha, s=20, label='Attainable Claims')
        
        ax.set_xlabel('State 1 Payoff')
        ax.set_ylabel('State 2 Payoff')
        ax.set_zlabel('State 3 Payoff')
        ax.set_title('Payoff Space and Attainable Claims')
        ax.legend()
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_efficient_frontier(optimizer):
        """Plot efficient frontier and capital market line"""
        # Calculate efficient frontier
        efficient_df = optimizer.efficient_frontier()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Efficient Frontier
        ax1.scatter(np.sqrt(economy.calculate_covariance_matrix().diagonal()),
                   economy.calculate_expected_returns(),
                   color='red', s=100, label='Individual Assets')
        
        ax1.plot(efficient_df['volatility'], efficient_df['return'],
                'b-', linewidth=2, label='Efficient Frontier')
        
        # Mark MVP
        mvp_weights = optimizer.minimum_variance_portfolio()
        if mvp_weights is not None:
            mvp_return = mvp_weights @ optimizer.expected_returns
            mvp_vol = np.sqrt(mvp_weights.T @ optimizer.covariance @ mvp_weights)
            ax1.scatter(mvp_vol, mvp_return, color='green', s=200,
                       marker='*', label='Minimum Variance Portfolio')
        
        ax1.set_xlabel('Volatility (Risk)')
        ax1.set_ylabel('Expected Return')
        ax1.set_title('Efficient Frontier')
        ax1.legend()
        ax1.grid(True)
        
        # Plot 2: Security Market Line
        risk_free = economy.find_risk_free_rate()
        if risk_free is not None:
            betas, capm_returns = capm.security_market_line(risk_free)
            
            # Plot SML
            beta_range = np.linspace(-0.5, 2, 100)
            sml_returns = risk_free + beta_range * (np.mean(capm.market_returns) - risk_free)
            
            ax2.plot(beta_range, sml_returns, 'b-', linewidth=2, label='Security Market Line')
            
            # Plot individual assets
            for i, beta in enumerate(betas):
                ax2.scatter(beta, economy.calculate_expected_returns()[i],
                          color='red', s=100, label=f'Asset {i+1}' if i == 0 else "")
            
            ax2.axhline(y=risk_free, color='g', linestyle='--', label='Risk-free Rate')
            ax2.set_xlabel('Beta (Systematic Risk)')
            ax2.set_ylabel('Expected Return')
            ax2.set_title('Security Market Line (CAPM)')
            ax2.legend()
            ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_state_price_density(economy):
        """Visualize state prices and risk-neutral probabilities"""
        try:
            # Calculate state prices
            state_prices = np.linalg.lstsq(economy.payoffs.T, economy.prices, rcond=None)[0]
            
            # Calculate risk-neutral probabilities
            risk_neutral_probs = state_prices / np.sum(state_prices)
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Plot 1: State Prices
            states = np.arange(1, economy.states + 1)
            ax1.bar(states, state_prices, color='skyblue', edgecolor='black')
            ax1.set_xlabel('State')
            ax1.set_ylabel('State Price')
            ax1.set_title('State Prices (Arrow-Debreu Prices)')
            ax1.set_xticks(states)
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Physical vs Risk-Neutral Probabilities
            width = 0.35
            ax2.bar(states - width/2, economy.probabilities, width,
                   label='Physical Probabilities', color='lightcoral', edgecolor='black')
            ax2.bar(states + width/2, risk_neutral_probs, width,
                   label='Risk-Neutral Probabilities', color='lightgreen', edgecolor='black')
            ax2.set_xlabel('State')
            ax2.set_ylabel('Probability')
            ax2.set_title('Physical vs Risk-Neutral Probabilities')
            ax2.set_xticks(states)
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
        except np.linalg.LinAlgError:
            print("Cannot calculate state prices (market may be incomplete)")

# Example visualizations
visualizer = ThreeStateVisualizer()
visualizer.plot_payoff_space(economy)
visualizer.plot_efficient_frontier(optimizer)
visualizer.plot_state_price_density(economy)