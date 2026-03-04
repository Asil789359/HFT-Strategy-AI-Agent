"""
HFT Strategy AI Agent - Configuration Settings
"""

# Market Configuration
MARKET_CONFIG = {
    'symbol': 'BTC-USD',
    'tick_size': 0.01,
    'lot_size': 1,
    'max_price': 1000000,
    'min_price': 0.01,
}

# Order Book Configuration
ORDERBOOK_CONFIG = {
    'max_levels': 20,
    'max_depth': 10000,
    'tick_buffer_size': 10000,
    'snapshot_interval': 100,  # ms
}

# Latency Configuration (in microseconds)
LATENCY_CONFIG = {
    'network_latency_min': 50,
    'network_latency_max': 500,
    'exchange_latency_min': 10,
    'exchange_latency_max': 100,
    'jitter_probability': 0.1,
    'jitter_max': 50,
}

# Risk Configuration
RISK_CONFIG = {
    'max_position_size': 100,
    'max_daily_loss': 10000,
    'max_drawdown': 0.15,  # 15%
    'kill_switch_threshold': 0.20,  # 20% drawdown
    'volatility_scaling': True,
    'inventory_risk_coef': 0.3,
    'confidence_threshold': 0.6,
    'min_confidence': 0.5,
}

# Execution Configuration
EXECUTION_CONFIG = {
    'order_type': 'limit',  # market, limit, post_only
    'max_slippage_ticks': 2,
    'cancel_timeout': 5000,  # ms
    'retry_attempts': 3,
    'slice_size': 10,
    'slice_interval': 100,  # ms
}

# AI Model Configuration
MODEL_CONFIG = {
    'model_type': 'lstm',  # lstm, transformer
    'input_features': 20,
    'hidden_size': 128,
    'num_layers': 2,
    'dropout': 0.2,
    'sequence_length': 50,
    'prediction_horizon': 1,
    'learning_rate': 0.001,
    'batch_size': 64,
    'epochs': 100,
}

# Feature Extraction Configuration
FEATURE_CONFIG = {
    'imbalance_window': 10,
    'flow_window': 20,
    'cancel_window': 50,
    'microprice_alpha': 0.5,
    'vwap_window': 5,
}

# Backtest Configuration
BACKTEST_CONFIG = {
    'initial_capital': 100000,
    'commission': 0.0004,  # 0.04%
    'slippage_model': 'fixed',
    'slippage_ticks': 1,
    'latency_aware': True,
    'monte_carlo_runs': 100,
}

# Multi-Agent Configuration
AGENT_CONFIG = {
    'signal_update_interval': 10,  # ms
    'risk_check_interval': 50,  # ms
    'execution_interval': 100,  # ms,
    'monitoring_enabled': True,
}

# Regime Detection
REGIME_CONFIG = {
    'n_clusters': 4,
    'features': ['volatility', 'volume', 'imbalance', 'spread'],
    'window_size': 100,
    'switch_threshold': 0.7,
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'log_orders': True,
    'log_signals': True,
    'log_risk': True,
    'log_latency': True,
}

# Simulation Configuration
SIMULATION_CONFIG = {
    'tick_generation_rate': 10,  # ms between ticks
    'order_arrival_rate': 50,  # ms between new orders
    'cancel_probability': 0.2,
    'trade_probability': 0.3,
    'volatility': 0.02,
    'mean_reversion_speed': 0.1,
}

def get_config(category: str, key: str):
    """Get configuration value by category and key."""
    config_map = {
        'market': MARKET_CONFIG,
        'orderbook': ORDERBOOK_CONFIG,
        'latency': LATENCY_CONFIG,
        'risk': RISK_CONFIG,
        'execution': EXECUTION_CONFIG,
        'model': MODEL_CONFIG,
        'feature': FEATURE_CONFIG,
        'backtest': BACKTEST_CONFIG,
        'agent': AGENT_CONFIG,
        'regime': REGIME_CONFIG,
        'logging': LOGGING_CONFIG,
        'simulation': SIMULATION_CONFIG,
    }
    return config_map.get(category, {}).get(key)
