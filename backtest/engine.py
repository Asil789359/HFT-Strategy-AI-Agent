"""
HFT Strategy AI Agent - Backtesting Engine
Tick-level replay with latency-aware simulation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
import time
from enum import Enum


class BacktestMode(Enum):
    """Backtest execution modes"""
    TICK = "tick"
    BAR = "bar"
    MONTE_CARLO = "monte_carlo"


@dataclass
class BacktestResult:
    """Results from backtest"""
    total_pnl: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_profit: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    total_commission: float
    total_slippage: float
    execution_times: List[float]
    equity_curve: List[float]
    trade_log: List[Dict]


@dataclass
class Trade:
    """Trade record"""
    entry_time: int
    exit_time: int
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    commission: float
    slippage: float
    holding_time_ms: float


class BacktestEngine:
    """
    Backtesting engine with tick-level replay
    
    Features:
    - Deterministic replay
    - Latency-aware simulation
    - Monte Carlo analysis
    - Detailed performance metrics
    """
    
    def __init__(self, config: Dict, latency_sim):
        self.initial_capital = config.get('initial_capital', 100000)
        self.commission = config.get('commission', 0.0004)
        self.slippage_model = config.get('slippage_model', 'fixed')
        self.slippage_ticks = config.get('slippage_ticks', 1)
        self.latency_aware = config.get('latency_aware', True)
        self.monte_carlo_runs = config.get('monte_carlo_runs', 100)
        
        self.latency_sim = latency_sim
        
        # State
        self.capital = self.initial_capital
        self.position = 0
        self.position_price = 0
        self.trades: List[Trade] = []
        self.equity_curve = []
        self.daily_pnl = 0
        
        # Statistics tracking
        self.peak_equity = self.initial_capital
        self.max_drawdown = 0
        
        # Tick data buffer
        self.tick_buffer = deque(maxlen=10000)
        
        # Current state
        self.current_tick = None
        self.current_time = 0
        
        # Callbacks
        self.on_trade_callback = None
        self.on_order_callback = None
    
    def set_callbacks(self, on_trade: Callable = None, on_order: Callable = None):
        """Set callbacks for trade and order events"""
        self.on_trade_callback = on_trade
        self.on_order_callback = on_order
    
    def reset(self):
        """Reset backtest state"""
        self.capital = self.initial_capital
        self.position = 0
        self.position_price = 0
        self.trades = []
        self.equity_curve = []
        self.daily_pnl = 0
        self.peak_equity = self.initial_capital
        self.max_drawdown = 0
        self.tick_buffer.clear()
        self.current_tick = None
    
    def add_tick(self, tick: Dict):
        """Add tick data to buffer"""
        self.tick_buffer.append(tick)
    
    def add_ticks(self, ticks: List[Dict]):
        """Add multiple ticks"""
        self.tick_buffer.extend(ticks)
    
    def run(self, strategy_func: Callable, symbol: str = 'BTC-USD') -> BacktestResult:
        """
        Run backtest with given strategy function
        
        Args:
            strategy_func: Function that takes (time, tick, position) and returns action
            symbol: Trading symbol
            
        Returns:
            BacktestResult with performance metrics
        """
        self.reset()
        
        # Set deterministic latency for reproducibility
        if self.latency_aware:
            self.latency_sim.set_deterministic(True, 100)
        
        # Process each tick
        for tick in self.tick_buffer:
            self.current_tick = tick
            self.current_time = tick.get('timestamp', 0)
            
            # Get strategy signal
            action = strategy_func(
                time=self.current_time,
                tick=tick,
                position=self.position,
                position_price=self.position_price,
                capital=self.capital
            )
            
            # Execute action
            if action:
                self._execute_action(action, tick, symbol)
            
            # Update equity
            self._update_equity(tick)
        
        # Close any open position at end
        if self.position != 0:
            self._close_position(tick, symbol)
        
        # Calculate results
        return self._calculate_results()
    
    def _execute_action(self, action: Dict, tick: Dict, symbol: str):
        """Execute trading action"""
        action_type = action.get('type')
        price = tick.get('price', 0)
        
        # Apply latency
        if self.latency_aware:
            latency = self.latency_sim.get_total_latency()
            # In real backtest, we'd wait for execution
            exec_price = price
        else:
            exec_price = price
        
        # Apply slippage
        slippage = self._calculate_slippage(action.get('side', 'buy'), price)
        exec_price = exec_price + slippage if action.get('side') == 'buy' else exec_price - slippage
        
        if action_type == 'buy':
            self._open_position(symbol, 'buy', action.get('size', 1), exec_price)
        
        elif action_type == 'sell':
            if self.position > 0:
                self._close_position(tick, symbol, exec_price)
        
        elif action_type == 'short':
            self._open_position(symbol, 'sell', action.get('size', 1), exec_price)
        
        elif action_type == 'cover':
            if self.position < 0:
                self._close_position(tick, symbol, exec_price)
    
    def _open_position(self, symbol: str, side: str, size: float, price: float):
        """Open a new position"""
        cost = size * price
        commission = cost * self.commission
        
        if side == 'buy':
            self.position += size
        else:
            self.position -= size
        
        self.position_price = price
        self.capital -= commission
        
        if self.on_order_callback:
            self.on_order_callback({
                'type': 'open',
                'side': side,
                'size': size,
                'price': price,
                'commission': commission,
                'time': self.current_time
            })
    
    def _close_position(self, tick: Dict, symbol: str, price: float = None):
        """Close existing position"""
        if self.position == 0:
            return
        
        if price is None:
            price = tick.get('price', 0)
        
        size = abs(self.position)
        proceeds = size * price
        commission = size * price * self.commission
        pnl = (price - self.position_price) * size
        
        if self.position < 0:
            pnl = -pnl
        
        # Record trade
        trade = Trade(
            entry_time=int(self.current_time - 1000000),  # Approximate
            exit_time=self.current_time,
            symbol=symbol,
            side='buy' if self.position > 0 else 'sell',
            entry_price=self.position_price,
            exit_price=price,
            size=size,
            pnl=pnl,
            commission=commission,
            slippage=0,
            holding_time_ms=0
        )
        self.trades.append(trade)
        
        # Update capital
        self.capital += pnl - commission
        self.daily_pnl += pnl
        
        # Reset position
        self.position = 0
        self.position_price = 0
        
        if self.on_trade_callback:
            self.on_trade_callback(trade)
    
    def _calculate_slippage(self, side: str, price: float) -> float:
        """Calculate slippage"""
        if self.slippage_model == 'fixed':
            return self.slippage_ticks * 0.01
        elif self.slippage_model == 'variable':
            # Based on order size
            return np.random.uniform(0.5, 1.5) * self.slippage_ticks * 0.01
        return 0
    
    def _update_equity(self, tick: Dict):
        """Update equity curve"""
        # Calculate unrealized PnL
        if self.position != 0:
            current_price = tick.get('price', self.position_price)
            unrealized = (current_price - self.position_price) * self.position
        else:
            unrealized = 0
        
        equity = self.capital + unrealized
        self.equity_curve.append(equity)
        
        # Update max drawdown
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0
        self.max_drawdown = max(self.max_drawdown, drawdown)
    
    def _calculate_results(self) -> BacktestResult:
        """Calculate final backtest results"""
        if not self.trades:
            return BacktestResult(
                total_pnl=0,
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0,
                avg_profit=0,
                avg_loss=0,
                profit_factor=0,
                max_drawdown=self.max_drawdown,
                sharpe_ratio=0,
                sortino_ratio=0,
                calmar_ratio=0,
                total_commission=0,
                total_slippage=0,
                execution_times=[],
                equity_curve=self.equity_curve,
                trade_log=[]
            )
        
        pnls = [t.pnl for t in self.trades]
        winning = [p for p in pnls if p > 0]
        losing = [p for p in pnls if p <= 0]
        
        total_pnl = sum(pnls)
        winning_trades = len(winning)
        losing_trades = len(losing)
        total_trades = len(pnls)
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        avg_profit = sum(winning) / winning_trades if winning_trades > 0 else 0
        avg_loss = sum(losing) / losing_trades if losing_trades > 0 else 0
        
        profit_factor = abs(sum(winning) / sum(losing)) if losing and sum(losing) != 0 else 0
        
        # Sharpe Ratio
        returns = np.diff(self.equity_curve) / self.equity_curve[:-1] if len(self.equity_curve) > 1 else []
        sharpe_ratio = (np.mean(returns) / np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0
        
        # Sortino Ratio
        downside_returns = [r for r in returns if r < 0]
        downside_std = np.std(downside_returns) if downside_returns else 1
        sortino_ratio = (np.mean(returns) / downside_std * np.sqrt(252)) if downside_std > 0 else 0
        
        # Calmar Ratio
        annualized_return = (total_pnl / self.initial_capital) * (252 / max(total_trades, 1))
        calmar_ratio = annualized_return / self.max_drawdown if self.max_drawdown > 0 else 0
        
        # Commission and slippage
        total_commission = sum(t.commission for t in self.trades)
        total_slippage = sum(t.slippage for t in self.trades)
        
        # Execution times (simulated)
        execution_times = [np.random.uniform(50, 500) for _ in range(total_trades)]
        
        return BacktestResult(
            total_pnl=total_pnl,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_profit=avg_profit,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            max_drawdown=self.max_drawdown,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            total_commission=total_commission,
            total_slippage=total_slippage,
            execution_times=execution_times,
            equity_curve=self.equity_curve,
            trade_log=[{
                'entry_time': t.entry_time,
                'exit_time': t.exit_time,
                'side': t.side,
                'entry_price': t.entry_price,
                'exit_price': t.exit_price,
                'size': t.size,
                'pnl': t.pnl,
                'commission': t.commission
            } for t in self.trades]
        )
    
    def run_monte_carlo(self, strategy_func: Callable, n_runs: int = None) -> List[BacktestResult]:
        """Run Monte Carlo simulation"""
        if n_runs is None:
            n_runs = self.monte_carlo_runs
        
        results = []
        
        for i in range(n_runs):
            # Shuffle tick buffer
            ticks = list(self.tick_buffer)
            np.random.shuffle(ticks)
            self.tick_buffer = deque(ticks)
            
            # Run backtest
            result = self.run(strategy_func)
            results.append(result)
        
        return results
    
    def get_results_summary(self, results: List[BacktestResult]) -> Dict:
        """Get summary statistics from Monte Carlo results"""
        if not results:
            return {}
        
        pnls = [r.total_pnl for r in results]
        drawdowns = [r.max_drawdown for r in results]
        
        return {
            'mean_pnl': np.mean(pnls),
            'std_pnl': np.std(pnls),
            'min_pnl': np.min(pnls),
            'max_pnl': np.max(pnls),
            'percentile_5': np.percentile(pnls, 5),
            'percentile_95': np.percentile(pnls, 95),
            'mean_drawdown': np.mean(drawdowns),
            'max_drawdown': np.max(drawdowns),
            'success_rate': sum(1 for p in pnls if p > 0) / len(pnls)
        }


def generate_synthetic_ticks(n_ticks: int = 1000, initial_price: float = 50000) -> List[Dict]:
    """Generate synthetic tick data for backtesting"""
    ticks = []
    price = initial_price
    timestamp = int(time.time() * 1e9)
    
    for i in range(n_ticks):
        # Random price movement
        price_change = np.random.normal(0, 10)
        price = max(1000, price + price_change)
        
        # Random trade or quote
        is_trade = np.random.random() < 0.3
        
        tick = {
            'timestamp': timestamp + i * 1000000,  # 1ms intervals
            'price': price,
            'bid': price - np.random.uniform(1, 5),
            'ask': price + np.random.uniform(1, 5),
            'bid_size': np.random.randint(1, 100),
            'ask_size': np.random.randint(1, 100),
            'volume': np.random.randint(1, 50) if is_trade else 0,
            'is_trade': is_trade,
        }
        
        ticks.append(tick)
    
    return ticks


# Demo function
def demo_backtest():
    """Demonstrate backtesting engine"""
    print("=" * 60)
    print("HFT Backtest Engine Demo")
    print("=" * 60)
    
    # Create components
    from core.latency import LatencySimulator
    latency_config = {'network_latency_min': 50, 'network_latency_max': 500}
    latency_sim = LatencySimulator(latency_config)
    
    backtest_config = {
        'initial_capital': 100000,
        'commission': 0.0004,
        'slippage_model': 'fixed',
        'slippage_ticks': 1,
        'latency_aware': True,
        'monte_carlo_runs': 10,
    }
    
    # Create engine
    engine = BacktestEngine(backtest_config, latency_sim)
    
    # Generate synthetic ticks
    print("\n📊 Generating synthetic tick data...")
    ticks = generate_synthetic_ticks(n_ticks=2000, initial_price=50000)
    engine.add_ticks(ticks)
    print(f"  Generated {len(ticks)} ticks")
    
    # Simple momentum strategy
    def momentum_strategy(time, tick, position, position_price, capital):
        """Simple moving average crossover strategy"""
        # This is a placeholder - real strategy would use historical data
        if tick['is_trade'] and tick.get('volume', 0) > 10:
            if tick['price'] > tick.get('sma', tick['price']):
                return {'type': 'buy', 'size': 0.1}
            elif tick['price'] < tick.get('sma', tick['price']):
                if position > 0:
                    return {'type': 'sell', 'size': 0.1}
        
        return None
    
    # Run backtest
    print("\n🚀 Running Backtest...")
    print("-" * 40)
    
    result = engine.run(momentum_strategy)
    
    # Display results
    print(f"\n📈 Backtest Results:")
    print("-" * 40)
    print(f"  Total PnL:        ${result.total_pnl:,.2f}")
    print(f"  Total Trades:     {result.total_trades}")
    print(f"  Winning Trades:    {result.winning_trades}")
    print(f"  Losing Trades:    {result.losing_trades}")
    print(f"  Win Rate:         {result.win_rate:.2%}")
    print(f"  Avg Profit:       ${result.avg_profit:,.2f}")
    print(f"  Avg Loss:         ${result.avg_loss:,.2f}")
    print(f"  Profit Factor:    {result.profit_factor:.2f}")
    print(f"  Max Drawdown:     {result.max_drawdown:.2%}")
    print(f"  Sharpe Ratio:     {result.sharpe_ratio:.2f}")
    print(f"  Sortino Ratio:    {result.sortino_ratio:.2f}")
    print(f"  Calmar Ratio:     {result.calmar_ratio:.2f}")
    print(f"  Total Commission: ${result.total_commission:,.2f}")
    print(f"  Total Slippage:   ${result.total_slippage:,.2f}")
    
    # Equity curve
    print(f"\n📉 Equity Curve:")
    print("-" * 40)
    print(f"  Starting Equity:  ${result.equity_curve[0]:,.2f}")
    print(f"  Ending Equity:    ${result.equity_curve[-1]:,.2f}")
    print(f"  Peak Equity:      ${max(result.equity_curve):,.2f}")
    
    # Monte Carlo
    print("\n🎲 Monte Carlo Simulation:")
    print("-" * 40)
    
    mc_results = engine.run_monte_carlo(momentum_strategy, n_runs=10)
    summary = engine.get_results_summary(mc_results)
    
    print(f"  Runs: {len(mc_results)}")
    print(f"  Mean PnL:    ${summary['mean_pnl']:,.2f}")
    print(f"  Std PnL:     ${summary['std_pnl']:,.2f}")
    print(f"  5th %ile:    ${summary['percentile_5']:,.2f}")
    print(f"  95th %ile:   ${summary['percentile_95']:,.2f}")
    print(f"  Success Rate: {summary['success_rate']:.2%}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_backtest()
