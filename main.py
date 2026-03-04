"""
HFT Strategy AI Agent - Main Entry Point
Integrates all components for complete trading simulation
"""

import numpy as np
import time
import sys
from typing import Dict, List, Optional
from tqdm import tqdm

# Import all components
from config.settings import (
    MARKET_CONFIG, ORDERBOOK_CONFIG, LATENCY_CONFIG, RISK_CONFIG,
    EXECUTION_CONFIG, MODEL_CONFIG, FEATURE_CONFIG, BACKTEST_CONFIG,
    AGENT_CONFIG, SIMULATION_CONFIG
)

from core.orderbook import OrderBook, OrderBookManager, Tick
from core.latency import LatencySimulator, SlippageCalculator
from core.risk import RiskEngine, RiskLevel
from features.extractor import FeatureExtractor, MarketFeatures
from ml.model import AISignalEngine, SignalGenerator, create_synthetic_training_data
from execution.executor import ExecutionEngine, OrderSide, OrderType
from backtest.engine import BacktestEngine, generate_synthetic_ticks
from agents.multi_agent import MultiAgentSystem


class MarketSimulator:
    """
    Market data simulator - generates realistic order book data
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.tick_rate = config.get('tick_generation_rate', 10)
        self.order_arrival_rate = config.get('order_arrival_rate', 50)
        self.cancel_probability = config.get('cancel_probability', 0.2)
        self.trade_probability = config.get('trade_probability', 0.3)
        self.volatility = config.get('volatility', 0.02)
        self.mean_reversion = config.get('mean_reversion_speed', 0.1)
        
        # State
        self.current_price = 50000
        self.order_book = OrderBook()
        self.time = int(time.time() * 1e9)
        
    def step(self) -> Optional[Tick]:
        """Generate next market tick"""
        self.time += self.tick_rate * 1_000_000  # Convert ms to ns
        
        # Price movement (mean-reverting random walk)
        price_change = np.random.normal(0, self.volatility * self.current_price)
        price_change += self.mean_reversion * (50000 - self.current_price)
        self.current_price = max(1000, self.current_price + price_change)
        
        # Generate bid/ask orders
        self._generate_orders()
        
        # Generate trades
        tick = None
        if np.random.random() < self.trade_probability:
            tick = self._generate_trade()
        
        return tick
    
    def _generate_orders(self):
        """Generate limit orders around current price"""
        # Bid orders
        for i in range(3):
            price = self.current_price - np.random.uniform(1, 50)
            size = np.random.randint(1, 20)
            self.order_book.add_order(price, size, 'bid')
        
        # Ask orders
        for i in range(3):
            price = self.current_price + np.random.uniform(1, 50)
            size = np.random.randint(1, 20)
            self.order_book.add_order(price, size, 'ask')
    
    def _generate_trade(self) -> Tick:
        """Generate a trade tick"""
        side = 'buy' if np.random.random() > 0.5 else 'sell'
        
        # Execute at bid/ask
        if side == 'buy':
            price = self.order_book.get_best_ask()[0]
        else:
            price = self.order_book.get_best_bid()[0]
        
        size = np.random.randint(1, 10)
        
        tick = Tick(
            timestamp=self.time,
            price=price,
            size=size,
            side='trade',
            aggressor_side=side
        )
        
        # Execute trade in order book
        self.order_book.execute_trade(price, size, 'trade', side)
        
        return tick
    
    def get_snapshot(self) -> Dict:
        """Get current order book snapshot"""
        return self.order_book.get_snapshot()


class HFTStrategyAgent:
    """
    Main HFT Strategy AI Agent
    Combines all components for complete trading system
    """
    
    def __init__(self):
        print("=" * 70)
        print("🎯 HFT Strategy AI Agent - Elite Version")
        print("=" * 70)
        
        # Initialize components
        self._initialize_components()
        
        # State
        self.running = False
        self.tick_count = 0
        self.signals_generated = 0
        self.orders_executed = 0
        
        print("\n✅ All components initialized!")
    
    def _initialize_components(self):
        """Initialize all trading system components"""
        
        # Market Simulator
        self.market = MarketSimulator(SIMULATION_CONFIG)
        print("\n📊 Market Simulator: OK")
        
        # Latency Simulator
        self.latency_sim = LatencySimulator(LATENCY_CONFIG)
        print("📡 Latency Simulator: OK")
        
        # Slippage Calculator
        self.slippage_calc = SlippageCalculator()
        print("💰 Slippage Calculator: OK")
        
        # Order Book
        self.order_book = OrderBook(ORDERBOOK_CONFIG['max_levels'])
        print("📚 Order Book: OK")
        
        # Feature Extractor
        self.feature_extractor = FeatureExtractor(FEATURE_CONFIG)
        print("🔢 Feature Extractor: OK")
        
        # Risk Engine
        self.risk_engine = RiskEngine(RISK_CONFIG)
        self.risk_engine.set_initial_capital(BACKTEST_CONFIG['initial_capital'])
        print("🛡️  Risk Engine: OK")
        
        # AI Signal Engine
        print("\n🤖 Initializing AI Signal Engine...")
        self.ai_engine = AISignalEngine(MODEL_CONFIG)
        
        # Train on synthetic data
        print("   Training model on synthetic data...")
        X, y = create_synthetic_training_data(n_samples=500)
        self.ai_engine.train(X, y, epochs=20, batch_size=32)
        print("   Training complete!")
        
        self.signal_generator = SignalGenerator(self.ai_engine, RISK_CONFIG)
        print("🧠 AI Signal Engine: OK")
        
        # Execution Engine
        self.execution_engine = ExecutionEngine(EXECUTION_CONFIG, self.latency_sim)
        print("⚡ Execution Engine: OK")
        
        # Backtest Engine
        self.backtest_engine = BacktestEngine(BACKTEST_CONFIG, self.latency_sim)
        print("📈 Backtest Engine: OK")
        
        # Multi-Agent System
        self.agent_system = MultiAgentSystem(AGENT_CONFIG)
        self.agent_system.initialize(
            self.ai_engine,
            self.risk_engine,
            self.execution_engine
        )
        print("🤝 Multi-Agent System: OK")
    
    def run_simulation(self, n_ticks: int = 1000, verbose: bool = True):
        """Run trading simulation"""
        
        print("\n" + "=" * 70)
        print("🚀 Starting Trading Simulation")
        print("=" * 70)
        
        self.running = True
        start_time = time.time()
        
        # Progress bar
        if verbose:
            pbar = tqdm(total=n_ticks, desc="Simulating", unit="tick")
        
        for i in range(n_ticks):
            # Step 1: Generate market data
            tick = self.market.step()
            
            # Step 2: Get order book snapshot
            snapshot = self.market.get_snapshot()
            
            # Step 3: Extract features
            features = self.feature_extractor.extract_features(snapshot)
            
            # Add trades to feature extractor
            if tick:
                self.feature_extractor.add_trade(
                    tick.price, tick.size, tick.aggressor_side
                )
            
            # Step 4: Get feature vector for AI
            feature_vector = self.feature_extractor.get_feature_vector(features)
            
            # Step 5: Generate signal
            signal = self.signal_generator.generate_signal(feature_vector)
            
            if signal:
                self.signals_generated += 1
                
                # Step 6: Risk check
                position_size = self.risk_engine.calculate_position_size(
                    signal_confidence=signal.confidence,
                    volatility=features.volatility_estimate,
                    inventory=0,
                    signal_direction=signal.direction
                )
                
                if position_size > 0:
                    # Step 7: Execute order
                    order = self.execution_engine.create_order(
                        symbol='BTC-USD',
                        side=OrderSide.BUY if signal.direction > 0 else OrderSide.SELL,
                        size=position_size,
                        order_type=OrderType.LIMIT,
                        price=features.mid_price
                    )
                    
                    result = self.execution_engine.submit_order(
                        order, features.mid_price
                    )
                    
                    if result.success:
                        self.orders_executed += 1
                        self.risk_engine.update_position(
                            symbol='BTC-USD',
                            size=position_size * signal.direction,
                            price=result.order.avg_fill_price,
                            pnl=0
                        )
            
            # Update progress
            self.tick_count += 1
            
            if verbose:
                pbar.update(1)
                if i % 100 == 0:
                    pbar.set_postfix({
                        'signals': self.signals_generated,
                        'orders': self.orders_executed
                    })
        
        if verbose:
            pbar.close()
        
        elapsed = time.time() - start_time
        
        # Results
        self._print_results(elapsed)
        
        self.running = False
        
        return self._get_results()
    
    def _print_results(self, elapsed: float):
        """Print simulation results"""
        
        print("\n" + "=" * 70)
        print("📊 Simulation Results")
        print("=" * 70)
        
        print(f"\n⏱️  Execution:")
        print(f"   Total Ticks:     {self.tick_count:,}")
        print(f"   Time Elapsed:    {elapsed:.2f}s")
        print(f"   Ticks/Second:    {self.tick_count / elapsed:.0f}")
        
        print(f"\n🎯 Signals:")
        print(f"   Generated:       {self.signals_generated:,}")
        print(f"   Signal Rate:    {self.signals_generated / elapsed:.2f}/s")
        
        print(f"\n💱 Execution:")
        print(f"   Orders:         {self.orders_executed:,}")
        exec_stats = self.execution_engine.get_stats()
        print(f"   Fill Rate:      {exec_stats['filled_orders'] / max(exec_stats['total_orders'], 1):.1%}")
        print(f"   Avg Fill Time:  {exec_stats['avg_fill_time_us']:.2f} μs")
        print(f"   Total Volume:   {exec_stats['total_volume']:.4f}")
        print(f"   Commission:     ${exec_stats['total_commission']:.4f}")
        
        print(f"\n🛡️  Risk:")
        risk_status = self.risk_engine.get_status()
        print(f"   Portfolio Value: ${risk_status['portfolio_value']:,.2f}")
        print(f"   Daily PnL:       ${risk_status['daily_pnl']:+,.2f}")
        print(f"   Drawdown:       {risk_status['max_drawdown']:.2%}")
        print(f"   Leverage:        {risk_status['leverage']:.2f}x")
        
        print(f"\n🤖 AI Model:")
        model_stats = self.ai_engine.get_stats()
        print(f"   Model Type:     {model_stats['model_type']}")
        print(f"   Is Trained:     {model_stats['is_trained']}")
        
        print("\n" + "=" * 70)
    
    def _get_results(self) -> Dict:
        """Get detailed results"""
        
        return {
            'tick_count': self.tick_count,
            'signals_generated': self.signals_generated,
            'orders_executed': self.orders_executed,
            'execution_stats': self.execution_engine.get_stats(),
            'risk_status': self.risk_engine.get_status(),
            'ai_stats': self.ai_engine.get_stats()
        }
    
    def run_backtest(self, n_ticks: int = 5000) -> Dict:
        """Run backtest on historical data"""
        
        print("\n" + "=" * 70)
        print("📈 Running Backtest")
        print("=" * 70)
        
        # Generate synthetic historical data
        print("Generating synthetic tick data...")
        ticks = generate_synthetic_ticks(n_ticks=n_ticks)
        self.backtest_engine.add_ticks(ticks)
        
        # Simple strategy function
        def strategy(time, tick, position, position_price, capital):
            # Simple momentum strategy
            if tick.get('is_trade', False):
                price = tick['price']
                volume = tick.get('volume', 0)
                
                if volume > 15:
                    return {'type': 'buy', 'size': 0.1}
            
            return None
        
        # Run backtest
        print("Running backtest...")
        result = self.backtest_engine.run(strategy)
        
        # Print results
        print("\n📊 Backtest Results:")
        print("-" * 50)
        print(f"Total PnL:        ${result.total_pnl:+,.2f}")
        print(f"Total Trades:     {result.total_trades}")
        print(f"Win Rate:         {result.win_rate:.2%}")
        print(f"Profit Factor:    {result.profit_factor:.2f}")
        print(f"Max Drawdown:     {result.max_drawdown:.2%}")
        print(f"Sharpe Ratio:     {result.sharpe_ratio:.2f}")
        print(f"Total Commission: ${result.total_commission:.4f}")
        
        return {
            'total_pnl': result.total_pnl,
            'total_trades': result.total_trades,
            'win_rate': result.win_rate,
            'profit_factor': result.profit_factor,
            'max_drawdown': result.max_drawdown,
            'sharpe_ratio': result.sharpe_ratio,
            'equity_curve': result.equity_curve
        }
    
    def stop(self):
        """Stop the simulation"""
        self.running = False


def main():
    """Main entry point"""
    
    # Create HFT Agent
    agent = HFTStrategyAgent()
    
    # Run live simulation
    print("\n" + "=" * 70)
    print("▶️  Running Live Simulation")
    print("=" * 70)
    
    agent.run_simulation(n_ticks=500)
    
    # Run backtest
    agent.run_backtest(n_ticks=2000)
    
    print("\n✅ All simulations complete!")
    print("=" * 70)
    
    return agent


if __name__ == "__main__":
    agent = main()
