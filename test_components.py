"""
Quick test to verify HFT components work
"""

print("Testing HFT Strategy AI Agent Components...")
print("=" * 60)

# Test 1: Order Book
print("\n1️⃣ Testing Order Book...")
from core.orderbook import OrderBook
ob = OrderBook()
ob.add_order(50000, 10, 'bid')
ob.add_order(50001, 5, 'ask')
print(f"   Best Bid: ${ob.get_best_bid()[0]:.2f}")
print(f"   Best Ask: ${ob.get_best_ask()[0]:.2f}")
print(f"   Spread: ${ob.get_spread():.2f}")
print("   ✅ Order Book: OK")

# Test 2: Latency
print("\n2️⃣ Testing Latency Simulator...")
from core.latency import LatencySimulator
lat = LatencySimulator({'network_latency_min': 50, 'network_latency_max': 500})
metrics = lat.get_total_latency()
print(f"   Network Latency: {metrics.network_latency_us:.2f} μs")
print(f"   Total Latency: {metrics.total_latency_us:.2f} μs")
print("   ✅ Latency Simulator: OK")

# Test 3: Risk Engine
print("\n3️⃣ Testing Risk Engine...")
from core.risk import RiskEngine
risk = RiskEngine({'max_position_size': 100, 'min_confidence': 0.5})
risk.set_initial_capital(100000)
size = risk.calculate_position_size(0.8, 0.02, 0, 1)
print(f"   Calculated Position Size: {size:.2f}")
print("   ✅ Risk Engine: OK")

# Test 4: Feature Extractor
print("\n4️⃣ Testing Feature Extractor...")
from features.extractor import FeatureExtractor
ext = FeatureExtractor({'imbalance_window': 10, 'flow_window': 20})
snapshot = {
    'timestamp': 0,
    'bids': {50000: 10, 49999: 8, 49998: 5},
    'asks': {50001: 10, 50002: 8, 50003: 5},
    'best_bid': 50000,
    'best_ask': 50001
}
features = ext.extract_features(snapshot)
print(f"   Imbalance: {features.imbalance:.4f}")
print(f"   Spread: ${features.spread:.2f}")
print("   ✅ Feature Extractor: OK")

# Test 5: Slippage Calculator
print("\n5️⃣ Testing Slippage Calculator...")
from core.latency import SlippageCalculator
slip = SlippageCalculator()
result = slip.calculate_slippage(10, 1000, 0.02, 'buy', 0)
print(f"   Expected Slippage: {result.expected_slippage:.4%}")
print("   ✅ Slippage Calculator: OK")

# Test 6: Execution Engine
print("\n6️⃣ Testing Execution Engine...")
from execution.executor import ExecutionEngine, OrderSide, OrderType
exec_engine = ExecutionEngine({}, lat)
order = exec_engine.create_order('BTC-USD', OrderSide.BUY, 1.0, OrderType.MARKET)
result = exec_engine.submit_order(order, 50000)
print(f"   Order Status: {result.order.status.value}")
print(f"   Fill Price: ${result.order.avg_fill_price:.2f}")
print("   ✅ Execution Engine: OK")

# Test 7: Backtest Engine
print("\n7️⃣ Testing Backtest Engine...")
from backtest.engine import BacktestEngine, generate_synthetic_ticks
bt = BacktestEngine({'initial_capital': 100000}, lat)
ticks = generate_synthetic_ticks(100)
bt.add_ticks(ticks)
print(f"   Generated {len(ticks)} ticks")
print("   ✅ Backtest Engine: OK")

print("\n" + "=" * 60)
print("✅ All components tested successfully!")
print("=" * 60)
