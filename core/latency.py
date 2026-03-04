"""
HFT Strategy AI Agent - Latency Modeling
Simulates network latency, exchange matching delay, and slippage
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
import time
from enum import Enum


class LatencyType(Enum):
    """Types of latency in HFT"""
    NETWORK = "network"
    EXCHANGE = "exchange"
    PROCESSING = "processing"
    QUEUE = "queue"


@dataclass
class LatencyMetrics:
    """Latency measurement metrics"""
    network_latency_us: float
    exchange_latency_us: float
    processing_latency_us: float
    total_latency_us: float
    queue_position: int
    timestamp: int


@dataclass
class SlippageModel:
    """Slippage calculation results"""
    expected_slippage: float
    actual_slippage: float
    market_impact: float
    queue_risk: float


class LatencySimulator:
    """
    Simulates realistic HFT latency components
    - Network latency (50-500 microseconds)
    - Exchange matching delay
    - Processing time
    - Queue position impact
    """
    
    def __init__(self, config: Dict):
        self.network_latency_min = config.get('network_latency_min', 50)
        self.network_latency_max = config.get('network_latency_max', 500)
        self.exchange_latency_min = config.get('exchange_latency_min', 10)
        self.exchange_latency_max = config.get('exchange_latency_max', 100)
        self.jitter_probability = config.get('jitter_probability', 0.1)
        self.jitter_max = config.get('jitter_max', 50)
        
        # Latency tracking
        self.latency_history = []
        self.max_history = 1000
        
        # Deterministic mode for backtesting
        self.deterministic_mode = False
        self.deterministic_latency = 100  # us
        
        # Statistical tracking
        self.stats = {
            'min_latency': float('inf'),
            'max_latency': 0,
            'avg_latency': 0,
            'total_samples': 0,
        }
    
    def set_deterministic(self, enabled: bool, latency_us: float = 100):
        """Enable deterministic latency for backtesting"""
        self.deterministic_mode = enabled
        self.deterministic_latency = latency_us
    
    def get_network_latency(self) -> float:
        """Simulate network latency"""
        if self.deterministic_mode:
            return self.deterministic_latency * 0.5
        
        # Base network latency (log-normal distribution for realism)
        mu = np.log((self.network_latency_min + self.network_latency_max) / 2)
        sigma = 0.5
        latency = np.random.lognormal(mu, sigma)
        
        # Clamp to configured range
        latency = np.clip(latency, self.network_latency_min, self.network_latency_max)
        
        # Add jitter
        if np.random.random() < self.jitter_probability:
            jitter = np.random.uniform(0, self.jitter_max)
            latency += jitter
        
        return latency
    
    def get_exchange_latency(self) -> float:
        """Simulate exchange matching engine latency"""
        if self.deterministic_mode:
            return self.deterministic_latency * 0.2
        
        # Exchange latency (uniform distribution)
        return np.random.uniform(
            self.exchange_latency_min,
            self.exchange_latency_max
        )
    
    def get_processing_latency(self) -> float:
        """Simulate order processing latency"""
        if self.deterministic_mode:
            return self.deterministic_latency * 0.3
        
        # Processing latency (exponential distribution)
        return np.random.exponential(50)
    
    def get_total_latency(self) -> LatencyMetrics:
        """Calculate total end-to-end latency"""
        network = self.get_network_latency()
        exchange = self.get_exchange_latency()
        processing = self.get_processing_latency()
        
        total = network + exchange + processing
        
        # Update statistics
        self._update_stats(total)
        
        # Track history
        metrics = LatencyMetrics(
            network_latency_us=network,
            exchange_latency_us=exchange,
            processing_latency_us=processing,
            total_latency_us=total,
            queue_position=0,
            timestamp=int(time.time() * 1e9)
        )
        
        self._add_to_history(metrics)
        
        return metrics
    
    def simulate_order_latency(self, order_size: float, order_type: str = "market") -> LatencyMetrics:
        """Simulate latency for a specific order"""
        # Larger orders may have higher latency due to routing
        size_factor = 1.0 + (order_size / 1000) * 0.1
        
        if self.deterministic_mode:
            base = self.deterministic_latency
        else:
            base = np.random.uniform(50, 200)
        
        network = base * size_factor * np.random.uniform(0.8, 1.2)
        exchange = base * 0.3 * np.random.uniform(0.9, 1.1)
        processing = base * 0.2
        
        total = network + exchange + processing
        
        self._update_stats(total)
        
        return LatencyMetrics(
            network_latency_us=network,
            exchange_latency_us=exchange,
            processing_latency_us=processing,
            total_latency_us=total,
            queue_position=np.random.randint(1, 10) if order_type == "limit" else 0,
            timestamp=int(time.time() * 1e9)
        )
    
    def _update_stats(self, latency: float):
        """Update latency statistics"""
        self.stats['min_latency'] = min(self.stats['min_latency'], latency)
        self.stats['max_latency'] = max(self.stats['max_latency'], latency)
        
        n = self.stats['total_samples']
        old_avg = self.stats['avg_latency']
        self.stats['avg_latency'] = (old_avg * n + latency) / (n + 1)
        self.stats['total_samples'] = n + 1
    
    def _add_to_history(self, metrics: LatencyMetrics):
        """Add latency metrics to history"""
        self.latency_history.append(metrics)
        if len(self.latency_history) > self.max_history:
            self.latency_history.pop(0)
    
    def get_stats(self) -> Dict:
        """Get latency statistics"""
        return dict(self.stats)
    
    def get_percentile(self, percentile: float) -> float:
        """Get latency percentile"""
        if not self.latency_history:
            return 0
        latencies = [m.total_latency_us for m in self.latency_history]
        return np.percentile(latencies, percentile)


class SlippageCalculator:
    """
    Models slippage and market impact
    Critical for realistic HFT simulation
    """
    
    def __init__(self, tick_size: float = 0.01):
        self.tick_size = tick_size
        
        # Slippage parameters
        self.base_slippage = 0.0001  # 0.01%
        self.impact_coefficient = 0.1  # Linear impact
        self.sqrt_impact_coef = 0.3  # Square root impact
    
    def calculate_slippage(
        self,
        order_size: float,
        market_volume: float,
        volatility: float,
        order_side: str,
        queue_position: int = 0
    ) -> SlippageModel:
        """
        Calculate expected slippage for an order
        
        Based on:
        - Order size relative to market volume
        - Market volatility
        - Queue position
        """
        # Relative order size
        relative_size = order_size / max(market_volume, 1)
        
        # Temporary market impact (immediate price movement)
        temporary_impact = self.impact_coefficient * relative_size * volatility
        
        # Permanent market impact (lasting price change)
        permanent_impact = self.sqrt_impact_coef * np.sqrt(relative_size) * volatility
        
        # Queue risk (negative for rest of queue)
        queue_risk = 0
        if queue_position > 0:
            queue_risk = -queue_position * 0.0001 * volatility
        
        # Expected slippage
        expected_slippage = (
            self.base_slippage +
            temporary_impact +
            permanent_impact * 0.5
        )
        
        # Actual slippage (with randomness)
        slippage_noise = np.random.normal(0, 0.5 * expected_slippage)
        actual_slippage = max(0, expected_slippage + slippage_noise)
        
        return SlippageModel(
            expected_slippage=expected_slippage,
            actual_slippage=actual_slippage,
            market_impact=temporary_impact + permanent_impact,
            queue_risk=queue_risk
        )
    
    def calculate_fill_probability(
        self,
        order_price: float,
        best_price: float,
        order_side: str,
        queue_position: int = 0
    ) -> float:
        """
        Calculate probability of order getting filled
        based on price improvement and queue position
        """
        if order_side == 'buy':
            price_improvement = (best_price - order_price) / best_price
        else:
            price_improvement = (order_price - best_price) / best_price
        
        # Base fill probability
        if price_improvement >= 0:
            fill_prob = 0.95
        else:
            # Worse prices have lower fill probability
            fill_prob = 0.5 * (1 + price_improvement / 0.001)
        
        # Queue position penalty
        queue_penalty = max(0, (queue_position - 1) * 0.05)
        fill_prob = max(0.1, fill_prob - queue_penalty)
        
        return fill_prob
    
    def apply_slippage(self, price: float, slippage_model: SlippageModel,
                      side: str) -> float:
        """Apply slippage to order price"""
        slippage_ticks = slippage_model.actual_slippage / self.tick_size
        
        if side == 'buy':
            return price + slippage_ticks * self.tick_size
        else:
            return price - slippage_ticks * self.tick_size


class LatencyAwareBacktester:
    """
    Latency-aware backtesting with realistic delay simulation
    """
    
    def __init__(self, latency_sim: LatencySimulator):
        self.latency_sim = latency_sim
        self.order_queue = []
        self.execution_history = []
    
    def simulate_order_placement(
        self,
        order: Dict,
        timestamp: int
    ) -> Dict:
        """Simulate order placement with latency"""
        # Get latency
        latency = self.latency_sim.get_total_latency()
        
        # Calculate execution time
        execution_time = timestamp + int(latency.total_latency_us * 1000)  # convert to ns
        
        return {
            'order': order,
            'placement_time': timestamp,
            'expected_execution_time': execution_time,
            'latency': latency,
            'status': 'pending'
        }
    
    def process_order_queue(self, current_time: int) -> List[Dict]:
        """Process pending orders that should have executed"""
        executed = []
        
        for order_info in self.order_queue:
            if order_info['expected_execution_time'] <= current_time:
                order_info['status'] = 'executed'
                order_info['execution_time'] = current_time
                executed.append(order_info)
        
        # Remove executed orders
        self.order_queue = [
            o for o in self.order_queue
            if o['expected_execution_time'] > current_time
        ]
        
        return executed


# Demo function
def demo_latency():
    """Demonstrate latency simulation"""
    print("=" * 60)
    print("HFT Latency Simulation Demo")
    print("=" * 60)
    
    config = {
        'network_latency_min': 50,
        'network_latency_max': 500,
        'exchange_latency_min': 10,
        'exchange_latency_max': 100,
        'jitter_probability': 0.1,
        'jitter_max': 50,
    }
    
    # Create latency simulator
    lat_sim = LatencySimulator(config)
    
    print("\n📡 Simulating 100 order latencies:")
    print("-" * 40)
    
    latencies = []
    for i in range(100):
        metrics = lat_sim.get_total_latency()
        latencies.append(metrics.total_latency_us)
    
    print(f"  Min Latency:  {lat_sim.stats['min_latency']:.2f} μs")
    print(f"  Max Latency:  {lat_sim.stats['max_latency']:.2f} μs")
    print(f"  Avg Latency:  {lat_sim.stats['avg_latency']:.2f} μs")
    print(f"  P50:          {lat_sim.get_percentile(50):.2f} μs")
    print(f"  P95:          {lat_sim.get_percentile(95):.2f} μs")
    print(f"  P99:          {lat_sim.get_percentile(99):.2f} μs")
    
    # Slippage calculation
    print("\n💰 Slippage Calculation:")
    print("-" * 40)
    
    slip_calc = SlippageCalculator(tick_size=0.01)
    
    scenarios = [
        (10, 1000, 0.02, 'buy', 0),
        (50, 1000, 0.02, 'buy', 5),
        (100, 500, 0.05, 'sell', 0),
    ]
    
    for size, vol, vol_at, side, queue in scenarios:
        result = slip_calc.calculate_slippage(size, vol, vol_at, side, queue)
        print(f"  Size: {size}, Vol: {vol}, Volatility: {vol_at:.2%}")
        print(f"    Expected Slippage: {result.expected_slippage:.4%}")
        print(f"    Market Impact:     {result.market_impact:.4%}")
        print(f"    Queue Risk:        {result.queue_risk:.4%}")
    
    # Deterministic mode for backtesting
    print("\n🔄 Deterministic Mode (Backtesting):")
    print("-" * 40)
    
    lat_sim.set_deterministic(True, 100)
    
    for i in range(5):
        metrics = lat_sim.get_total_latency()
        print(f"  Order {i+1}: {metrics.total_latency_us:.2f} μs "
              f"(network: {metrics.network_latency_us:.2f}, "
              f"exchange: {metrics.exchange_latency_us:.2f})")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_latency()
