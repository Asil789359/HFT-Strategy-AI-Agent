"""
HFT Strategy AI Agent - Execution Engine
Handles order execution, smart order routing, and order management
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
import time


class OrderType(Enum):
    """Types of orders"""
    MARKET = "market"
    LIMIT = "limit"
    POST_ONLY = "post_only"
    IOC = "ioc"  # Immediate or Cancel
    FOK = "fok"  # Fill or Kill


class OrderSide(Enum):
    """Order sides"""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order status"""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """Order representation"""
    order_id: int
    symbol: str
    order_type: OrderType
    side: OrderSide
    price: float
    size: float
    filled_size: float = 0
    status: OrderStatus = OrderStatus.PENDING
    created_at: int = 0
    updated_at: int = 0
    filled_at: int = 0
    avg_fill_price: float = 0
    commission: float = 0
    metadata: Dict = field(default_factory=dict)


@dataclass
class Fill:
    """Trade fill information"""
    fill_id: int
    order_id: int
    price: float
    size: float
    commission: float
    timestamp: int
    latency_us: float


@dataclass
class ExecutionResult:
    """Result of order execution"""
    success: bool
    order: Optional[Order] = None
    fills: List[Fill] = field(default_factory=list)
    message: str = ""
    execution_time_us: float = 0


class ExecutionEngine:
    """
    Execution engine for HFT trading
    
    Features:
    - Market, Limit, Post-Only orders
    - Order slicing (TWAP-style)
    - Smart order routing
    - Fill simulation
    - Commission calculation
    """
    
    def __init__(self, config: Dict, latency_sim):
        self.order_type = config.get('order_type', 'limit')
        self.max_slippage_ticks = config.get('max_slippage_ticks', 2)
        self.cancel_timeout = config.get('cancel_timeout', 5000)
        self.retry_attempts = config.get('retry_attempts', 3)
        self.slice_size = config.get('slice_size', 10)
        self.slice_interval = config.get('slice_interval', 100)
        
        self.latency_sim = latency_sim
        
        # Order tracking
        self.orders: Dict[int, Order] = {}
        self.fills: List[Fill] = []
        self.order_id_counter = 0
        self.fill_id_counter = 0
        
        # Commission
        self.commission_rate = 0.0004  # 0.04%
        
        # Statistics
        self.stats = {
            'total_orders': 0,
            'filled_orders': 0,
            'cancelled_orders': 0,
            'rejected_orders': 0,
            'total_volume': 0,
            'total_commission': 0,
            'avg_fill_time_us': 0,
        }
    
    def _get_next_order_id(self) -> int:
        self.order_id_counter += 1
        return self.order_id_counter
    
    def _get_next_fill_id(self) -> int:
        self.fill_id_counter += 1
        return self.fill_id_counter
    
    def create_order(
        self,
        symbol: str,
        side: OrderSide,
        size: float,
        order_type: OrderType = None,
        price: float = None
    ) -> Order:
        """Create a new order"""
        if order_type is None:
            order_type = OrderType[self.order_type.upper()]
        
        order = Order(
            order_id=self._get_next_order_id(),
            symbol=symbol,
            order_type=order_type,
            side=side,
            price=price if price else 0,
            size=abs(size),
            created_at=int(time.time() * 1e9),
            updated_at=int(time.time() * 1e9)
        )
        
        return order
    
    def submit_order(self, order: Order, current_price: float) -> ExecutionResult:
        """Submit order for execution"""
        start_time = time.time()
        
        # Simulate network latency
        latency = self.latency_sim.simulate_order_latency(
            order.size,
            order.order_type.value
        )
        
        # Check order validity
        if not self._validate_order(order, current_price):
            order.status = OrderStatus.REJECTED
            order.updated_at = int(time.time() * 1e9)
            self.stats['rejected_orders'] += 1
            
            return ExecutionResult(
                success=False,
                order=order,
                message="Order validation failed"
            )
        
        # Execute based on order type
        if order.order_type == OrderType.MARKET:
            result = self._execute_market_order(order, current_price)
        elif order.order_type == OrderType.LIMIT:
            result = self._execute_limit_order(order, current_price)
        elif order.order_type == OrderType.POST_ONLY:
            result = self._execute_post_only_order(order, current_price)
        elif order.order_type == OrderType.IOC:
            result = self._execute_ioc_order(order, current_price)
        else:
            result = self._execute_limit_order(order, current_price)
        
        # Update statistics
        execution_time = (time.time() - start_time) * 1e6
        self._update_stats(result, execution_time)
        
        return result
    
    def _validate_order(self, order: Order, current_price: float) -> bool:
        """Validate order parameters"""
        if order.size <= 0:
            return False
        
        if order.order_type in [OrderType.LIMIT, OrderType.POST_ONLY]:
            if order.price <= 0:
                return False
        
        return True
    
    def _execute_market_order(self, order: Order, current_price: float) -> ExecutionResult:
        """Execute market order"""
        # Calculate fill price with slippage
        slippage = np.random.uniform(0, self.max_slippage_ticks) * 0.01
        
        if order.side == OrderSide.BUY:
            fill_price = current_price + slippage
        else:
            fill_price = current_price - slippage
        
        # Simulate fill
        fill = Fill(
            fill_id=self._get_next_fill_id(),
            order_id=order.order_id,
            price=fill_price,
            size=order.size,
            commission=fill_price * order.size * self.commission_rate,
            timestamp=int(time.time() * 1e9),
            latency_us=np.random.uniform(50, 200)
        )
        
        order.filled_size = order.size
        order.avg_fill_price = fill_price
        order.status = OrderStatus.FILLED
        order.filled_at = order.updated_at
        order.commission = fill.commission
        order.updated_at = int(time.time() * 1e9)
        
        self.fills.append(fill)
        self.orders[order.order_id] = order
        
        return ExecutionResult(
            success=True,
            order=order,
            fills=[fill],
            message=f"Filled {order.size} @ ${fill_price:.2f}"
        )
    
    def _execute_limit_order(self, order: Order, current_price: float) -> ExecutionResult:
        """Execute limit order"""
        # Check if limit price is crossed
        if order.side == OrderSide.BUY and order.price >= current_price:
            return self._execute_market_order(order, current_price)
        elif order.side == OrderSide.SELL and order.price <= current_price:
            return self._execute_market_order(order, current_price)
        
        # Add to order book (simulated)
        order.status = OrderStatus.SUBMITTED
        order.updated_at = int(time.time() * 1e9)
        self.orders[order.order_id] = order
        
        # Simulate eventual fill
        if np.random.random() < 0.8:  # 80% fill probability
            fill_price = order.price
            fill = Fill(
                fill_id=self._get_next_fill_id(),
                order_id=order.order_id,
                price=fill_price,
                size=order.size,
                commission=fill_price * order.size * self.commission_rate,
                timestamp=int(time.time() * 1e9),
                latency_us=np.random.uniform(100, 500)
            )
            
            order.filled_size = order.size
            order.avg_fill_price = fill_price
            order.status = OrderStatus.FILLED
            order.filled_at = order.updated_at
            order.commission = fill.commission
            self.fills.append(fill)
            
            return ExecutionResult(
                success=True,
                order=order,
                fills=[fill],
                message=f"Limit filled {order.size} @ ${fill_price:.2f}"
            )
        else:
            # Cancel after timeout
            return ExecutionResult(
                success=False,
                order=order,
                message="Limit order not filled within timeout"
            )
    
    def _execute_post_only_order(self, order: Order, current_price: float) -> ExecutionResult:
        """Execute post-only order (always adds liquidity)"""
        # Check if order would cross spread
        if order.side == OrderSide.BUY and order.price >= current_price:
            return ExecutionResult(
                success=False,
                order=order,
                message="Post-only order would cross spread"
            )
        elif order.side == OrderSide.SELL and order.price <= current_price:
            return ExecutionResult(
                success=False,
                order=order,
                message="Post-only order would cross spread"
            )
        
        # Execute as limit
        return self._execute_limit_order(order, current_price)
    
    def _execute_ioc_order(self, order: Order, current_price: float) -> ExecutionResult:
        """Execute IOC order (Immediate or Cancel)"""
        if order.side == OrderSide.BUY and order.price >= current_price:
            return self._execute_market_order(order, current_price)
        elif order.side == OrderSide.SELL and order.price <= current_price:
            return self._execute_market_order(order, current_price)
        
        # Cancel immediately if can't fill
        order.status = OrderStatus.CANCELLED
        order.updated_at = int(time.time() * 1e9)
        
        return ExecutionResult(
            success=False,
            order=order,
            message="IOC order cancelled - could not fill immediately"
        )
    
    def cancel_order(self, order_id: int) -> bool:
        """Cancel an order"""
        if order_id not in self.orders:
            return False
        
        order = self.orders[order_id]
        
        if order.status in [OrderStatus.FILLED, OrderStatus.CANCELLED]:
            return False
        
        order.status = OrderStatus.CANCELLED
        order.updated_at = int(time.time() * 1e9)
        
        self.stats['cancelled_orders'] += 1
        
        return True
    
    def modify_order(self, order_id: int, new_price: float = None, 
                   new_size: float = None) -> bool:
        """Modify an existing order"""
        if order_id not in self.orders:
            return False
        
        order = self.orders[order_id]
        
        if order.status != OrderStatus.SUBMITTED:
            return False
        
        if new_price is not None:
            order.price = new_price
        
        if new_size is not None:
            order.size = new_size
        
        order.updated_at = int(time.time() * 1e9)
        
        return True
    
    def slice_order(self, symbol: str, side: OrderSide, total_size: float,
                   order_type: OrderType, price: float) -> List[Order]:
        """Slice large order into smaller pieces (TWAP-style)"""
        num_slices = int(np.ceil(total_size / self.slice_size))
        slices = []
        
        for i in range(num_slices):
            slice_size = min(self.slice_size, total_size - i * self.slice_size)
            
            order = self.create_order(
                symbol=symbol,
                side=side,
                size=slice_size,
                order_type=order_type,
                price=price
            )
            
            slices.append(order)
        
        return slices
    
    def _update_stats(self, result: ExecutionResult, execution_time: float):
        """Update execution statistics"""
        self.stats['total_orders'] += 1
        
        if result.success and result.order:
            self.stats['filled_orders'] += 1
            self.stats['total_volume'] += result.order.filled_size
            self.stats['total_commission'] += result.order.commission
            
            # Update average fill time
            n = self.stats['filled_orders']
            old_avg = self.stats['avg_fill_time_us']
            self.stats['avg_fill_time_us'] = (old_avg * (n - 1) + execution_time) / n
    
    def get_order(self, order_id: int) -> Optional[Order]:
        """Get order by ID"""
        return self.orders.get(order_id)
    
    def get_open_orders(self) -> List[Order]:
        """Get all open orders"""
        return [o for o in self.orders.values() 
                if o.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED, 
                               OrderStatus.PARTIALLY_FILLED]]
    
    def get_fills(self, order_id: int = None) -> List[Fill]:
        """Get fills, optionally filtered by order ID"""
        if order_id is None:
            return self.fills
        return [f for f in self.fills if f.order_id == order_id]
    
    def get_stats(self) -> Dict:
        """Get execution statistics"""
        return dict(self.stats)
    
    def reset(self):
        """Reset engine state"""
        self.orders.clear()
        self.fills.clear()
        self.order_id_counter = 0
        self.fill_id_counter = 0
        self.stats = {
            'total_orders': 0,
            'filled_orders': 0,
            'cancelled_orders': 0,
            'rejected_orders': 0,
            'total_volume': 0,
            'total_commission': 0,
            'avg_fill_time_us': 0,
        }


# Demo function
def demo_execution():
    """Demonstrate execution engine"""
    print("=" * 60)
    print("HFT Execution Engine Demo")
    print("=" * 60)
    
    # Create latency simulator
    from core.latency import LatencySimulator
    latency_config = {'network_latency_min': 50, 'network_latency_max': 500}
    latency_sim = LatencySimulator(latency_config)
    
    # Create execution config
    exec_config = {
        'order_type': 'limit',
        'max_slippage_ticks': 2,
        'cancel_timeout': 5000,
        'slice_size': 10,
    }
    
    # Create execution engine
    executor = ExecutionEngine(exec_config, latency_sim)
    
    current_price = 50000.0
    
    print(f"\n💱 Current Market Price: ${current_price:,.2f}")
    
    # Test different order types
    print("\n📝 Order Execution Tests:")
    print("-" * 50)
    
    # Market order
    order1 = executor.create_order('BTC-USD', OrderSide.BUY, 1.0, OrderType.MARKET)
    result1 = executor.submit_order(order1, current_price)
    print(f"  MARKET BUY 1.0:")
    print(f"    Status: {result1.order.status.value}")
    print(f"    Fill Price: ${result1.order.avg_fill_price:,.2f}")
    print(f"    Commission: ${result1.order.commission:.4f}")
    
    # Limit order
    order2 = executor.create_order('BTC-USD', OrderSide.BUY, 2.0, OrderType.LIMIT, 49990.0)
    result2 = executor.submit_order(order2, current_price)
    print(f"\n  LIMIT BUY 2.0 @ $49,990:")
    print(f"    Status: {result2.order.status.value}")
    if result2.success:
        print(f"    Fill Price: ${result2.order.avg_fill_price:,.2f}")
    
    # Post-only order
    order3 = executor.create_order('BTC-USD', OrderSide.SELL, 1.5, OrderType.POST_ONLY, 50010.0)
    result3 = executor.submit_order(order3, current_price)
    print(f"\n  POST-ONLY SELL 1.5 @ $50,010:")
    print(f"    Status: {result3.order.status.value}")
    print(f"    Message: {result3.message}")
    
    # Order slicing
    print("\n📊 Order Slicing (TWAP):")
    print("-" * 50)
    
    slices = executor.slice_order('BTC-USD', OrderSide.BUY, 50.0, OrderType.LIMIT, 49950.0)
    print(f"  Total Size: 50.0")
    print(f"  Slice Size: {executor.slice_size}")
    print(f"  Number of Slices: {len(slices)}")
    
    for i, slice_order in enumerate(slices[:3]):
        print(f"    Slice {i+1}: {slice_order.size} @ ${slice_order.price:,.2f}")
    if len(slices) > 3:
        print(f"    ... and {len(slices) - 3} more slices")
    
    # Statistics
    print("\n📈 Execution Statistics:")
    print("-" * 50)
    
    stats = executor.get_stats()
    print(f"  Total Orders: {stats['total_orders']}")
    print(f"  Filled: {stats['filled_orders']}")
    print(f"  Rejected: {stats['rejected_orders']}")
    print(f"  Total Volume: {stats['total_volume']:.4f}")
    print(f"  Total Commission: ${stats['total_commission']:.4f}")
    print(f"  Avg Fill Time: {stats['avg_fill_time_us']:.2f} μs")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_execution()
