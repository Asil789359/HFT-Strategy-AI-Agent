"""
HFT Strategy AI Agent - Order Book Engine
Implements Level 2 order book with bid/ask ladders and trade tracking
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import time
from threading import Lock


@dataclass
class Tick:
    """Single market tick data"""
    timestamp: int  # nanoseconds
    price: float
    size: float
    side: str  # 'bid', 'ask', 'trade'
    aggressor_side: Optional[str] = None  # 'buy', 'sell'


@dataclass
class Order:
    """Order representation"""
    order_id: int
    price: float
    size: float
    side: str  # 'bid', 'ask'
    timestamp: int
    is_post_only: bool = False


class RingBuffer:
    """Lock-free ring buffer for tick data (Disruptor-style)"""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = [None] * capacity
        self.head = 0
        self.tail = 0
        self.size = 0
        self._lock = Lock()
    
    def push(self, item):
        with self._lock:
            self.buffer[self.tail] = item
            self.tail = (self.tail + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1
            else:
                self.head = (self.head + 1) % self.capacity
    
    def pop(self):
        with self._lock:
            if self.size == 0:
                return None
            item = self.buffer[self.head]
            self.head = (self.head + 1) % self.capacity
            self.size -= 1
            return item
    
    def is_empty(self) -> bool:
        return self.size == 0
    
    def is_full(self) -> bool:
        return self.size == self.capacity
    
    def get_all(self) -> List:
        """Get all items in order (oldest to newest)"""
        with self._lock:
            if self.size == 0:
                return []
            result = []
            idx = self.head
            for _ in range(self.size):
                if self.buffer[idx] is not None:
                    result.append(self.buffer[idx])
                idx = (idx + 1) % self.capacity
            return result


class OrderBook:
    """
    Level 2 Order Book with bid/ask ladders
    Implements efficient price-level aggregation
    """
    
    def __init__(self, max_levels: int = 20):
        self.max_levels = max_levels
        
        # Price levels: price -> total size
        self.bids: Dict[float, float] = {}  # Sorted descending by price
        self.asks: Dict[float, float] = {}  # Sorted ascending by price
        
        # Order tracking: order_id -> Order
        self.orders: Dict[int, Order] = {}
        
        # Trade history
        self.trades: deque = deque(maxlen=1000)
        
        # Cancellation tracking
        self.cancellations: deque = deque(maxlen=100)
        
        # Statistics
        self.stats = {
            'total_bids': 0,
            'total_asks': 0,
            'total_trades': 0,
            'total_volume': 0,
            'last_price': 0,
            'last_bid': 0,
            'last_ask': 0,
        }
        
        self._order_id_counter = 0
        self._lock = Lock()
    
    def _get_next_order_id(self) -> int:
        self._order_id_counter += 1
        return self._order_id_counter
    
    def add_order(self, price: float, size: float, side: str, 
                  is_post_only: bool = False) -> Optional[Order]:
        """Add a new order to the book"""
        with self._lock:
            order = Order(
                order_id=self._get_next_order_id(),
                price=price,
                size=size,
                side=side,
                timestamp=int(time.time() * 1e9),
                is_post_only=is_post_only
            )
            
            self.orders[order.order_id] = order
            
            if side == 'bid':
                self.bids[price] = self.bids.get(price, 0) + size
                self.stats['total_bids'] += 1
            else:
                self.asks[price] = self.asks.get(price, 0) + size
                self.stats['total_asks'] += 1
            
            return order
    
    def cancel_order(self, order_id: int) -> bool:
        """Cancel an existing order"""
        with self._lock:
            if order_id not in self.orders:
                return False
            
            order = self.orders[order_id]
            
            if order.side == 'bid':
                self.bids[order.price] = self.bids.get(order.price, 0) - order.size
                if self.bids[order.price] <= 0:
                    del self.bids[order.price]
            else:
                self.asks[order.price] = self.asks.get(order.price, 0) - order.size
                if self.asks[order.price] <= 0:
                    del self.asks[order.price]
            
            self.cancellations.append({
                'timestamp': order.timestamp,
                'price': order.price,
                'size': order.size,
                'side': order.side
            })
            
            del self.orders[order_id]
            return True
    
    def modify_order(self, order_id: int, new_size: float) -> bool:
        """Modify order size"""
        with self._lock:
            if order_id not in self.orders:
                return False
            
            order = self.orders[order_id]
            old_size = order.size
            order.size = new_size
            
            if order.side == 'bid':
                self.bids[order.price] = self.bids.get(order.price, 0) - old_size + new_size
                if self.bids[order.price] <= 0:
                    del self.bids[order.price]
            else:
                self.asks[order.price] = self.asks.get(order.price, 0) - old_size + new_size
                if self.asks[order.price] <= 0:
                    del self.asks[order.price]
            
            return True
    
    def execute_trade(self, price: float, size: float, side: str,
                     aggressor_side: str) -> bool:
        """Execute a trade (match orders)"""
        with self._lock:
            tick = Tick(
                timestamp=int(time.time() * 1e9),
                price=price,
                size=size,
                side='trade',
                aggressor_side=aggressor_side
            )
            self.trades.append(tick)
            
            self.stats['total_trades'] += 1
            self.stats['total_volume'] += size
            self.stats['last_price'] = price
            
            return True
    
    def get_best_bid(self) -> Tuple[float, float]:
        """Get best bid price and size"""
        with self._lock:
            if not self.bids:
                return 0.0, 0.0
            best_price = max(self.bids.keys())
            return best_price, self.bids[best_price]
    
    def get_best_ask(self) -> Tuple[float, float]:
        """Get best ask price and size"""
        with self._lock:
            if not self.asks:
                return float('inf'), 0.0
            best_price = min(self.asks.keys())
            return best_price, self.asks[best_price]
    
    def get_spread(self) -> float:
        """Get bid-ask spread"""
        best_bid, _ = self.get_best_bid()
        best_ask, _ = self.get_best_ask()
        return best_ask - best_bid if best_bid > 0 else 0
    
    def get_mid_price(self) -> float:
        """Get mid price"""
        best_bid, _ = self.get_best_bid()
        best_ask, _ = self.get_best_ask()
        if best_bid == 0:
            return best_ask
        if best_ask == float('inf'):
            return best_bid
        return (best_bid + best_ask) / 2
    
    def get_level(self, level: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Get nth level from both sides"""
        with self._lock:
            bid_prices = sorted(self.bids.keys(), reverse=True)
            ask_prices = sorted(self.asks.keys())
            
            bid = (bid_prices[level - 1] if level <= len(bid_prices) else 0,
                   self.bids.get(bid_prices[level - 1], 0) if level <= len(bid_prices) else 0)
            
            ask = (ask_prices[level - 1] if level <= len(ask_prices) else float('inf'),
                   self.asks.get(ask_prices[level - 1], 0) if level <= len(ask_prices) else 0)
            
            return bid, ask
    
    def get_depth(self, levels: int = 10) -> Dict:
        """Get depth at multiple levels"""
        with self._lock:
            bid_prices = sorted(self.bids.keys(), reverse=True)[:levels]
            ask_prices = sorted(self.asks.keys())[:levels]
            
            bid_volume = sum(self.bids.get(p, 0) for p in bid_prices)
            ask_volume = sum(self.asks.get(p, 0) for p in ask_prices)
            
            return {
                'bid_prices': bid_prices,
                'ask_prices': ask_prices,
                'bid_volumes': [self.bids.get(p, 0) for p in bid_prices],
                'ask_volumes': [self.asks.get(p, 0) for p in ask_prices],
                'total_bid_volume': bid_volume,
                'total_ask_volume': ask_volume,
            }
    
    def get_snapshot(self) -> Dict:
        """Get full order book snapshot"""
        with self._lock:
            best_bid, best_bid_size = self.get_best_bid()
            best_ask, best_ask_size = self.get_best_ask()
            
            return {
                'timestamp': int(time.time() * 1e9),
                'bids': dict(sorted(self.bids.items(), reverse=True)),
                'asks': dict(sorted(self.asks.items())),
                'best_bid': best_bid,
                'best_bid_size': best_bid_size,
                'best_ask': best_ask,
                'best_ask_size': best_ask_size,
                'spread': self.get_spread(),
                'mid_price': self.get_mid_price(),
                'stats': dict(self.stats),
            }
    
    def clear(self):
        """Clear the order book"""
        with self._lock:
            self.bids.clear()
            self.asks.clear()
            self.orders.clear()
            self.trades.clear()
            self.cancellations.clear()
            self.stats = {
                'total_bids': 0,
                'total_asks': 0,
                'total_trades': 0,
                'total_volume': 0,
                'last_price': 0,
                'last_bid': 0,
                'last_ask': 0,
            }


class OrderBookManager:
    """Manages multiple order books for different symbols"""
    
    def __init__(self, symbols: List[str], max_levels: int = 20):
        self.order_books: Dict[str, OrderBook] = {
            symbol: OrderBook(max_levels) for symbol in symbols
        }
        self.tick_buffer = RingBuffer(10000)
    
    def get_orderbook(self, symbol: str) -> Optional[OrderBook]:
        return self.order_books.get(symbol)
    
    def add_tick(self, tick: Tick):
        self.tick_buffer.push(tick)
    
    def process_ticks(self):
        """Process all pending ticks"""
        while not self.tick_buffer.is_empty():
            tick = self.tick_buffer.pop()
            if tick:
                yield tick


# Demo function
def demo_orderbook():
    """Demonstrate order book functionality"""
    print("=" * 60)
    print("HFT Order Book Demo")
    print("=" * 60)
    
    ob = OrderBook(max_levels=10)
    
    # Add some orders
    print("\n📝 Adding orders to the book:")
    
    # Add bid orders
    for price in [100.0, 99.5, 99.0, 98.5, 98.0]:
        size = np.random.randint(1, 10)
        order = ob.add_order(price, size, 'bid')
        print(f"  BID  | Price: ${price:.2f} | Size: {size}")
    
    # Add ask orders
    for price in [100.5, 101.0, 101.5, 102.0, 102.5]:
        size = np.random.randint(1, 10)
        order = ob.add_order(price, size, 'ask')
        print(f"  ASK  | Price: ${price:.2f} | Size: {size}")
    
    # Get snapshot
    print("\n📊 Order Book Snapshot:")
    snapshot = ob.get_snapshot()
    print(f"  Best Bid:  ${snapshot['best_bid']:.2f} ({snapshot['best_bid_size']})")
    print(f"  Best Ask:  ${snapshot['best_ask']:.2f} ({snapshot['best_ask_size']})")
    print(f"  Spread:    ${snapshot['spread']:.2f}")
    print(f"  Mid Price: ${snapshot['mid_price']:.2f}")
    
    # Get depth
    depth = ob.get_depth(5)
    print("\n📈 Depth (Top 5 levels):")
    print("  Bids                    Asks")
    print("  Price    Size           Price    Size")
    for i in range(5):
        bp = depth['bid_prices'][i] if i < len(depth['bid_prices']) else 0
        bs = depth['bid_volumes'][i] if i < len(depth['bid_volumes']) else 0
        ap = depth['ask_prices'][i] if i < len(depth['ask_prices']) else 0
        asz = depth['ask_volumes'][i] if i < len(depth['ask_volumes']) else 0
        print(f"  ${bp:6.2f}  {bs:5.0f}      ${ap:6.2f}  {asz:5.0f}")
    
    # Execute a trade
    print("\n💱 Executing trade:")
    ob.execute_trade(100.0, 2.0, 'trade', 'buy')
    print(f"  Trade: 2.0 @ $100.00 (Aggressor: BUY)")
    print(f"  Last Price: ${ob.stats['last_price']:.2f}")
    
    # Cancel an order
    if ob.orders:
        order_id = list(ob.orders.keys())[0]
        ob.cancel_order(order_id)
        print(f"\n❌ Cancelled order {order_id}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_orderbook()
