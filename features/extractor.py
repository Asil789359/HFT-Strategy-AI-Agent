"""
HFT Strategy AI Agent - Feature Extractor
Extracts microstructure features from order book data
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from collections import deque
import time


@dataclass
class MarketFeatures:
    """Extracted market microstructure features"""
    # Price features
    mid_price: float
    spread: float
    spread_bps: float  # basis points
    microprice: float
    vwap: float
    
    # Volume features
    bid_volume: float
    ask_volume: float
    total_volume: float
    imbalance: float
    imbalance_weighted: float
    depth_ratio: float
    
    # Flow features
    order_flow_imbalance: float
    trade_buy_ratio: float
    cancel_velocity: float
    
    # Derived features
    price_impact: float
    liquidity_score: float
    volatility_estimate: float
    
    # Metadata
    timestamp: int
    sequence: int


class FeatureExtractor:
    """
    Extracts HFT-style microstructure features from order book
    
    Features:
    - Order Book Imbalance: (BidVol - AskVol) / (BidVol + AskVol)
    - Spread Width
    - Depth Ratio
    - Order Flow Imbalance
    - Cancellation Velocity
    - Trade Aggressor Side
    - Microprice (volume-weighted mid price)
    - VWAP
    """
    
    def __init__(self, config: Dict):
        self.imbalance_window = config.get('imbalance_window', 10)
        self.flow_window = config.get('flow_window', 20)
        self.cancel_window = config.get('cancel_window', 50)
        self.microprice_alpha = config.get('microprice_alpha', 0.5)
        self.vwap_window = config.get('vwap_window', 5)
        
        # Historical tracking
        self.imbalance_history = deque(maxlen=self.imbalance_window)
        self.trade_history = deque(maxlen=100)
        self.cancel_history = deque(maxlen=self.cancel_window)
        self.price_history = deque(maxlen=100)
        
        self.sequence = 0
    
    def extract_features(self, orderbook_snapshot: Dict) -> MarketFeatures:
        """Extract all features from order book snapshot"""
        self.sequence += 1
        
        # Get basic data
        bids = orderbook_snapshot.get('bids', {})
        asks = orderbook_snapshot.get('asks', {})
        best_bid = orderbook_snapshot.get('best_bid', 0)
        best_ask = orderbook_snapshot.get('best_ask', float('inf'))
        
        # Price features
        mid_price = (best_bid + best_ask) / 2 if best_bid > 0 and best_ask < float('inf') else best_bid
        spread = best_ask - best_bid if best_bid > 0 else 0
        spread_bps = (spread / mid_price * 10000) if mid_price > 0 else 0
        
        # Microprice calculation
        bid_vol = sum(bids.values())
        ask_vol = sum(asks.values())
        microprice = self._calculate_microprice(best_bid, best_ask, bid_vol, ask_vol)
        
        # VWAP
        vwap = self._calculate_vwap(bids, asks)
        
        # Volume features
        bid_volume = bid_vol
        ask_volume = ask_vol
        total_volume = bid_volume + ask_volume
        
        # Order book imbalance
        imbalance = self._calculate_imbalance(bid_volume, ask_volume)
        imbalance_weighted = self._calculate_weighted_imbalance(bids, asks)
        
        # Depth ratio
        depth_ratio = self._calculate_depth_ratio(bids, asks)
        
        # Track imbalance history
        self.imbalance_history.append(imbalance)
        
        # Order flow imbalance
        order_flow_imbalance = self._calculate_order_flow_imbalance()
        
        # Trade features
        trade_buy_ratio = self._calculate_trade_buy_ratio()
        
        # Cancellation velocity
        cancel_velocity = self._calculate_cancel_velocity()
        
        # Price impact estimate
        price_impact = self._estimate_price_impact(imbalance, spread)
        
        # Liquidity score
        liquidity_score = self._calculate_liquidity_score(bid_volume, ask_volume, spread, depth_ratio)
        
        # Volatility estimate
        volatility_estimate = self._estimate_volatility()
        
        # Track price
        if mid_price > 0:
            self.price_history.append(mid_price)
        
        return MarketFeatures(
            mid_price=mid_price,
            spread=spread,
            spread_bps=spread_bps,
            microprice=microprice,
            vwap=vwap,
            bid_volume=bid_volume,
            ask_volume=ask_volume,
            total_volume=total_volume,
            imbalance=imbalance,
            imbalance_weighted=imbalance_weighted,
            depth_ratio=depth_ratio,
            order_flow_imbalance=order_flow_imbalance,
            trade_buy_ratio=trade_buy_ratio,
            cancel_velocity=cancel_velocity,
            price_impact=price_impact,
            liquidity_score=liquidity_score,
            volatility_estimate=volatility_estimate,
            timestamp=orderbook_snapshot.get('timestamp', int(time.time() * 1e9)),
            sequence=self.sequence
        )
    
    def _calculate_microprice(self, best_bid: float, best_ask: float,
                             bid_vol: float, ask_vol: float) -> float:
        """Calculate microprice (volume-weighted mid price)"""
        if bid_vol + ask_vol == 0:
            return (best_bid + best_ask) / 2 if best_bid > 0 else best_bid
        
        total_vol = bid_vol + ask_vol
        microprice = (
            best_bid * ask_vol + best_ask * bid_vol
        ) / total_vol
        
        # Apply smoothing
        mid = (best_bid + best_ask) / 2
        return self.microprice_alpha * microprice + (1 - self.microprice_alpha) * mid
    
    def _calculate_vwap(self, bids: Dict[float, float], asks: Dict[float, float]) -> float:
        """Calculate Volume Weighted Average Price"""
        total_value = 0
        total_vol = 0
        
        for price, vol in bids.items():
            total_value += price * vol
            total_vol += vol
        
        for price, vol in asks.items():
            total_value += price * vol
            total_vol += vol
        
        return total_value / total_vol if total_vol > 0 else 0
    
    def _calculate_imbalance(self, bid_vol: float, ask_vol: float) -> float:
        """
        Calculate Order Book Imbalance
        Formula: (BidVol - AskVol) / (BidVol + AskVol)
        Range: -1 (all asks) to +1 (all bids)
        """
        total = bid_vol + ask_vol
        if total == 0:
            return 0
        return (bid_vol - ask_vol) / total
    
    def _calculate_weighted_imbalance(self, bids: Dict[float, float],
                                      asks: Dict[float, float]) -> float:
        """Calculate volume-weighted imbalance (closer levels have more weight)"""
        bid_weighted = 0
        ask_weighted = 0
        
        # Weight by inverse distance from best price
        bid_prices = sorted(bids.keys(), reverse=True)
        ask_prices = sorted(asks.keys())
        
        for i, price in enumerate(bid_prices):
            weight = 1.0 / (i + 1)
            bid_weighted += bids[price] * weight
        
        for i, price in enumerate(ask_prices):
            weight = 1.0 / (i + 1)
            ask_weighted += asks[price] * weight
        
        total = bid_weighted + ask_weighted
        if total == 0:
            return 0
        return (bid_weighted - ask_weighted) / total
    
    def _calculate_depth_ratio(self, bids: Dict[float, float],
                               asks: Dict[float, float]) -> float:
        """Calculate depth ratio between bid and ask sides"""
        bid_depth = len(bids)
        ask_depth = len(asks)
        
        if bid_depth == 0 and ask_depth == 0:
            return 1.0
        
        return min(bid_depth, ask_depth) / max(bid_depth, ask_depth) if max(bid_depth, ask_depth) > 0 else 1.0
    
    def _calculate_order_flow_imbalance(self) -> float:
        """Calculate order flow imbalance from recent history"""
        if len(self.imbalance_history) < 2:
            return 0
        
        # Use recent imbalance changes
        ofi = 0
        for i in range(1, len(self.imbalance_history)):
            ofi += self.imbalance_history[i] - self.imbalance_history[i-1]
        
        return np.tanh(ofi)
    
    def _calculate_trade_buy_ratio(self) -> float:
        """Calculate buy/sell trade ratio"""
        if not self.trade_history:
            return 0.5
        
        buys = sum(1 for t in self.trade_history if t.get('side') == 'buy')
        return buys / len(self.trade_history)
    
    def _calculate_cancel_velocity(self) -> float:
        """Calculate cancellation velocity (cancellations per second)"""
        if not self.cancel_history:
            return 0
        
        # Get recent cancellations
        now = time.time()
        recent = [c for c in self.cancel_history if now - c.get('time', 0) < 1.0]
        
        return len(recent)
    
    def _estimate_price_impact(self, imbalance: float, spread: float) -> float:
        """Estimate price impact based on order imbalance"""
        # Simplified temporary impact model
        return imbalance * spread * 0.5
    
    def _calculate_liquidity_score(self, bid_vol: float, ask_vol: float,
                                   spread: float, depth_ratio: float) -> float:
        """Calculate overall liquidity score"""
        # High volume + low spread + high depth = high liquidity
        vol_score = min(1.0, (bid_vol + ask_vol) / 10000)
        spread_score = max(0, 1 - spread / 10)  # Assume 10 is high spread
        
        return (vol_score * 0.4 + spread_score * 0.4 + depth_ratio * 0.2)
    
    def _estimate_volatility(self) -> float:
        """Estimate recent volatility from price history"""
        if len(self.price_history) < 2:
            return 0.02  # Default 2%
        
        prices = list(self.price_history)
        returns = np.diff(prices) / prices[:-1]
        
        if len(returns) == 0:
            return 0.02
        
        return np.std(returns) * np.sqrt(100)  # Annualize-ish
    
    def add_trade(self, price: float, size: float, side: str):
        """Add trade to history"""
        self.trade_history.append({
            'price': price,
            'size': size,
            'side': side,
            'time': time.time()
        })
    
    def add_cancellation(self, size: float):
        """Add cancellation to history"""
        self.cancel_history.append({
            'size': size,
            'time': time.time()
        })
    
    def get_feature_vector(self, features: MarketFeatures) -> np.ndarray:
        """Convert features to numpy array for ML model"""
        return np.array([
            features.mid_price,
            features.spread,
            features.spread_bps,
            features.microprice,
            features.vwap,
            features.bid_volume,
            features.ask_volume,
            features.total_volume,
            features.imbalance,
            features.imbalance_weighted,
            features.depth_ratio,
            features.order_flow_imbalance,
            features.trade_buy_ratio,
            features.cancel_velocity,
            features.price_impact,
            features.liquidity_score,
            features.volatility_estimate,
            features.mid_price - features.microprice,  # microprice deviation
            features.mid_price - features.vwap,  # vwap deviation
            features.sequence % 1000,  # time feature
        ], dtype=np.float32)
    
    def reset(self):
        """Reset extractor state"""
        self.imbalance_history.clear()
        self.trade_history.clear()
        self.cancel_history.clear()
        self.price_history.clear()
        self.sequence = 0


class FeatureNormalizer:
    """Normalizes features for ML model input"""
    
    def __init__(self):
        self.feature_mean = None
        self.feature_std = None
        self.fitted = False
    
    def fit(self, features: List[MarketFeatures]):
        """Fit normalizer on historical features"""
        vectors = [self._extract_vector(f) for f in features]
        self.feature_mean = np.mean(vectors, axis=0)
        self.feature_std = np.std(vectors, axis=0) + 1e-8
        self.fitted = True
    
    def transform(self, features: MarketFeatures) -> np.ndarray:
        """Transform features using fitted parameters"""
        if not self.fitted:
            return self._extract_vector(features)
        
        vector = self._extract_vector(features)
        return (vector - self.feature_mean) / self.feature_std
    
    def _extract_vector(self, features: MarketFeatures) -> np.ndarray:
        """Extract raw vector from features"""
        return np.array([
            features.mid_price,
            features.spread,
            features.spread_bps,
            features.microprice,
            features.vwap,
            features.bid_volume,
            features.ask_volume,
            features.total_volume,
            features.imbalance,
            features.imbalance_weighted,
            features.depth_ratio,
            features.order_flow_imbalance,
            features.trade_buy_ratio,
            features.cancel_velocity,
            features.price_impact,
            features.liquidity_score,
            features.volatility_estimate,
            features.mid_price - features.microprice,
            features.mid_price - features.vwap,
        ], dtype=np.float32)


# Demo function
def demo_feature_extraction():
    """Demonstrate feature extraction"""
    print("=" * 60)
    print("HFT Feature Extraction Demo")
    print("=" * 60)
    
    config = {
        'imbalance_window': 10,
        'flow_window': 20,
        'cancel_window': 50,
        'microprice_alpha': 0.5,
        'vwap_window': 5,
    }
    
    extractor = FeatureExtractor(config)
    
    # Simulate order book snapshots
    print("\n📊 Extracting features from order book snapshots:")
    print("-" * 50)
    
    for i in range(5):
        # Create synthetic order book
        snapshot = {
            'timestamp': int(time.time() * 1e9),
            'bids': {
                100.0 - i * 0.1: 10 + i,
                99.9 - i * 0.1: 8 + i,
                99.8 - i * 0.1: 5 + i,
                99.7 - i * 0.1: 3 + i,
                99.6 - i * 0.1: 2 + i,
            },
            'asks': {
                100.1 + i * 0.1: 10 + i,
                100.2 + i * 0.1: 8 + i,
                100.3 + i * 0.1: 5 + i,
                100.4 + i * 0.1: 3 + i,
                100.5 + i * 0.1: 2 + i,
            },
            'best_bid': 100.0 - i * 0.1,
            'best_ask': 100.1 + i * 0.1,
        }
        
        features = extractor.extract_features(snapshot)
        
        print(f"\n  Snapshot {i+1}:")
        print(f"    Mid Price:    ${features.mid_price:.4f}")
        print(f"    Spread:        ${features.spread:.4f} ({features.spread_bps:.2f} bps)")
        print(f"    Microprice:    ${features.microprice:.4f}")
        print(f"    VWAP:          ${features.vwap:.4f}")
        print(f"    Bid Volume:    {features.bid_volume:.2f}")
        print(f"    Ask Volume:    {features.ask_volume:.2f}")
        print(f"    Imbalance:     {features.imbalance:+.4f}")
        print(f"    Depth Ratio:   {features.depth_ratio:.4f}")
        print(f"    Liquidity:     {features.liquidity_score:.4f}")
    
    # Feature vector
    print("\n📈 Feature Vector (ML Input):")
    print("-" * 50)
    
    vector = extractor.get_feature_vector(features)
    feature_names = [
        'mid_price', 'spread', 'spread_bps', 'microprice', 'vwap',
        'bid_vol', 'ask_vol', 'total_vol', 'imbalance', 'imbalance_w',
        'depth_ratio', 'order_flow', 'trade_buy_ratio', 'cancel_vel',
        'price_impact', 'liquidity', 'volatility', 'microprice_dev',
        'vwap_dev', 'sequence'
    ]
    
    for name, val in zip(feature_names, vector):
        print(f"    {name:15s}: {val:12.6f}")
    
    # Add some trades and cancellations
    print("\n💱 Adding trade history:")
    print("-" * 50)
    
    for i in range(10):
        side = 'buy' if i % 3 != 0 else 'sell'
        extractor.add_trade(100.0 + np.random.randn() * 0.1, np.random.randint(1, 10), side)
    
    for i in range(5):
        extractor.add_cancellation(np.random.randint(1, 5))
    
    # Re-extract features
    features2 = extractor.extract_features(snapshot)
    print(f"  Trade Buy Ratio: {features2.trade_buy_ratio:.4f}")
    print(f"  Cancel Velocity: {features2.cancel_velocity:.2f}/s")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_feature_extraction()
