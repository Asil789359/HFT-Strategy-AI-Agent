"""
HFT Strategy AI Agent - Risk Engine
Enforces position limits, drawdown controls, and volatility-adjusted sizing
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import time


class RiskLevel(Enum):
    """Risk level classifications"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class OrderAction(Enum):
    """Order action decisions from risk engine"""
    ACCEPT = "accept"
    REJECT = "reject"
    MODIFY = "modify"
    REDUCE = "reduce"


@dataclass
class Position:
    """Current position information"""
    symbol: str
    size: float
    avg_price: float
    market_value: float
    unrealized_pnl: float
    realized_pnl: float


@dataclass
class RiskMetrics:
    """Risk metrics at a point in time"""
    total_exposure: float
    portfolio_value: float
    daily_pnl: float
    max_drawdown: float
    current_drawdown: float
    volatility: float
    var_95: float  # Value at Risk (95%)
    leverage: float


@dataclass
class RiskCheckResult:
    """Result of risk check"""
    action: OrderAction
    approved_size: float
    risk_level: RiskLevel
    reasons: List[str] = field(default_factory=list)
    metrics: Optional[RiskMetrics] = None


class RiskEngine:
    """
    Risk management engine for HFT trading
    
    Features:
    - Position size limits
    - Daily loss limits
    - Drawdown protection
    - Kill switch
    - Volatility-adjusted sizing
    - Inventory risk control
    """
    
    def __init__(self, config: Dict):
        self.max_position_size = config.get('max_position_size', 100)
        self.max_daily_loss = config.get('max_daily_loss', 10000)
        self.max_drawdown = config.get('max_drawdown', 0.15)
        self.kill_switch_threshold = config.get('kill_switch_threshold', 0.20)
        self.volatility_scaling = config.get('volatility_scaling', True)
        self.inventory_risk_coef = config.get('inventory_risk_coef', 0.3)
        self.confidence_threshold = config.get('confidence_threshold', 0.6)
        self.min_confidence = config.get('min_confidence', 0.5)
        
        # State tracking
        self.positions: Dict[str, Position] = {}
        self.daily_pnl = 0.0
        self.peak_value = 0.0
        self.current_value = 0.0
        self.initial_capital = 100000
        self.max_leverage = 3.0
        
        # Historical tracking
        self.pnl_history = []
        self.risk_events = []
        
        # Kill switch state
        self.kill_switch_triggered = False
        self.kill_switch_time = None
    
    def set_initial_capital(self, capital: float):
        """Set initial capital for the trading session"""
        self.initial_capital = capital
        self.peak_value = capital
        self.current_value = capital
    
    def update_position(self, symbol: str, size: float, price: float,
                       pnl: float = 0.0, realized_pnl: float = 0.0):
        """Update position for a symbol"""
        if symbol not in self.positions:
            self.positions[symbol] = Position(
                symbol=symbol,
                size=0,
                avg_price=0,
                market_value=0,
                unrealized_pnl=0,
                realized_pnl=0
            )
        
        pos = self.positions[symbol]
        
        if size == 0:
            # Position closed
            pos.size = 0
            pos.avg_price = 0
            pos.market_value = 0
            pos.unrealized_pnl = 0
        else:
            # Update position
            old_size = pos.size
            if old_size == 0:
                pos.avg_price = price
            elif (old_size > 0 and size > 0) or (old_size < 0 and size < 0):
                # Adding to position
                total_value = old_size * pos.avg_price + size * price
                pos.avg_price = total_value / (old_size + size)
            else:
                # Reducing or flipping position
                pos.avg_price = price
            
            pos.size = size
            pos.market_value = abs(size) * price
            pos.unrealized_pnl = pnl
        
        pos.realized_pnl += realized_pnl
        
        # Update portfolio value
        self._update_portfolio_value()
    
    def _update_portfolio_value(self):
        """Update total portfolio value"""
        total_pnl = sum(p.realized_pnl + p.unrealized_pnl for p in self.positions.values())
        self.current_value = self.initial_capital + self.daily_pnl + total_pnl
        self.peak_value = max(self.peak_value, self.current_value)
    
    def calculate_position_size(
        self,
        signal_confidence: float,
        volatility: float,
        inventory: float,
        signal_direction: int
    ) -> float:
        """
        Calculate position size based on risk parameters
        
        Formula:
        PositionSize = f(Volatility, Confidence, Inventory)
        
        Args:
            signal_confidence: AI model confidence (0-1)
            volatility: Current market volatility
            inventory: Current position size
            signal_direction: +1 for buy, -1 for sell, 0 for hold
            
        Returns:
            Recommended position size
        """
        if signal_direction == 0:
            return 0.0
        
        # Check kill switch
        if self.kill_switch_triggered:
            return 0.0
        
        # Confidence adjustment
        confidence_factor = max(0, (signal_confidence - self.min_confidence)) / (1 - self.min_confidence)
        
        # Volatility adjustment (inverse relationship)
        if self.volatility_scaling and volatility > 0:
            vol_factor = 1.0 / (1 + volatility * 10)
        else:
            vol_factor = 1.0
        
        # Inventory risk (reduce size if already have position in same direction)
        inventory_risk = 1.0 - self.inventory_risk_coef * abs(inventory) / max(self.max_position_size, 1)
        inventory_risk = max(0.2, inventory_risk)
        
        # Base position size
        base_size = self.max_position_size * confidence_factor * vol_factor * inventory_risk
        
        # Apply limits
        max_size = self.max_position_size
        if signal_direction > 0:
            # Long position
            max_size = min(max_size, self.max_position_size - max(0, inventory))
        else:
            # Short position
            max_size = min(max_size, self.max_position_size - max(0, -inventory))
        
        return min(base_size, max_size)
    
    def check_order(self, symbol: str, order_size: float, order_price: float,
                   confidence: float) -> RiskCheckResult:
        """Check if order passes risk controls"""
        reasons = []
        
        # Check kill switch
        if self.kill_switch_triggered:
            return RiskCheckResult(
                action=OrderAction.REJECT,
                approved_size=0,
                risk_level=RiskLevel.CRITICAL,
                reasons=["Kill switch triggered - trading disabled"],
                metrics=self.get_risk_metrics()
            )
        
        # Get current position
        current_pos = self.positions.get(symbol, Position(symbol, 0, 0, 0, 0, 0))
        
        # Check position limits
        new_size = current_pos.size + order_size
        if abs(new_size) > self.max_position_size:
            reasons.append(f"Would exceed max position size: {abs(new_size)} > {self.max_position_size}")
            return RiskCheckResult(
                action=OrderAction.REJECT,
                approved_size=0,
                risk_level=RiskLevel.HIGH,
                reasons=reasons,
                metrics=self.get_risk_metrics()
            )
        
        # Check confidence threshold
        if confidence < self.min_confidence:
            reasons.append(f"Signal confidence below minimum: {confidence:.2f} < {self.min_confidence}")
            return RiskCheckResult(
                action=OrderAction.REJECT,
                approved_size=0,
                risk_level=RiskLevel.MEDIUM,
                reasons=reasons,
                metrics=self.get_risk_metrics()
            )
        
        # Check daily loss limit
        if self.daily_pnl < -self.max_daily_loss:
            reasons.append(f"Daily loss limit exceeded: ${self.daily_pnl:.2f} < -${self.max_daily_loss:.2f}")
            return RiskCheckResult(
                action=OrderAction.REJECT,
                approved_size=0,
                risk_level=RiskLevel.CRITICAL,
                reasons=reasons,
                metrics=self.get_risk_metrics()
            )
        
        # Check drawdown
        current_drawdown = (self.peak_value - self.current_value) / self.peak_value if self.peak_value > 0 else 0
        if current_drawdown > self.max_drawdown:
            reasons.append(f"Max drawdown exceeded: {current_drawdown:.2%} > {self.max_drawdown:.2%}")
            return RiskCheckResult(
                action=OrderAction.REJECT,
                approved_size=0,
                risk_level=RiskLevel.CRITICAL,
                reasons=reasons,
                metrics=self.get_risk_metrics()
            )
        
        # Check leverage
        total_exposure = sum(p.market_value for p in self.positions.values())
        leverage = total_exposure / self.current_value if self.current_value > 0 else 0
        if leverage > self.max_leverage:
            reasons.append(f"Leverage limit exceeded: {leverage:.2f} > {self.max_leverage:.2f}")
            return RiskCheckResult(
                action=OrderAction.REDUCE,
                approved_size=order_size * 0.5,
                risk_level=RiskLevel.HIGH,
                reasons=reasons,
                metrics=self.get_risk_metrics()
            )
        
        # Calculate approved size
        approved_size = self.calculate_position_size(
            confidence,
            0.02,  # Default volatility
            current_pos.size,
            1 if order_size > 0 else -1
        )
        
        # Determine risk level
        if abs(new_size) / self.max_position_size > 0.8:
            risk_level = RiskLevel.HIGH
        elif abs(new_size) / self.max_position_size > 0.5:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW
        
        # Add approved size to reasons if modified
        if approved_size < order_size:
            reasons.append(f"Size reduced from {order_size} to {approved_size} for risk management")
            action = OrderAction.MODIFY
        else:
            action = OrderAction.ACCEPT
        
        return RiskCheckResult(
            action=action,
            approved_size=min(approved_size, abs(order_size)) * (1 if order_size > 0 else -1),
            risk_level=risk_level,
            reasons=reasons if reasons else ["Order approved"],
            metrics=self.get_risk_metrics()
        )
    
    def get_risk_metrics(self) -> RiskMetrics:
        """Get current risk metrics"""
        total_exposure = sum(p.market_value for p in self.positions.values())
        current_drawdown = (self.peak_value - self.current_value) / self.peak_value if self.peak_value > 0 else 0
        
        # Calculate volatility from PnL history
        volatility = 0.0
        if len(self.pnl_history) > 20:
            returns = np.diff(self.pnl_history) / np.array(self.pnl_history[:-1] + [1])
            volatility = np.std(returns) if len(returns) > 0 else 0
        
        # Calculate VaR (simplified)
        var_95 = total_exposure * volatility * 1.65 if volatility > 0 else 0
        
        leverage = total_exposure / self.current_value if self.current_value > 0 else 0
        
        return RiskMetrics(
            total_exposure=total_exposure,
            portfolio_value=self.current_value,
            daily_pnl=self.daily_pnl,
            max_drawdown=(self.peak_value - self.current_value) / self.peak_value if self.peak_value > 0 else 0,
            current_drawdown=current_drawdown,
            volatility=volatility,
            var_95=var_95,
            leverage=leverage
        )
    
    def update_daily_pnl(self, pnl: float):
        """Update daily PnL"""
        self.daily_pnl += pnl
        self.pnl_history.append(self.current_value)
        
        # Check for kill switch
        if self.peak_value > 0:
            drawdown = (self.peak_value - self.current_value) / self.peak_value
            if drawdown > self.kill_switch_threshold:
                self.trigger_kill_switch(f"Drawdown {drawdown:.2%} exceeded threshold")
    
    def trigger_kill_switch(self, reason: str):
        """Trigger the kill switch"""
        if not self.kill_switch_triggered:
            self.kill_switch_triggered = True
            self.kill_switch_time = int(time.time() * 1000)
            self.risk_events.append({
                'time': self.kill_switch_time,
                'type': 'kill_switch',
                'reason': reason
            })
            print(f"🚨 KILL SWITCH TRIGGERED: {reason}")
    
    def reset_kill_switch(self):
        """Reset the kill switch (manual intervention)"""
        self.kill_switch_triggered = False
        self.kill_switch_time = None
    
    def reset_daily(self):
        """Reset daily tracking (call at start of new day)"""
        self.daily_pnl = 0.0
        self.peak_value = self.current_value
        self.pnl_history = []
    
    def get_status(self) -> Dict:
        """Get current risk status"""
        metrics = self.get_risk_metrics()
        
        return {
            'kill_switch_active': self.kill_switch_triggered,
            'positions': {sym: {
                'size': pos.size,
                'avg_price': pos.avg_price,
                'unrealized_pnl': pos.unrealized_pnl
            } for sym, pos in self.positions.items()},
            'daily_pnl': self.daily_pnl,
            'portfolio_value': self.current_value,
            'max_drawdown': metrics.current_drawdown,
            'leverage': metrics.leverage,
            'risk_events': len(self.risk_events)
        }


# Demo function
def demo_risk():
    """Demonstrate risk engine functionality"""
    print("=" * 60)
    print("HFT Risk Engine Demo")
    print("=" * 60)
    
    config = {
        'max_position_size': 100,
        'max_daily_loss': 10000,
        'max_drawdown': 0.15,
        'kill_switch_threshold': 0.20,
        'volatility_scaling': True,
        'inventory_risk_coef': 0.3,
        'confidence_threshold': 0.6,
        'min_confidence': 0.5,
    }
    
    # Create risk engine
    risk = RiskEngine(config)
    risk.set_initial_capital(100000)
    
    print("\n💼 Initial Status:")
    print(f"  Capital: ${risk.current_value:,.2f}")
    print(f"  Max Position: {risk.max_position_size}")
    print(f"  Max Daily Loss: ${risk.max_daily_loss:,.2f}")
    
    # Test position sizing
    print("\n📊 Position Sizing Tests:")
    print("-" * 40)
    
    test_cases = [
        (0.9, 0.02, 0, 1),   # High confidence, no position
        (0.7, 0.02, 0, 1),   # Medium confidence
        (0.5, 0.02, 0, 1),   # Low confidence
        (0.9, 0.05, 0, 1),   # High volatility
        (0.9, 0.02, 50, 1),  # Existing long position
        (0.9, 0.02, -50, -1), # Existing short, new short
    ]
    
    for conf, vol, inv, direction in test_cases:
        size = risk.calculate_position_size(conf, vol, inv, direction)
        print(f"  Confidence: {conf:.0%}, Vol: {vol:.0%}, Inv: {inv:+d}, Dir: {direction:+d}")
        print(f"    → Size: {size:.2f}")
    
    # Test order checks
    print("\n✅ Order Risk Checks:")
    print("-" * 40)
    
    risk.update_position('BTC-USD', 30, 50000)
    
    result = risk.check_order('BTC-USD', 20, 50000, 0.8)
    print(f"  Order: Buy 20 @ $50,000 (Confidence: 80%)")
    print(f"    Action: {result.action.value}")
    print(f"    Approved Size: {result.approved_size}")
    print(f"    Risk Level: {result.risk_level.value}")
    print(f"    Reasons: {', '.join(result.reasons)}")
    
    # Test limit breach
    result2 = risk.check_order('BTC-USD', 200, 50000, 0.8)
    print(f"\n  Order: Buy 200 @ $50,000 (Confidence: 80%)")
    print(f"    Action: {result2.action.value}")
    print(f"    Reasons: {', '.join(result2.reasons)}")
    
    # Test low confidence
    result3 = risk.check_order('BTC-USD', 10, 50000, 0.4)
    print(f"\n  Order: Buy 10 @ $50,000 (Confidence: 40%)")
    print(f"    Action: {result3.action.value}")
    print(f"    Reasons: {', '.join(result3.reasons)}")
    
    # Get risk metrics
    print("\n📈 Risk Metrics:")
    print("-" * 40)
    
    metrics = risk.get_risk_metrics()
    print(f"  Total Exposure: ${metrics.total_exposure:,.2f}")
    print(f"  Portfolio Value: ${metrics.portfolio_value:,.2f}")
    print(f"  Daily PnL: ${metrics.daily_pnl:,.2f}")
    print(f"  Current Drawdown: {metrics.current_drawdown:.2%}")
    print(f"  Leverage: {metrics.leverage:.2f}x")
    
    # Simulate daily loss
    print("\n💰 Simulating PnL:")
    print("-" * 40)
    
    for i, pnl in enumerate([-1000, -5000, -9000, -11000]):
        risk.update_daily_pnl(pnl)
        status = risk.get_status()
        print(f"  PnL: ${pnl:+,.2f} → Daily: ${risk.daily_pnl:+,.2f}, Kill Switch: {status['kill_switch_active']}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_risk()
