"""
HFT Strategy AI Agent - Multi-Agent Architecture
Coordinates Signal, Risk, Execution, and Monitoring agents
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from enum import Enum
from collections import deque
import threading


class AgentState(Enum):
    """Agent state"""
    IDLE = "idle"
    PROCESSING = "processing"
    WAITING = "waiting"
    ERROR = "error"


@dataclass
class AgentMessage:
    """Message between agents"""
    sender: str
    receiver: str
    type: str
    payload: Dict
    timestamp: int = field(default_factory=lambda: int(time.time() * 1e9))


class EventBus:
    """
    Event bus for agent communication (Kafka-style)
    """
    
    def __init__(self):
        self.subscribers: Dict[str, List[Callable]] = {}
        self.message_queue = deque(maxlen=10000)
        self._lock = threading.Lock()
    
    def subscribe(self, agent_name: str, callback: Callable):
        """Subscribe to messages for an agent"""
        if agent_name not in self.subscribers:
            self.subscribers[agent_name] = []
        self.subscribers[agent_name].append(callback)
    
    def publish(self, message: AgentMessage):
        """Publish message to subscribers"""
        with self._lock:
            self.message_queue.append(message)
            
            # Deliver to subscriber
            if message.receiver in self.subscribers:
                for callback in self.subscribers[message.receiver]:
                    callback(message)
    
    def get_messages(self, agent_name: str, since: int = 0) -> List[AgentMessage]:
        """Get messages for an agent"""
        with self._lock:
            return [
                m for m in self.message_queue
                if m.receiver == agent_name and m.timestamp > since
            ]


class SignalAgent:
    """
    Signal Agent - Generates trading signals from AI model
    """
    
    def __init__(self, ai_engine, config: Dict, event_bus: EventBus):
        self.ai_engine = ai_engine
        self.config = config
        self.event_bus = event_bus
        self.state = AgentState.IDLE
        
        self.update_interval = config.get('signal_update_interval', 10)  # ms
        
        # Feature buffer
        self.feature_buffer = deque(maxlen=100)
        
    def process(self, features: np.ndarray) -> Optional[Dict]:
        """Process features and generate signal"""
        self.state = AgentState.PROCESSING
        
        try:
            # Add to AI engine
            self.ai_engine.add_feature(features)
            
            # Get prediction
            signal = self.ai_engine.predict()
            
            if signal:
                # Publish signal
                self.event_bus.publish(AgentMessage(
                    sender='signal_agent',
                    receiver='risk_agent',
                    type='signal',
                    payload={
                        'direction': signal.direction,
                        'confidence': signal.confidence,
                        'probability_up': signal.probability_up,
                        'probability_down': signal.probability_down,
                        'timestamp': signal.timestamp
                    }
                ))
                
                return {
                    'signal': signal,
                    'features': features
                }
            
            self.state = AgentState.IDLE
            return None
            
        except Exception as e:
            self.state = AgentState.ERROR
            print(f"SignalAgent error: {e}")
            return None


class RiskAgent:
    """
    Risk Agent - Manages risk and position sizing
    """
    
    def __init__(self, risk_engine, config: Dict, event_bus: EventBus):
        self.risk_engine = risk_engine
        self.config = config
        self.event_bus = event_bus
        self.state = AgentState.IDLE
        
        self.check_interval = config.get('risk_check_interval', 50)  # ms
        
        # Risk limits
        self.max_position_pct = 0.3  # 30% of max
        
    def process(self, signal_data: Dict) -> Optional[Dict]:
        """Process signal and apply risk controls"""
        self.state = AgentState.PROCESSING
        
        try:
            signal = signal_data.get('signal')
            if not signal:
                self.state = AgentState.IDLE
                return None
            
            # Calculate position size
            position_size = self.risk_engine.calculate_position_size(
                signal_confidence=signal.confidence,
                volatility=0.02,  # Could be passed in
                inventory=0,  # Current position
                signal_direction=signal.direction
            )
            
            # Check order
            check_result = self.risk_engine.check_order(
                symbol='BTC-USD',
                order_size=position_size * signal.direction,
                order_price=50000,  # Current price
                confidence=signal.confidence
            )
            
            # Publish approved order
            if check_result.action.value in ['accept', 'modify']:
                self.event_bus.publish(AgentMessage(
                    sender='risk_agent',
                    receiver='execution_agent',
                    type='order',
                    payload={
                        'size': check_result.approved_size,
                        'side': 'buy' if check_result.approved_size > 0 else 'sell',
                        'confidence': signal.confidence,
                        'risk_level': check_result.risk_level.value,
                        'timestamp': int(time.time() * 1e9)
                    }
                ))
            
            self.state = AgentState.IDLE
            
            return {
                'approved': check_result.action.value in ['accept', 'modify'],
                'size': check_result.approved_size,
                'risk_level': check_result.risk_level.value,
                'reasons': check_result.reasons
            }
            
        except Exception as e:
            self.state = AgentState.ERROR
            print(f"RiskAgent error: {e}")
            return None


class ExecutionAgent:
    """
    Execution Agent - Executes orders
    """
    
    def __init__(self, execution_engine, config: Dict, event_bus: EventBus):
        self.execution_engine = execution_engine
        self.config = config
        self.event_bus = event_bus
        self.state = AgentState.IDLE
        
        self.execution_interval = config.get('execution_interval', 100)  # ms
        
        # Track pending orders
        self.pending_orders = []
        
    def process(self, order_data: Dict) -> Optional[Dict]:
        """Process and execute order"""
        self.state = AgentState.PROCESSING
        
        try:
            from execution.executor import OrderSide, OrderType
            
            side = OrderSide.BUY if order_data.get('side') == 'buy' else OrderSide.SELL
            size = abs(order_data.get('size', 0))
            
            if size == 0:
                self.state = AgentState.IDLE
                return None
            
            # Create order
            order = self.execution_engine.create_order(
                symbol='BTC-USD',
                side=side,
                size=size,
                order_type=OrderType.LIMIT,
                price=50000  # Current price
            )
            
            # Submit order
            result = self.execution_engine.submit_order(order, 50000)
            
            # Publish execution result
            self.event_bus.publish(AgentMessage(
                sender='execution_agent',
                receiver='monitoring_agent',
                type='execution',
                payload={
                    'success': result.success,
                    'order_id': order.order_id,
                    'filled_size': order.filled_size,
                    'fill_price': order.avg_fill_price,
                    'commission': order.commission,
                    'timestamp': int(time.time() * 1e9)
                }
            ))
            
            self.state = AgentState.IDLE
            
            return {
                'success': result.success,
                'order_id': order.order_id,
                'filled_size': order.filled_size,
                'fill_price': order.avg_fill_price
            }
            
        except Exception as e:
            self.state = AgentState.ERROR
            print(f"ExecutionAgent error: {e}")
            return None


class MonitoringAgent:
    """
    Monitoring Agent - Tracks performance and logs
    """
    
    def __init__(self, config: Dict, event_bus: EventBus):
        self.config = config
        self.event_bus = event_bus
        self.state = AgentState.IDLE
        
        # Performance tracking
        self.performance_metrics = {
            'signals_generated': 0,
            'orders_executed': 0,
            'orders_failed': 0,
            'total_volume': 0,
            'total_pnl': 0,
            'latency_samples': [],
            'start_time': int(time.time() * 1e9)
        }
        
        # Subscribe to messages
        self.event_bus.subscribe('monitoring_agent', self._handle_message)
    
    def _handle_message(self, message: AgentMessage):
        """Handle incoming messages"""
        if message.type == 'signal':
            self.performance_metrics['signals_generated'] += 1
        
        elif message.type == 'execution':
            payload = message.payload
            if payload.get('success'):
                self.performance_metrics['orders_executed'] += 1
                self.performance_metrics['total_volume'] += payload.get('filled_size', 0)
            else:
                self.performance_metrics['orders_failed'] += 1
        
        elif message.type == 'latency':
            self.performance_metrics['latency_samples'].append(
                message.payload.get('latency_us', 0)
            )
    
    def get_metrics(self) -> Dict:
        """Get current performance metrics"""
        elapsed_time = (int(time.time() * 1e9) - self.performance_metrics['start_time']) / 1e9
        
        latencies = self.performance_metrics['latency_samples']
        
        return {
            'signals_generated': self.performance_metrics['signals_generated'],
            'orders_executed': self.performance_metrics['orders_executed'],
            'orders_failed': self.performance_metrics['orders_failed'],
            'total_volume': self.performance_metrics['total_volume'],
            'execution_rate': self.performance_metrics['orders_executed'] / max(elapsed_time, 1),
            'signal_rate': self.performance_metrics['signals_generated'] / max(elapsed_time, 1),
            'avg_latency_us': np.mean(latencies) if latencies else 0,
            'p50_latency': np.percentile(latencies, 50) if latencies else 0,
            'p95_latency': np.percentile(latencies, 95) if latencies else 0,
            'elapsed_time_sec': elapsed_time
        }


class MultiAgentSystem:
    """
    Multi-Agent System Coordinator
    Manages all agents and their communication
    """
    
    def __init__(self, config: Dict):
        self.config = config
        self.event_bus = EventBus()
        
        # Components
        self.ai_engine = None
        self.risk_engine = None
        self.execution_engine = None
        
        # Agents
        self.signal_agent = None
        self.risk_agent = None
        self.execution_agent = None
        self.monitoring_agent = None
        
        # State
        self.running = False
        self.tick_count = 0
        
    def initialize(self, ai_engine, risk_engine, execution_engine):
        """Initialize all components"""
        self.ai_engine = ai_engine
        self.risk_engine = risk_engine
        self.execution_engine = execution_engine
        
        # Create agents
        self.signal_agent = SignalAgent(
            ai_engine, self.config, self.event_bus
        )
        
        self.risk_agent = RiskAgent(
            risk_engine, self.config, self.event_bus
        )
        
        self.execution_agent = ExecutionAgent(
            execution_engine, self.config, self.event_bus
        )
        
        self.monitoring_agent = MonitoringAgent(
            self.config, self.event_bus
        )
        
        # Subscribe to events
        self.event_bus.subscribe('risk_agent', self._on_risk_decision)
        self.event_bus.subscribe('execution_agent', self._on_execution)
    
    def _on_risk_decision(self, message: AgentMessage):
        """Handle risk agent decisions"""
        if message.type == 'order':
            self.execution_agent.process(message.payload)
    
    def _on_execution(self, message: AgentMessage):
        """Handle execution results"""
        pass  # Monitoring agent already handles this
    
    def process_tick(self, features: np.ndarray) -> Dict:
        """Process a single tick through the agent system"""
        self.tick_count += 1
        
        results = {
            'tick': self.tick_count,
            'signal': None,
            'risk': None,
            'execution': None
        }
        
        # Signal generation
        signal_result = self.signal_agent.process(features)
        if signal_result:
            results['signal'] = signal_result.get('signal')
            
            # Risk processing
            risk_result = self.risk_agent.process(signal_result)
            results['risk'] = risk_result
        
        return results
    
    def start(self):
        """Start the agent system"""
        self.running = True
    
    def stop(self):
        """Stop the agent system"""
        self.running = False
    
    def get_status(self) -> Dict:
        """Get system status"""
        return {
            'running': self.running,
            'tick_count': self.tick_count,
            'agents': {
                'signal': self.signal_agent.state.value if self.signal_agent else None,
                'risk': self.risk_agent.state.value if self.risk_agent else None,
                'execution': self.execution_agent.state.value if self.execution_agent else None,
                'monitoring': self.monitoring_agent.state.value if self.monitoring_agent else None
            },
            'metrics': self.monitoring_agent.get_metrics()
        }


# Demo function
def demo_multi_agent():
    """Demonstrate multi-agent system"""
    print("=" * 60)
    print("HFT Multi-Agent System Demo")
    print("=" * 60)
    
    # Create components
    from ml.model import AISignalEngine, create_synthetic_training_data
    from core.risk import RiskEngine
    from execution.executor import ExecutionEngine
    from core.latency import LatencySimulator
    
    # Config
    agent_config = {
        'signal_update_interval': 10,
        'risk_check_interval': 50,
        'execution_interval': 100,
    }
    
    # Create AI engine
    ai_config = {
        'model_type': 'lstm',
        'input_features': 20,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'sequence_length': 50,
    }
    ai_engine = AISignalEngine(ai_config)
    
    # Train AI (quick demo)
    print("\n🤖 Training AI model...")
    X, y = create_synthetic_training_data(n_samples=200)
    ai_engine.train(X, y, epochs=10, batch_size=32)
    print("  Training complete!")
    
    # Create other components
    latency_sim = LatencySimulator({'network_latency_min': 50, 'network_latency_max': 500})
    risk_engine = RiskEngine({
        'max_position_size': 100,
        'max_daily_loss': 10000,
        'min_confidence': 0.5,
    })
    execution_engine = ExecutionEngine({}, latency_sim)
    
    # Create multi-agent system
    print("\n🚀 Initializing Multi-Agent System...")
    mas = MultiAgentSystem(agent_config)
    mas.initialize(ai_engine, risk_engine, execution_engine)
    
    # Process ticks
    print("\n📡 Processing ticks through agents...")
    print("-" * 50)
    
    mas.start()
    
    for i in range(60):
        # Generate random features
        features = np.random.randn(20).astype(np.float32)
        # Add some signal
        features[8] = 0.4 if i % 3 == 0 else -0.4
        
        result = mas.process_tick(features)
        
        if result['signal'] and i >= 50:
            sig = result['signal']
            direction_str = {1: 'BUY', 0: 'HOLD', -1: 'SELL'}[sig.direction]
            print(f"  Tick {i-49}: {direction_str:4s} | "
                  f"Conf: {sig.confidence:.2%} | "
                  f"Risk: {result['risk'].get('risk_level', 'N/A') if result['risk'] else 'N/A'}")
    
    mas.stop()
    
    # Get status
    print("\n📊 System Status:")
    print("-" * 50)
    
    status = mas.get_status()
    print(f"  Running: {status['running']}")
    print(f"  Total Ticks: {status['tick_count']}")
    
    print("\n  Agent States:")
    for agent, state in status['agents'].items():
        print(f"    {agent}: {state}")
    
    print("\n  Performance Metrics:")
    metrics = status['metrics']
    print(f"    Signals Generated: {metrics['signals_generated']}")
    print(f"    Orders Executed: {metrics['orders_executed']}")
    print(f"    Execution Rate: {metrics['execution_rate']:.2f}/sec")
    print(f"    Signal Rate: {metrics['signal_rate']:.2f}/sec")
    print(f"    Avg Latency: {metrics['avg_latency_us']:.2f} μs")
    print(f"    Elapsed Time: {metrics['elapsed_time_sec']:.2f}s")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_multi_agent()
