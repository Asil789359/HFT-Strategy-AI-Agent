"""
HFT Strategy AI Agent - AI Signal Engine
LSTM/Transformer models for short-term price prediction
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import time


@dataclass
class TradingSignal:
    """Trading signal from AI model"""
    direction: int  # -1: sell, 0: hold, 1: buy
    confidence: float  # 0-1
    probability_up: float
    probability_down: float
    probability_flat: float
    predicted_price_change: float
    expected_move_ticks: float
    timestamp: int
    model_version: str = "v1.0"


class LSTMModel(nn.Module):
    """LSTM model for price movement prediction"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        self.attention = nn.Linear(hidden_size * 2, 1)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3)  # 3 classes: down, flat, up
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Classification
        output = self.fc(context)
        return output


class TransformerModel(nn.Module):
    """Transformer model for microstructure pattern recognition"""
    
    def __init__(self, input_size: int, hidden_size: int = 128,
                 num_layers: int = 2, num_heads: int = 4, dropout: float = 0.2):
        super(TransformerModel, self).__init__()
        
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 3)
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        x = self.input_projection(x)
        
        # Add positional encoding (simple)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + positions * 0.01
        
        transformer_out = self.transformer(x)
        
        # Use last token representation
        output = self.fc(transformer_out[:, -1, :])
        return output


class AISignalEngine:
    """
    AI-driven signal generation engine
    
    Uses LSTM/Transformer to predict short-term price movement
    Outputs probability distributions and confidence scores
    """
    
    def __init__(self, config: Dict):
        self.model_type = config.get('model_type', 'lstm')
        self.input_features = config.get('input_features', 20)
        self.hidden_size = config.get('hidden_size', 128)
        self.num_layers = config.get('num_layers', 2)
        self.dropout = config.get('dropout', 0.2)
        self.sequence_length = config.get('sequence_length', 50)
        
        # Initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._create_model()
        self.model.to(self.device)
        
        # Training state
        self.is_trained = False
        self.training_history = []
        
        # Prediction buffers
        self.sequence_buffer = []
        self.max_buffer_size = self.sequence_length
        
        # Inference mode
        self.model.eval()
        
        # Statistics
        self.prediction_count = 0
        self.class_distribution = {'buy': 0, 'sell': 0, 'hold': 0}
    
    def _create_model(self):
        """Create the neural network model"""
        if self.model_type == 'transformer':
            return TransformerModel(
                input_size=self.input_features,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout
            )
        else:
            return LSTMModel(
                input_size=self.input_features,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout
            )
    
    def add_feature(self, feature_vector: np.ndarray):
        """Add feature vector to sequence buffer"""
        self.sequence_buffer.append(feature_vector)
        
        if len(self.sequence_buffer) > self.max_buffer_size:
            self.sequence_buffer.pop(0)
    
    def predict(self) -> Optional[TradingSignal]:
        """Generate trading signal from current sequence"""
        if len(self.sequence_buffer) < self.sequence_length:
            return None
        
        # Prepare input
        sequence = np.array(self.sequence_buffer[-self.sequence_length:])
        sequence = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(sequence)
            probabilities = torch.softmax(logits, dim=1)[0]
        
        # Extract predictions
        prob_down = probabilities[0].item()
        prob_flat = probabilities[1].item()
        prob_up = probabilities[2].item()
        
        # Determine direction
        if prob_up > prob_down and prob_up > prob_flat:
            direction = 1
            confidence = prob_up
        elif prob_down > prob_up and prob_down > prob_flat:
            direction = -1
            confidence = prob_down
        else:
            direction = 0
            confidence = prob_flat
        
        # Calculate expected price move (simplified)
        expected_move = (prob_up - prob_down) * 0.01  # 1% max move
        
        # Update statistics
        self.prediction_count += 1
        if direction == 1:
            self.class_distribution['buy'] += 1
        elif direction == -1:
            self.class_distribution['sell'] += 1
        else:
            self.class_distribution['hold'] += 1
        
        return TradingSignal(
            direction=direction,
            confidence=confidence,
            probability_up=prob_up,
            probability_down=prob_down,
            probability_flat=prob_flat,
            predicted_price_change=expected_move,
            expected_move_ticks=expected_move / 0.01,  # Convert to ticks
            timestamp=int(time.time() * 1e9),
            model_version=f"{self.model_type}_v1.0"
        )
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              epochs: int = 100, batch_size: int = 64,
              learning_rate: float = 0.001) -> Dict:
        """
        Train the model on historical data
        
        Args:
            X: Feature sequences (samples, sequence_length, features)
            y: Labels (samples,) - 0: down, 1: flat, 2: up
            
        Returns:
            Training history
        """
        self.model.train()
        
        # Prepare data
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)
        
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        
        history = {
            'loss': [],
            'accuracy': []
        }
        
        for epoch in range(epochs):
            epoch_loss = 0
            correct = 0
            total = 0
            
            for batch_X, batch_y in dataloader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
            
            avg_loss = epoch_loss / len(dataloader)
            accuracy = correct / total
            
            history['loss'].append(avg_loss)
            history['accuracy'].append(accuracy)
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}")
        
        self.training_history = history
        self.is_trained = True
        self.model.eval()
        
        return history
    
    def save_model(self, path: str):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_type': self.model_type,
            'config': {
                'input_features': self.input_features,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
            }
        }, path)
    
    def load_model(self, path: str):
        """Load model weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.is_trained = True
        self.model.eval()
    
    def get_stats(self) -> Dict:
        """Get model statistics"""
        total = sum(self.class_distribution.values())
        return {
            'prediction_count': self.prediction_count,
            'class_distribution': {
                k: v / total if total > 0 else 0 
                for k, v in self.class_distribution.items()
            },
            'is_trained': self.is_trained,
            'model_type': self.model_type,
            'device': str(self.device)
        }


class SignalGenerator:
    """
    Generates trading signals with hybrid ML + Rule-based approach
    """
    
    def __init__(self, ai_engine: AISignalEngine, config: Dict):
        self.ai_engine = ai_engine
        self.confidence_threshold = config.get('confidence_threshold', 0.6)
        self.min_confidence = config.get('min_confidence', 0.5)
        
        # Signal smoothing
        self.signal_history = []
        self.smoothing_window = 3
    
    def generate_signal(self, feature_vector: np.ndarray) -> Optional[TradingSignal]:
        """Generate signal from features"""
        # Add to AI engine
        self.ai_engine.add_feature(feature_vector)
        
        # Get AI prediction
        ai_signal = self.ai_engine.predict()
        
        if ai_signal is None:
            return None
        
        # Apply smoothing
        self.signal_history.append(ai_signal)
        if len(self.signal_history) > self.smoothing_window:
            self.signal_history.pop(0)
        
        # Smooth signal
        smoothed = self._smooth_signal()
        
        return smoothed
    
    def _smooth_signal(self) -> TradingSignal:
        """Apply smoothing to signals"""
        if not self.signal_history:
            return self.signal_history[-1]
        
        # Average probabilities
        avg_prob_up = np.mean([s.probability_up for s in self.signal_history])
        avg_prob_down = np.mean([s.probability_down for s in self.signal_history])
        avg_prob_flat = np.mean([s.probability_flat for s in self.signal_history])
        
        # Determine smoothed direction
        probs = [avg_prob_down, avg_prob_flat, avg_prob_up]
        direction = np.argmax(probs) - 1  # -1, 0, 1
        confidence = max(probs)
        
        # Create smoothed signal
        latest = self.signal_history[-1]
        
        return TradingSignal(
            direction=direction,
            confidence=confidence,
            probability_up=avg_prob_up,
            probability_down=avg_prob_down,
            probability_flat=avg_prob_flat,
            predicted_price_change=latest.predicted_price_change,
            expected_move_ticks=latest.expected_move_ticks,
            timestamp=latest.timestamp,
            model_version=latest.model_version
        )


def create_synthetic_training_data(n_samples: int = 1000, 
                                   seq_length: int = 50,
                                   n_features: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic training data for demonstration"""
    X = []
    y = []
    
    for _ in range(n_samples):
        # Generate random sequence
        seq = np.random.randn(seq_length, n_features).astype(np.float32)
        
        # Generate label based on features
        # Use imbalance as primary signal
        imbalance = seq[-1, 8]  # imbalance is at index 8
        
        if imbalance > 0.3:
            label = 2  # up
        elif imbalance < -0.3:
            label = 0  # down
        else:
            label = 1  # flat
        
        X.append(seq)
        y.append(label)
    
    return np.array(X), np.array(y)


# Demo function
def demo_ai_engine():
    """Demonstrate AI signal engine"""
    print("=" * 60)
    print("HFT AI Signal Engine Demo")
    print("=" * 60)
    
    config = {
        'model_type': 'lstm',
        'input_features': 20,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'sequence_length': 50,
    }
    
    # Create AI engine
    ai_engine = AISignalEngine(config)
    
    print(f"\n🤖 Model: {ai_engine.model_type.upper()}")
    print(f"   Device: {ai_engine.device}")
    print(f"   Parameters: {sum(p.numel() for p in ai_engine.model.parameters()):,}")
    
    # Generate synthetic data and train
    print("\n📊 Training on synthetic data...")
    X, y = create_synthetic_training_data(n_samples=500, seq_length=50)
    
    # Train
    history = ai_engine.train(X, y, epochs=20, batch_size=32)
    
    print(f"\n📈 Training Complete!")
    print(f"   Final Loss: {history['loss'][-1]:.4f}")
    print(f"   Final Accuracy: {history['accuracy'][-1]:.4f}")
    
    # Generate predictions
    print("\n🎯 Generating Signals:")
    print("-" * 40)
    
    # Simulate feature feed
    for i in range(60):
        features = np.random.randn(20).astype(np.float32)
        # Add some signal
        features[8] = 0.5 if i % 3 == 0 else -0.5
        
        ai_engine.add_feature(features)
        
        if i >= 50:
            signal = ai_engine.predict()
            if signal:
                direction_str = {1: 'BUY', 0: 'HOLD', -1: 'SELL'}[signal.direction]
                print(f"  Tick {i-49}: {direction_str:4s} | "
                      f"Conf: {signal.confidence:.2%} | "
                      f"P(up): {signal.probability_up:.2%} | "
                      f"P(down): {signal.probability_down:.2%}")
    
    # Stats
    print("\n📊 Model Statistics:")
    stats = ai_engine.get_stats()
    print(f"   Total Predictions: {stats['prediction_count']}")
    print(f"   Class Distribution:")
    for cls, pct in stats['class_distribution'].items():
        print(f"     {cls}: {pct:.1%}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    demo_ai_engine()
