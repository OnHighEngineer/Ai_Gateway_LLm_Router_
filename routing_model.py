"""
Embedding Neural Network Router for AI Gateway
================================================

Lightweight intent classifier using:
- Sentence Transformers (all-MiniLM-L6-v2) - ~22MB for embeddings
- Small Neural Network (~1MB) for classification

Total model size: ~25MB (much smaller than LLM-based routing)
Inference time: ~10-50ms

Similar to NVIDIA NeMo Agent Toolkit but optimized for lightweight deployment.
"""

import os
import json
import pickle
import time
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
from typing import Tuple, List, Dict, Any, Optional

import numpy as np

# Check if torch is available for neural network
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available, will use sklearn fallback")

# Check if sentence-transformers is available
try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    print("sentence-transformers not available, will use TF-IDF fallback")


class RouteDecision(Enum):
    FAST = "fast"
    CAPABLE = "capable"


@dataclass
class RoutingResult:
    """Result from the routing model"""
    decision: RouteDecision
    confidence: float
    reasoning: str
    features: Dict[str, float]
    complexity_score: float
    intent: Optional[str] = None


# =============================================================================
# Intent Configuration
# =============================================================================

INTENT_CONFIG = {
    "simple_factual": {"route": "fast", "label": 0},
    "simple_task": {"route": "fast", "label": 1},
    "chit_chat": {"route": "fast", "label": 2},
    "code_generation": {"route": "capable", "label": 3},
    "code_analysis": {"route": "capable", "label": 4},
    "complex_reasoning": {"route": "capable", "label": 5},
    "system_design": {"route": "capable", "label": 6},
    "explanation_detailed": {"route": "capable", "label": 7},
}

NUM_CLASSES = len(INTENT_CONFIG)
LABEL_TO_INTENT = {v["label"]: k for k, v in INTENT_CONFIG.items()}
INTENT_TO_ROUTE = {k: v["route"] for k, v in INTENT_CONFIG.items()}
INTENT_TO_LABEL = {k: v["label"] for k, v in INTENT_CONFIG.items()}

# Training data with intent labels
TRAINING_DATA = [
    # simple_factual (label 0) - Route to FAST
    ("What is the capital of France?", 0),
    ("Who wrote Romeo and Juliet?", 0),
    ("What year did World War 2 end?", 0),
    ("Define the word ephemeral", 0),
    ("What is the chemical symbol for gold?", 0),
    ("How many continents are there?", 0),
    ("What is the speed of light?", 0),
    ("Who invented the telephone?", 0),
    ("What is the largest planet?", 0),
    ("When was Einstein born?", 0),
    ("What is the boiling point of water?", 0),
    ("Who painted the Mona Lisa?", 0),
    ("What is the square root of 144?", 0),
    ("What language is spoken in Brazil?", 0),
    ("How many legs does a spider have?", 0),
    ("What is the atomic number of carbon?", 0),
    ("Who is the CEO of Tesla?", 0),
    ("What is the currency of Japan?", 0),

    # simple_task (label 1) - Route to FAST
    ("List the primary colors", 1),
    ("Name three fruits", 1),
    ("Convert 100 celsius to fahrenheit", 1),
    ("Translate hello to Spanish", 1),
    ("What is 25 multiplied by 4?", 1),
    ("Count from 1 to 10", 1),
    ("List the days of the week", 1),
    ("Name the months of the year", 1),
    ("What is 15 plus 27?", 1),
    ("Spell the word necessary", 1),
    ("Convert 5 miles to kilometers", 1),
    ("List the vowels in English", 1),

    # chit_chat (label 2) - Route to FAST
    ("Hello, how are you?", 2),
    ("Hey there!", 2),
    ("Good morning!", 2),
    ("Thanks for your help", 2),
    ("Nice to meet you", 2),
    ("What's up?", 2),
    ("How's it going?", 2),
    ("Have a great day!", 2),
    ("Goodbye!", 2),
    ("Tell me a joke", 2),
    ("Hi!", 2),
    ("Thank you so much", 2),

    # code_generation (label 3) - Route to CAPABLE
    ("Write a Python function to sort a list", 3),
    ("Implement a binary search tree", 3),
    ("Create a REST API endpoint in FastAPI", 3),
    ("Write a function to find prime numbers", 3),
    ("Implement a linked list in Python", 3),
    ("Create a class for handling user authentication", 3),
    ("Write code to parse JSON data", 3),
    ("Implement the quicksort algorithm", 3),
    ("Create a database connection class", 3),
    ("Write a script to process CSV files", 3),
    ("Implement a rate limiter using token bucket algorithm", 3),
    ("Create a function to validate email addresses", 3),
    ("Write a Python decorator for caching", 3),
    ("Implement a simple web scraper", 3),
    ("Create a CLI tool using argparse", 3),
    ("Write a function that implements binary search with insert delete and search operations", 3),
    ("Build a neural network from scratch", 3),
    ("Create an async task queue", 3),

    # code_analysis (label 4) - Route to CAPABLE
    ("Debug this code and find the error", 4),
    ("Analyze this code for security vulnerabilities", 4),
    ("Review this function and suggest improvements", 4),
    ("Find the bug in this Python script", 4),
    ("Explain what this code does", 4),
    ("Fix the memory leak in this code", 4),
    ("Why is this code throwing an error?", 4),
    ("Optimize this function for better performance", 4),
    ("Check this code for SQL injection vulnerabilities", 4),
    ("What's wrong with this recursive function?", 4),
    ("Debug this React component that causes infinite loop", 4),
    ("Analyze the time complexity of this algorithm", 4),

    # complex_reasoning (label 5) - Route to CAPABLE
    ("Compare microservices vs monolithic architecture", 5),
    ("Analyze the trade-offs between SQL and NoSQL databases", 5),
    ("What are the pros and cons of using Kubernetes?", 5),
    ("Evaluate different caching strategies for web applications", 5),
    ("Compare React vs Vue for frontend development", 5),
    ("Discuss the implications of eventual consistency", 5),
    ("Analyze the benefits and drawbacks of serverless", 5),
    ("Compare synchronous vs asynchronous programming", 5),
    ("What are the trade-offs of using GraphQL vs REST?", 5),
    ("Evaluate different approaches to state management", 5),
    ("Compare and contrast microservices and monolithic patterns", 5),
    ("Analyze the architectural implications of this design", 5),

    # system_design (label 6) - Route to CAPABLE
    ("Design a database schema for an e-commerce platform", 6),
    ("Architect a notification system for 1 million users", 6),
    ("Design a URL shortener service", 6),
    ("Create an architecture for a real-time chat application", 6),
    ("Design a scalable file storage system", 6),
    ("Architect a recommendation engine", 6),
    ("Design a distributed cache system", 6),
    ("Create a system design for a social media feed", 6),
    ("Design a rate limiting service", 6),
    ("Architect a video streaming platform", 6),
    ("Design the architecture for a notification service handling millions of users", 6),
    ("Create a system design for high-availability database", 6),

    # explanation_detailed (label 7) - Route to CAPABLE
    ("Explain step by step how OAuth 2.0 works", 7),
    ("Walk me through the process of DNS resolution", 7),
    ("Explain how garbage collection works in Java", 7),
    ("Describe in detail how HTTPS encryption works", 7),
    ("Explain the process of database indexing step by step", 7),
    ("Walk through how a browser renders a webpage", 7),
    ("Explain the TCP three-way handshake in detail", 7),
    ("Describe how consensus algorithms work in distributed systems", 7),
    ("Explain the internals of how Git works", 7),
    ("Walk me through the compilation process of a C program", 7),
    ("Explain step by step how OAuth authorization code flow works", 7),
    ("Describe in detail how neural network backpropagation works", 7),
]


# =============================================================================
# Neural Network Router (PyTorch)
# =============================================================================

if TORCH_AVAILABLE:
    class RouterNetwork(nn.Module):
        """
        Small neural network for intent classification.

        Architecture:
        - Input: 384-dim sentence embedding (MiniLM) or custom
        - Hidden: 128 -> 64 with ReLU + Dropout
        - Output: 8 classes (intents)

        Total parameters: ~60K (~250KB)
        """
        def __init__(self, input_dim: int = 384, num_classes: int = NUM_CLASSES):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes)
            )

        def forward(self, x):
            return self.network(x)

        def predict_proba(self, x):
            """Get softmax probabilities."""
            with torch.no_grad():
                logits = self.forward(x)
                return torch.softmax(logits, dim=-1)


# =============================================================================
# Embedding-based Router
# =============================================================================

class EmbeddingRouter:
    """
    Lightweight embedding + neural network router.

    Uses:
    - Sentence Transformers (all-MiniLM-L6-v2) - 22MB
    - Small neural network classifier - ~250KB

    Total: ~25MB, inference: ~10-50ms
    """

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384

    def __init__(self, model_path: str = None, device: str = None):
        self.model_path = Path(model_path) if model_path else Path(__file__).parent / "router_nn.pth"
        self.device = device or ("cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu")

        self.embedding_model = None
        self.router_network = None
        self.is_loaded = False

    def _load_embedding_model(self):
        """Load the sentence transformer model."""
        if not SBERT_AVAILABLE:
            raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")

        print(f"Loading embedding model: {self.MODEL_NAME}")
        self.embedding_model = SentenceTransformer(self.MODEL_NAME)
        print(f"Embedding model loaded (dim={self.EMBEDDING_DIM})")

    def _load_router_network(self) -> bool:
        """Load the trained neural network. Returns True if successful."""
        if not TORCH_AVAILABLE:
            return False

        if not self.model_path.exists():
            return False

        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            input_dim = checkpoint.get('input_dim', self.EMBEDDING_DIM)
            num_classes = checkpoint.get('num_classes', NUM_CLASSES)

            self.router_network = RouterNetwork(input_dim, num_classes)
            self.router_network.load_state_dict(checkpoint['model_state_dict'])
            self.router_network.to(self.device)
            self.router_network.eval()

            print(f"Router network loaded from {self.model_path}")
            return True
        except Exception as e:
            print(f"Failed to load router network: {e}")
            return False

    def load(self):
        """Load both embedding model and router network."""
        self._load_embedding_model()

        if not self._load_router_network():
            print("Training new router network...")
            self.train(TRAINING_DATA)
            self.save()

        self.is_loaded = True

    def encode(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for texts."""
        if self.embedding_model is None:
            self._load_embedding_model()

        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        return embeddings

    def train(self, training_data: List[Tuple[str, int]], epochs: int = 50, lr: float = 0.001):
        """Train the router network on labeled data."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for training")

        print(f"Training router on {len(training_data)} examples...")

        # Generate embeddings
        texts = [item[0] for item in training_data]
        labels = [item[1] for item in training_data]

        embeddings = self.encode(texts)

        # Create tensors
        X = torch.FloatTensor(embeddings).to(self.device)
        y = torch.LongTensor(labels).to(self.device)

        # Initialize network
        self.router_network = RouterNetwork(self.EMBEDDING_DIM, NUM_CLASSES)
        self.router_network.to(self.device)

        # Training
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.router_network.parameters(), lr=lr)

        self.router_network.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.router_network(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                _, predicted = torch.max(outputs, 1)
                accuracy = (predicted == y).float().mean()
                print(f"  Epoch {epoch+1}/{epochs}: loss={loss.item():.4f}, acc={accuracy.item():.4f}")

        self.router_network.eval()
        print("Training complete!")

    def save(self):
        """Save the trained router network."""
        if self.router_network is None:
            raise ValueError("No router network to save")

        checkpoint = {
            'model_state_dict': self.router_network.state_dict(),
            'input_dim': self.EMBEDDING_DIM,
            'num_classes': NUM_CLASSES,
            'model_names': list(INTENT_CONFIG.keys()),
        }

        torch.save(checkpoint, self.model_path)
        print(f"Router saved to {self.model_path}")

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict intent for a text.

        Returns: (intent_name, confidence, all_probabilities)
        """
        if not self.is_loaded:
            self.load()

        # Generate embedding
        embedding = self.encode([text])
        X = torch.FloatTensor(embedding).to(self.device)

        # Get predictions
        with torch.no_grad():
            proba = self.router_network.predict_proba(X)
            proba = proba.cpu().numpy()[0]

        # Get best intent
        best_idx = int(np.argmax(proba))
        best_intent = LABEL_TO_INTENT[best_idx]
        confidence = float(proba[best_idx])

        # All probabilities
        all_proba = {LABEL_TO_INTENT[i]: float(proba[i]) for i in range(NUM_CLASSES)}

        return best_intent, confidence, all_proba

    def route(self, text: str) -> Tuple[str, str, float]:
        """
        Route a text to Fast or Capable model.

        Returns: (route_decision, intent, confidence)
        """
        intent, confidence, _ = self.predict(text)
        route = INTENT_TO_ROUTE[intent]
        return route, intent, confidence


# =============================================================================
# TF-IDF Fallback (when sentence-transformers unavailable)
# =============================================================================

class TFIDFRouter:
    """Fallback TF-IDF based router when sentence-transformers unavailable."""

    def __init__(self, model_path: str = None):
        self.model_path = Path(model_path) if model_path else Path(__file__).parent / "router_tfidf.pkl"
        self.vectorizer = None
        self.classifier = None
        self.is_loaded = False

    def load(self):
        """Load or train the TF-IDF classifier."""
        if self.model_path.exists():
            try:
                with open(self.model_path, 'rb') as f:
                    data = pickle.load(f)
                self.vectorizer = data['vectorizer']
                self.classifier = data['classifier']
                self.is_loaded = True
                print(f"TF-IDF router loaded from {self.model_path}")
                return
            except Exception as e:
                print(f"Failed to load TF-IDF router: {e}")

        # Train new model
        self.train(TRAINING_DATA)
        self.save()
        self.is_loaded = True

    def train(self, training_data: List[Tuple[str, int]]):
        """Train TF-IDF + Logistic Regression classifier."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        texts = [item[0] for item in training_data]
        labels = [item[1] for item in training_data]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        X = self.vectorizer.fit_transform(texts)

        self.classifier = LogisticRegression(max_iter=1000, multi_class='multinomial')
        self.classifier.fit(X, labels)

        print(f"TF-IDF router trained on {len(texts)} examples")

    def save(self):
        """Save the trained model."""
        with open(self.model_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'classifier': self.classifier
            }, f)
        print(f"TF-IDF router saved to {self.model_path}")

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """Predict intent."""
        if not self.is_loaded:
            self.load()

        X = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(X)[0]

        best_idx = int(np.argmax(proba))
        best_intent = LABEL_TO_INTENT[best_idx]
        confidence = float(proba[best_idx])

        all_proba = {LABEL_TO_INTENT[i]: float(proba[i]) for i in range(len(proba))}

        return best_intent, confidence, all_proba

    def route(self, text: str) -> Tuple[str, str, float]:
        """Route a text."""
        intent, confidence, _ = self.predict(text)
        route = INTENT_TO_ROUTE[intent]
        return route, intent, confidence


# =============================================================================
# Main Routing Model (Auto-selects best available backend)
# =============================================================================

class RoutingModel:
    """
    Main routing model that auto-selects the best available backend:
    1. EmbeddingRouter (sentence-transformers + neural network) - preferred
    2. TFIDFRouter (sklearn) - fallback
    """

    def __init__(self, model_path: str = None, use_embeddings: bool = True):
        self.use_embeddings = use_embeddings and SBERT_AVAILABLE and TORCH_AVAILABLE

        if self.use_embeddings:
            nn_path = Path(model_path) if model_path else Path(__file__).parent / "router_nn.pth"
            self.router = EmbeddingRouter(str(nn_path))
            print("Using Embedding + Neural Network router (~25MB)")
        else:
            tfidf_path = Path(model_path) if model_path else Path(__file__).parent / "router_tfidf.pkl"
            self.router = TFIDFRouter(str(tfidf_path))
            print("Using TF-IDF + Logistic Regression router (~1MB)")

        self.router.load()

    def route(self, prompt: str) -> RoutingResult:
        """Route a prompt to Fast or Capable model."""
        start_time = time.time()

        route, intent, confidence = self.router.route(prompt)

        latency_ms = (time.time() - start_time) * 1000

        decision = RouteDecision.CAPABLE if route == "capable" else RouteDecision.FAST
        complexity_score = 1.0 if route == "capable" else 0.0

        model_name = "Capable" if decision == RouteDecision.CAPABLE else "Fast"
        method = "embedding+NN" if self.use_embeddings else "TF-IDF"
        reasoning = f"Routed to {model_name} model. Intent: {intent} ({method}, conf: {confidence:.2f}, {latency_ms:.1f}ms)"

        return RoutingResult(
            decision=decision,
            confidence=round(confidence, 3),
            reasoning=reasoning,
            features={},
            complexity_score=complexity_score,
            intent=intent
        )

    async def route_async(self, prompt: str) -> RoutingResult:
        """Async version (same as sync for lightweight model)."""
        return self.route(prompt)


def create_routing_model(use_llm: bool = False, threshold: float = None) -> RoutingModel:
    """Factory function for compatibility."""
    return RoutingModel(use_embeddings=True)


# =============================================================================
# Training Script
# =============================================================================

def train_router(use_custom_data: str = None):
    """
    Train the routing model.

    Args:
        use_custom_data: Path to custom training data JSON file
    """
    print("=" * 60)
    print("TRAINING EMBEDDING NEURAL NETWORK ROUTER")
    print("=" * 60)

    # Load training data
    if use_custom_data and Path(use_custom_data).exists():
        with open(use_custom_data) as f:
            custom_data = json.load(f)
        training_data = [(item['prompt'], INTENT_TO_LABEL[item['intent']])
                        for item in custom_data]
        print(f"Loaded {len(training_data)} examples from {use_custom_data}")
    else:
        training_data = TRAINING_DATA
        print(f"Using built-in training data ({len(training_data)} examples)")

    # Train
    if SBERT_AVAILABLE and TORCH_AVAILABLE:
        router = EmbeddingRouter()
        router._load_embedding_model()
        router.train(training_data, epochs=100)
        router.save()
        print(f"\nModel saved to: {router.model_path}")
        print(f"Model size: {router.model_path.stat().st_size / 1024:.1f} KB")
    else:
        router = TFIDFRouter()
        router.train(training_data)
        router.save()
        print(f"\nModel saved to: {router.model_path}")

    # Test
    print("\nTesting trained model:")
    test_prompts = [
        "What is the capital of France?",
        "Write a Python function to sort a list",
        "Compare microservices vs monolithic",
        "Hello, how are you?",
        "Debug this code and find the error",
        "Design a database schema for e-commerce"
    ]

    for prompt in test_prompts:
        route, intent, conf = router.route(prompt)
        print(f"  '{prompt[:40]}...' -> {route} ({intent}, {conf:.2f})")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "train":
        custom_data = sys.argv[2] if len(sys.argv) > 2 else None
        train_router(custom_data)
    else:
        # Quick test
        model = create_routing_model()

        test_prompts = [
            "What is the capital of France?",
            "Write a Python function to implement binary search",
            "Compare microservices vs monolithic architectures",
            "Hello!",
            "Debug this code",
            "Design a database schema for e-commerce"
        ]

        print("\n" + "=" * 60)
        print("EMBEDDING NEURAL NETWORK ROUTER TEST")
        print("=" * 60)

        for prompt in test_prompts:
            result = model.route(prompt)
            print(f"\n'{prompt[:45]}...'")
            print(f"  -> Route: {result.decision.value}, Intent: {result.intent}")
            print(f"  -> {result.reasoning}")
