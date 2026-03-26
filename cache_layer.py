"""
Cache Layer for AI Gateway
===========================

This module implements a similarity-based caching system that stores
prompt-response pairs and returns cached responses for similar prompts.

Similarity Method: TF-IDF + Cosine Similarity (lightweight, no ML model required)
Fallback: Exact match hash for instant lookup
"""

import hashlib
import re
import math
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
from datetime import datetime
from collections import Counter


@dataclass
class CacheEntry:
    """A cached prompt-response pair"""
    prompt: str
    response: str
    model_used: str
    routing_reason: str
    timestamp: datetime
    tokens_used: int
    access_count: int = 0
    prompt_hash: str = ""
    tfidf_vector: Dict[str, float] = field(default_factory=dict)


@dataclass
class CacheResult:
    """Result from cache lookup"""
    hit: bool
    response: Optional[str] = None
    model_used: Optional[str] = None
    routing_reason: Optional[str] = None
    similarity_score: Optional[float] = None
    cached_prompt: Optional[str] = None


class SimilarityCache:
    """
    Similarity-based cache for LLM responses.

    Uses TF-IDF vectorization and cosine similarity for fuzzy matching.
    Falls back to exact hash matching for instant hits.

    Parameters:
        similarity_threshold: Minimum cosine similarity for cache hit (0.0-1.0)
        max_entries: Maximum cache entries before eviction
    """

    def __init__(self, similarity_threshold: float = 0.92, max_entries: int = 1000):
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self.cache: Dict[str, CacheEntry] = {}  # hash -> entry
        self.document_frequencies: Counter = Counter()
        self.total_documents = 0

    def _preprocess(self, text: str) -> List[str]:
        """Tokenize and normalize text for similarity comparison."""
        # Lowercase and remove punctuation
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        # Split and filter
        tokens = [t.strip() for t in text.split() if len(t.strip()) > 1]
        return tokens

    def _compute_hash(self, prompt: str) -> str:
        """Compute SHA256 hash of normalized prompt."""
        normalized = ' '.join(self._preprocess(prompt))
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def _compute_tfidf(self, tokens: List[str]) -> Dict[str, float]:
        """Compute TF-IDF vector for a token list."""
        if not tokens:
            return {}

        # Term frequency
        tf = Counter(tokens)
        max_tf = max(tf.values()) if tf else 1

        # TF-IDF with smoothing
        tfidf = {}
        for term, count in tf.items():
            tf_normalized = 0.5 + 0.5 * (count / max_tf)
            df = self.document_frequencies.get(term, 0)
            idf = math.log((self.total_documents + 1) / (df + 1)) + 1
            tfidf[term] = tf_normalized * idf

        return tfidf

    def _cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """Compute cosine similarity between two TF-IDF vectors."""
        if not vec1 or not vec2:
            return 0.0

        # Get common terms
        common_terms = set(vec1.keys()) & set(vec2.keys())
        if not common_terms:
            return 0.0

        # Dot product
        dot_product = sum(vec1[t] * vec2[t] for t in common_terms)

        # Magnitudes
        mag1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        mag2 = math.sqrt(sum(v ** 2 for v in vec2.values()))

        if mag1 == 0 or mag2 == 0:
            return 0.0

        return dot_product / (mag1 * mag2)

    def get(self, prompt: str) -> CacheResult:
        """
        Look up a prompt in the cache.

        First tries exact hash match, then similarity-based search.

        Returns:
            CacheResult with hit=True if found, else hit=False
        """
        # Try exact match first
        prompt_hash = self._compute_hash(prompt)
        if prompt_hash in self.cache:
            entry = self.cache[prompt_hash]
            entry.access_count += 1
            return CacheResult(
                hit=True,
                response=entry.response,
                model_used=entry.model_used,
                routing_reason=f"[CACHE HIT - exact] {entry.routing_reason}",
                similarity_score=1.0,
                cached_prompt=entry.prompt
            )

        # Similarity search
        tokens = self._preprocess(prompt)
        query_tfidf = self._compute_tfidf(tokens)

        best_match: Optional[CacheEntry] = None
        best_similarity = 0.0

        for entry in self.cache.values():
            similarity = self._cosine_similarity(query_tfidf, entry.tfidf_vector)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry

        # Check threshold
        if best_match and best_similarity >= self.similarity_threshold:
            best_match.access_count += 1
            return CacheResult(
                hit=True,
                response=best_match.response,
                model_used=best_match.model_used,
                routing_reason=f"[CACHE HIT - similarity: {best_similarity:.3f}] {best_match.routing_reason}",
                similarity_score=best_similarity,
                cached_prompt=best_match.prompt
            )

        return CacheResult(
            hit=False,
            similarity_score=best_similarity if best_match else None
        )

    def put(self, prompt: str, response: str, model_used: str,
            routing_reason: str, tokens_used: int) -> None:
        """
        Store a prompt-response pair in the cache.

        Evicts least-recently-used entries if cache is full.
        """
        # Evict if necessary
        if len(self.cache) >= self.max_entries:
            self._evict()

        # Compute vectors
        prompt_hash = self._compute_hash(prompt)
        tokens = self._preprocess(prompt)

        # Update document frequencies
        for token in set(tokens):
            self.document_frequencies[token] += 1
        self.total_documents += 1

        # Compute TF-IDF
        tfidf_vector = self._compute_tfidf(tokens)

        # Store entry
        self.cache[prompt_hash] = CacheEntry(
            prompt=prompt,
            response=response,
            model_used=model_used,
            routing_reason=routing_reason,
            timestamp=datetime.now(),
            tokens_used=tokens_used,
            prompt_hash=prompt_hash,
            tfidf_vector=tfidf_vector
        )

    def _evict(self) -> None:
        """Evict least-recently-used entries (by access count, then timestamp)."""
        if not self.cache:
            return

        # Find entry with lowest access count, then oldest timestamp
        min_entry_hash = min(
            self.cache.keys(),
            key=lambda h: (self.cache[h].access_count, self.cache[h].timestamp)
        )

        # Remove from document frequencies
        tokens = self._preprocess(self.cache[min_entry_hash].prompt)
        for token in set(tokens):
            self.document_frequencies[token] = max(0, self.document_frequencies[token] - 1)
        self.total_documents = max(0, self.total_documents - 1)

        del self.cache[min_entry_hash]

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        if not self.cache:
            return {
                "entries": 0,
                "total_accesses": 0,
                "avg_access_count": 0,
                "threshold": self.similarity_threshold
            }

        total_accesses = sum(e.access_count for e in self.cache.values())
        return {
            "entries": len(self.cache),
            "total_accesses": total_accesses,
            "avg_access_count": total_accesses / len(self.cache),
            "threshold": self.similarity_threshold,
            "max_entries": self.max_entries
        }

    def clear(self) -> None:
        """Clear all cache entries."""
        self.cache.clear()
        self.document_frequencies.clear()
        self.total_documents = 0


# Global cache instance
_cache_instance: Optional[SimilarityCache] = None


def get_cache(similarity_threshold: float = 0.92) -> SimilarityCache:
    """Get or create the global cache instance."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SimilarityCache(similarity_threshold=similarity_threshold)
    return _cache_instance


def reset_cache() -> None:
    """Reset the global cache instance."""
    global _cache_instance
    _cache_instance = None


if __name__ == "__main__":
    # Quick test
    cache = SimilarityCache(similarity_threshold=0.85)

    # Store a response
    cache.put(
        prompt="What is the capital of France?",
        response="The capital of France is Paris.",
        model_used="fast",
        routing_reason="Simple factual query",
        tokens_used=25
    )

    # Test exact match
    result = cache.get("What is the capital of France?")
    print(f"Exact match: {result.hit}, Similarity: {result.similarity_score}")

    # Test similar query
    result = cache.get("What's the capital city of France?")
    print(f"Similar match: {result.hit}, Similarity: {result.similarity_score}")

    # Test different query
    result = cache.get("Explain quantum computing in detail")
    print(f"Different query: {result.hit}, Similarity: {result.similarity_score}")
