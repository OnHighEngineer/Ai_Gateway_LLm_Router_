"""
AI Gateway Server
=================

A smart AI gateway that routes prompts to the appropriate LLM based on
intent classification. Uses an intent-based routing model (similar to
NVIDIA NeMo Agent Toolkit) to decide between a Fast model (simple tasks)
and a Capable model (complex tasks).

Routing Approach: Intent-Based Routing
- Classifies user prompts into intent categories
- Maps intents to appropriate models
- No training required, works out-of-the-box

Endpoints:
    POST /chat - Send a prompt and receive a routed response
    POST /route - Get routing decision only (OpenAI-compatible)
    GET /health - Health check
    GET /stats - Gateway statistics
    GET /logs - Request logs (JSON)
"""

import os
import time
import json
import uuid
from datetime import datetime
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import tiktoken
from dotenv import load_dotenv

# Local imports
from routing_model import create_routing_model, RouteDecision, RoutingResult
from cache_layer import get_cache, SimilarityCache, CacheResult

# Load environment variables
load_dotenv()

# ============================================================================
# Configuration
# ============================================================================

# Model configurations
FAST_MODEL = {
    "provider": "groq",
    "model": "llama-3.1-8b-instant",
    "label": "Fast Model (Groq Llama 3.1 8B)",
    "cost_per_1k_input": 0.00005,   # Estimated for free tier
    "cost_per_1k_output": 0.00008
}

CAPABLE_MODEL = {
    "provider": "google",
    "model": "gemini-flash-latest",
    "label": "Capable Model (Gemini Flash Latest)",
    "cost_per_1k_input": 0.000075,
    "cost_per_1k_output": 0.0003
}

# Cache configuration
CACHE_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.92"))

# Routing configuration
# The router uses a lightweight TF-IDF + Logistic Regression model (~1MB)
# No external API calls needed for routing decisions

# ============================================================================
# Request/Response Models
# ============================================================================

class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=10000)
    force_model: Optional[str] = Field(None, description="Force routing to 'fast' or 'capable'")


class ChatResponse(BaseModel):
    response: str
    model_used: str
    model_label: str
    routing_reason: str
    latency_ms: float
    tokens_input: int
    tokens_output: int
    cache_hit: bool
    complexity_score: float
    confidence: float = 0.0
    intent: Optional[str] = None
    timestamp: str


class RouteResponse(BaseModel):
    """OpenAI-compatible routing response (similar to NVIDIA NeMo)"""
    id: str
    model: str
    choices: List[dict]


class LogEntry(BaseModel):
    id: int
    timestamp: str
    prompt_snippet: str
    model_used: str
    routing_reason: str
    latency_ms: float
    cache_hit: bool
    tokens_total: int


# ============================================================================
# Global State
# ============================================================================

request_logs: List[dict] = []
log_counter = 0

# Cost tracking (using tiktoken for accurate token counts)
cost_tracker = {
    "fast_input_tokens": 0,
    "fast_output_tokens": 0,
    "capable_input_tokens": 0,
    "capable_output_tokens": 0,
}


# ============================================================================
# LLM Client
# ============================================================================

async def call_llm(prompt: str, model_config: dict) -> tuple[str, int, int]:
    """
    Call the LLM and return (response, input_tokens, output_tokens).

    Uses litellm for unified interface across providers.
    """
    import litellm

    provider = model_config["provider"]
    model = model_config["model"]

    # Configure the model string for litellm
    if provider == "groq":
        model_string = f"groq/{model}"
        litellm.api_key = os.getenv("GROQ_API_KEY")
    elif provider == "google":
        model_string = f"gemini/{model}"
        # Gemini uses GOOGLE_API_KEY or GEMINI_API_KEY
    elif provider == "openrouter":
        model_string = f"openrouter/{model}"
    else:
        model_string = model

    try:
        response = await litellm.acompletion(
            model=model_string,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024
        )

        content = response.choices[0].message.content
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        return content, input_tokens, output_tokens

    except Exception as e:
        # Fallback: return error message
        raise HTTPException(status_code=502, detail=f"LLM call failed: {str(e)}")


def estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken."""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: rough estimate
        return len(text.split()) * 1.3


# ============================================================================
# FastAPI App
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    print("=" * 60)
    print("AI Gateway Starting...")
    print(f"Fast Model: {FAST_MODEL['label']}")
    print(f"Capable Model: {CAPABLE_MODEL['label']}")
    print(f"Router: Lightweight ML (TF-IDF + LogReg, ~1MB)")
    print(f"Cache Threshold: {CACHE_THRESHOLD}")
    print("=" * 60)
    yield
    # Shutdown
    print("AI Gateway Shutting Down...")


app = FastAPI(
    title="AI Gateway",
    description="Smart LLM router that balances cost, speed, and quality",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
routing_model = create_routing_model()
cache = get_cache(similarity_threshold=CACHE_THRESHOLD)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "AI Gateway",
        "version": "1.0.0",
        "routing_method": "Intent-Based Routing",
        "endpoints": {
            "chat": "POST /chat - Send prompt, get routed response",
            "route": "POST /route - Get routing decision only (OpenAI-compatible)",
            "health": "GET /health",
            "stats": "GET /stats",
            "logs": "GET /logs"
        },
        "models": {
            "fast": FAST_MODEL["label"],
            "capable": CAPABLE_MODEL["label"]
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "fast_model": FAST_MODEL["label"],
        "capable_model": CAPABLE_MODEL["label"],
        "cache_entries": len(cache.cache),
        "total_requests": len(request_logs)
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.

    Routes the prompt to either the Fast or Capable model based on
    complexity analysis. Returns cached response if available.
    """
    global log_counter

    start_time = time.time()
    prompt = request.prompt.strip()

    # Step 1: Check cache
    cache_result = cache.get(prompt)

    if cache_result.hit:
        # Return cached response
        latency_ms = (time.time() - start_time) * 1000

        log_counter += 1
        log_entry = {
            "id": log_counter,
            "timestamp": datetime.now().isoformat(),
            "prompt_snippet": prompt[:100],
            "model_used": cache_result.model_used,
            "routing_reason": cache_result.routing_reason,
            "latency_ms": round(latency_ms, 2),
            "cache_hit": True,
            "tokens_total": 0
        }
        request_logs.append(log_entry)

        return ChatResponse(
            response=cache_result.response,
            model_used=cache_result.model_used,
            model_label="[CACHED]",
            routing_reason=cache_result.routing_reason,
            latency_ms=round(latency_ms, 2),
            tokens_input=0,
            tokens_output=0,
            cache_hit=True,
            complexity_score=0.0,
            confidence=0.0,
            intent=None,
            timestamp=datetime.now().isoformat()
        )

    # Step 2: Route the prompt
    if request.force_model:
        # Force specific model
        if request.force_model.lower() == "fast":
            decision = RouteDecision.FAST
            routing_reason = "Forced to Fast model by request"
            complexity_score = 0.0
        else:
            decision = RouteDecision.CAPABLE
            routing_reason = "Forced to Capable model by request"
            complexity_score = 1.0
        confidence = 1.0
    else:
        # Use routing model
        routing_result = routing_model.route(prompt)
        decision = routing_result.decision
        routing_reason = routing_result.reasoning
        complexity_score = routing_result.complexity_score
        confidence = routing_result.confidence

    # Step 3: Select model config
    if decision == RouteDecision.FAST:
        model_config = FAST_MODEL
        model_used = "fast"
    else:
        model_config = CAPABLE_MODEL
        model_used = "capable"

    # Step 4: Call LLM
    try:
        response_text, tokens_in, tokens_out = await call_llm(prompt, model_config)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

    latency_ms = (time.time() - start_time) * 1000

    # Track costs
    if model_used == "fast":
        cost_tracker["fast_input_tokens"] += tokens_in
        cost_tracker["fast_output_tokens"] += tokens_out
    else:
        cost_tracker["capable_input_tokens"] += tokens_in
        cost_tracker["capable_output_tokens"] += tokens_out

    # Step 5: Cache the response
    cache.put(
        prompt=prompt,
        response=response_text,
        model_used=model_used,
        routing_reason=routing_reason,
        tokens_used=tokens_in + tokens_out
    )

    # Step 6: Log the request
    log_counter += 1
    log_entry = {
        "id": log_counter,
        "timestamp": datetime.now().isoformat(),
        "prompt_snippet": prompt[:100],
        "model_used": model_used,
        "routing_reason": routing_reason,
        "latency_ms": round(latency_ms, 2),
        "cache_hit": False,
        "tokens_total": tokens_in + tokens_out
    }
    request_logs.append(log_entry)

    return ChatResponse(
        response=response_text,
        model_used=model_used,
        model_label=model_config["label"],
        routing_reason=routing_reason,
        latency_ms=round(latency_ms, 2),
        tokens_input=tokens_in,
        tokens_output=tokens_out,
        cache_hit=False,
        complexity_score=complexity_score,
        confidence=confidence,
        intent=routing_result.intent if not request.force_model else None,
        timestamp=datetime.now().isoformat()
    )


@app.post("/route", response_model=RouteResponse)
async def route_only(request: ChatRequest):
    """
    Get routing decision only (OpenAI-compatible format).

    Similar to NVIDIA NeMo Agent Toolkit's routing endpoint.
    Returns the recommended model name without calling the LLM.
    """
    prompt = request.prompt.strip()

    # Route the prompt
    routing_result = routing_model.route(prompt)

    # Map to model name
    if routing_result.decision == RouteDecision.FAST:
        model_name = f"groq/{FAST_MODEL['model']}"
    else:
        model_name = f"google/{CAPABLE_MODEL['model']}"

    return RouteResponse(
        id=f"route-{uuid.uuid4().hex[:8]}",
        model="intent_router",
        choices=[{
            "message": {
                "content": model_name,
                "role": "assistant"
            },
            "intent": routing_result.intent,
            "confidence": routing_result.confidence,
            "reasoning": routing_result.reasoning
        }]
    )


@app.get("/stats")
async def stats():
    """Get gateway statistics with cost analysis."""
    total_requests = len(request_logs)
    cache_hits = sum(1 for log in request_logs if log["cache_hit"])
    fast_routes = sum(1 for log in request_logs if log["model_used"] == "fast" and not log["cache_hit"])
    capable_routes = sum(1 for log in request_logs if log["model_used"] == "capable" and not log["cache_hit"])

    total_tokens = sum(log["tokens_total"] for log in request_logs)
    total_latency = sum(log["latency_ms"] for log in request_logs)

    # Cost calculation using tiktoken counts
    fast_cost = (
        (cost_tracker["fast_input_tokens"] / 1000) * FAST_MODEL["cost_per_1k_input"] +
        (cost_tracker["fast_output_tokens"] / 1000) * FAST_MODEL["cost_per_1k_output"]
    )
    capable_cost = (
        (cost_tracker["capable_input_tokens"] / 1000) * CAPABLE_MODEL["cost_per_1k_input"] +
        (cost_tracker["capable_output_tokens"] / 1000) * CAPABLE_MODEL["cost_per_1k_output"]
    )
    actual_cost = fast_cost + capable_cost

    # Baseline cost: if all requests went to Capable model
    total_input_tokens = cost_tracker["fast_input_tokens"] + cost_tracker["capable_input_tokens"]
    total_output_tokens = cost_tracker["fast_output_tokens"] + cost_tracker["capable_output_tokens"]
    baseline_cost = (
        (total_input_tokens / 1000) * CAPABLE_MODEL["cost_per_1k_input"] +
        (total_output_tokens / 1000) * CAPABLE_MODEL["cost_per_1k_output"]
    )

    cost_savings = baseline_cost - actual_cost
    cost_savings_pct = (cost_savings / baseline_cost * 100) if baseline_cost > 0 else 0

    return {
        "total_requests": total_requests,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total_requests * 100, 2) if total_requests > 0 else 0,
        "fast_model_routes": fast_routes,
        "capable_model_routes": capable_routes,
        "total_tokens_used": total_tokens,
        "avg_latency_ms": round(total_latency / total_requests, 2) if total_requests > 0 else 0,
        "cache_stats": cache.get_stats(),
        "cost_analysis": {
            "fast_model_cost": round(fast_cost, 6),
            "capable_model_cost": round(capable_cost, 6),
            "actual_total_cost": round(actual_cost, 6),
            "baseline_cost_always_capable": round(baseline_cost, 6),
            "cost_savings": round(cost_savings, 6),
            "cost_savings_percent": round(cost_savings_pct, 2),
            "fast_input_tokens": cost_tracker["fast_input_tokens"],
            "fast_output_tokens": cost_tracker["fast_output_tokens"],
            "capable_input_tokens": cost_tracker["capable_input_tokens"],
            "capable_output_tokens": cost_tracker["capable_output_tokens"],
        }
    }


@app.get("/logs")
async def logs(limit: int = 100):
    """Get recent request logs."""
    return {
        "logs": request_logs[-limit:],
        "total": len(request_logs)
    }


@app.delete("/logs")
async def clear_logs():
    """Clear request logs."""
    global request_logs, log_counter
    request_logs = []
    log_counter = 0
    return {"status": "cleared"}


@app.delete("/cache")
async def clear_cache():
    """Clear the response cache."""
    cache.clear()
    return {"status": "cleared"}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))

    uvicorn.run(app, host=host, port=port)
