#!/usr/bin/env python3
"""
Proof of Concept (PoC) Script for AI Gateway Routing Model
============================================================

Standalone evaluator — runs independently of the gateway server.

Usage:
    python poc.py                           # TF-IDF router on default test suite
    python poc.py --file custom_tests.json  # Custom test suite
    python poc.py --compare                 # Side-by-side: TF-IDF vs Embedding NN
    python poc.py --interactive             # Interactive mode
    python poc.py --quiet                   # Summary only
    python poc.py --json                    # JSON output

Output:
    - Per-prompt: routing decision, confidence, correct/incorrect vs ground truth
    - Summary: overall accuracy, false positive rate, false negative rate
    - Runs in under 60 seconds on CPU
"""

import json
import time
import argparse
import sys
import os
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent))

from routing_model import (
    create_routing_model, RouteDecision, RoutingResult,
    TFIDFRouter, EmbeddingRouter, INTENT_TO_ROUTE,
    SBERT_AVAILABLE, TORCH_AVAILABLE
)


# ─────────────────────────────────────────────────────────────
@dataclass
class EvaluationResult:
    prompt_id: int
    prompt_snippet: str
    expected: str
    predicted: str
    correct: bool
    confidence: float
    complexity_score: float
    reasoning: str
    latency_ms: float


# ─────────────────────────────────────────────────────────────
def load_test_suite(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_prompt(model, prompt_data: Dict[str, Any]) -> EvaluationResult:
    prompt   = prompt_data["prompt"]
    expected = prompt_data["expected_route"]

    start = time.time()
    result = model.route(prompt)
    latency_ms = (time.time() - start) * 1000

    predicted = result.decision.value
    return EvaluationResult(
        prompt_id       = prompt_data["id"],
        prompt_snippet  = prompt[:60] + "..." if len(prompt) > 60 else prompt,
        expected        = expected,
        predicted       = predicted,
        correct         = (predicted == expected),
        confidence      = result.confidence,
        complexity_score= result.complexity_score,
        reasoning       = result.reasoning,
        latency_ms      = latency_ms,
    )


def run_evaluation(test_suite, verbose=True, label="TF-IDF Router"):
    model   = create_routing_model()
    results = []

    if verbose:
        print("\n" + "=" * 80)
        print(f"AI GATEWAY — ROUTING MODEL EVALUATION  [{label}]")
        print("=" * 80)
        print(f"\nEvaluating {len(test_suite)} prompts...\n")
        edge = sum(1 for p in test_suite if p.get("is_edge_case"))
        if edge:
            print(f"  Core prompts : {len(test_suite) - edge}")
            print(f"  Edge cases   : {edge}")
        print("-" * 80)

    for pd in test_suite:
        r = evaluate_prompt(model, pd)
        results.append(r)

        if verbose:
            tag = "[PASS]" if r.correct else "[FAIL]"
            ec  = " [EDGE]" if pd.get("is_edge_case") else ""
            print(f"{tag}{ec} ID {r.prompt_id:2d}: {r.prompt_snippet}")
            print(f"    Expected: {r.expected:8s} | Predicted: {r.predicted:8s} "
                  f"| Confidence: {r.confidence:.3f} | Latency: {r.latency_ms:.2f}ms")
            if not r.correct:
                print(f"    *** MISROUTE — {r.reasoning}")
            print()

    summary = _calc_summary(results)
    if verbose:
        _print_summary(summary, label)
    return summary


def _calc_summary(results):
    total   = len(results)
    correct = sum(1 for r in results if r.correct)
    fp = sum(1 for r in results if r.expected == "fast"    and r.predicted == "capable")
    fn = sum(1 for r in results if r.expected == "capable" and r.predicted == "fast")
    avg_lat = sum(r.latency_ms for r in results) / total if total else 0

    return {
        "results"             : results,
        "total_prompts"       : total,
        "correct_predictions" : correct,
        "accuracy"            : round(correct / total * 100, 2) if total else 0,
        "false_positives"     : fp,
        "false_positive_rate" : round(fp / total * 100, 2) if total else 0,
        "false_negatives"     : fn,
        "false_negative_rate" : round(fn / total * 100, 2) if total else 0,
        "avg_latency_ms"      : round(avg_lat, 2),
        "misroutes"           : [r for r in results if not r.correct],
    }


def _print_summary(s, label=""):
    print("\n" + "=" * 80)
    print(f"EVALUATION SUMMARY  {('[' + label + ']') if label else ''}")
    print("=" * 80)
    print(f"""
    Total Prompts:        {s['total_prompts']}
    Correct Predictions:  {s['correct_predictions']}

    ACCURACY:             {s['accuracy']}%

    False Positives:      {s['false_positives']} ({s['false_positive_rate']}%)
                          (Simple prompts incorrectly sent to Capable model)

    False Negatives:      {s['false_negatives']} ({s['false_negative_rate']}%)
                          (Complex prompts incorrectly sent to Fast model)

    Avg Routing Latency:  {s['avg_latency_ms']:.2f} ms
    """)

    print("-" * 80)
    print("SUCCESS CRITERIA CHECK:")
    print("-" * 80)
    ok = s["accuracy"] >= 75
    print(f"  [{'PASS' if ok else 'FAIL'}] Accuracy >= 75%: {s['accuracy']}%")

    if s["misroutes"]:
        print("\n" + "-" * 80)
        print("FAILURE ANALYSIS (Misrouted Prompts):")
        print("-" * 80)
        for i, r in enumerate(s["misroutes"][:5], 1):
            print(f"\n  {i}. ID {r.prompt_id}: {r.prompt_snippet}")
            print(f"     Expected: {r.expected}  -> Predicted: {r.predicted}")
            print(f"     Confidence: {r.confidence:.3f}  |  Latency: {r.latency_ms:.2f}ms")
            print(f"     Root cause: {r.reasoning}")


# ─────────────────────────────────────────────────────────────
# COMPARISON MODE
# ─────────────────────────────────────────────────────────────

def run_comparison(test_suite: List[Dict[str, Any]]):
    """
    Side-by-side comparison: TF-IDF + LogReg  vs  Sentence Embedding + Neural Network.

    Research question: Does a heavier embedding model outperform TF-IDF on
    ambiguous edge-case prompts, and is the accuracy gain worth the latency cost?
    """
    print("\n" + "=" * 80)
    print("ROUTER COMPARISON: TF-IDF + LogReg  vs  Sentence Embedding + NN")
    print("=" * 80)

    # ── Load TF-IDF router ─────────────────────────────────
    print("\n[1/2] Loading TF-IDF router...")
    tfidf = TFIDFRouter()
    tfidf.load()
    tfidf_size_kb = _model_size_kb(
        Path(__file__).parent / "router_tfidf.pkl"
    )

    # ── Load Embedding router ──────────────────────────────
    emb_available = SBERT_AVAILABLE and TORCH_AVAILABLE
    if emb_available:
        print("[2/2] Loading Embedding + NN router (downloads MiniLM if not cached)...")
        emb = EmbeddingRouter()
        try:
            emb.load()
        except Exception as e:
            print(f"  [!] Embedding router failed to load: {e}")
            emb_available = False
    else:
        missing = []
        if not SBERT_AVAILABLE: missing.append("sentence-transformers")
        if not TORCH_AVAILABLE:  missing.append("torch")
        print(f"[2/2] ⚠  Embedding router unavailable — install: pip install {' '.join(missing)}")

    emb_size_kb = _model_size_kb(Path(__file__).parent / "router_nn.pth") if emb_available else 0

    # ── Run both on every prompt ───────────────────────────
    rows = []
    for pd in test_suite:
        prompt   = pd["prompt"]
        expected = pd["expected_route"]
        edge     = pd.get("is_edge_case", False)

        # TF-IDF
        t0 = time.time()
        tf_route, tf_intent, tf_conf = tfidf.route(prompt)
        tf_lat = (time.time() - t0) * 1000

        # Embedding
        if emb_available:
            t0 = time.time()
            emb_route, emb_intent, emb_conf = emb.route(prompt)
            emb_lat = (time.time() - t0) * 1000
        else:
            emb_route, emb_intent, emb_conf, emb_lat = "N/A", "N/A", 0.0, 0.0

        rows.append({
            "id"          : pd["id"],
            "prompt"      : prompt[:52] + "..." if len(prompt) > 52 else prompt,
            "expected"    : expected,
            "edge"        : edge,
            "tf_pred"     : tf_route,
            "tf_ok"       : tf_route == expected,
            "tf_conf"     : tf_conf,
            "tf_lat"      : tf_lat,
            "emb_pred"    : emb_route,
            "emb_ok"      : emb_available and (emb_route == expected),
            "emb_conf"    : emb_conf,
            "emb_lat"     : emb_lat,
        })

    # ── Print per-prompt table ─────────────────────────────
    print()
    hdr = (f"{'ID':>3}  {'EXPECTED':8}  {'EC':2}  "
           f"{'TF-IDF':8}  {'TF-OK':5}  {'TF-Conf':7}  {'TF-ms':5}  "
           f"{'EMBED':8}  {'EM-OK':5}  {'EM-Conf':7}  {'EM-ms':5}")
    print(hdr)
    print("-" * len(hdr))

    for r in rows:
        ec   = "*" if r["edge"] else " "
        tf_v = "OK" if r["tf_ok"]  else "XX"
        em_v = ("OK" if r["emb_ok"] else "XX") if emb_available else "--"
        em_c = f"{r['emb_conf']:.3f}" if emb_available else "  N/A"
        em_l = f"{r['emb_lat']:5.1f}" if emb_available else "  N/A"
        print(f"{r['id']:>3}  {r['expected']:8}  {ec:2}  "
              f"{r['tf_pred']:8}  {tf_v:3}  {r['tf_conf']:.3f}    {r['tf_lat']:5.1f}  "
              f"{r['emb_pred']:8}  {em_v:3}  {em_c}    {em_l}")

    # ── Aggregate stats ────────────────────────────────────
    n        = len(rows)
    tf_acc   = sum(r["tf_ok"]  for r in rows) / n * 100
    emb_acc  = sum(r["emb_ok"] for r in rows) / n * 100 if emb_available else None
    tf_lat   = sum(r["tf_lat"]  for r in rows) / n
    emb_lat  = sum(r["emb_lat"] for r in rows) / n if emb_available else None

    tf_fp    = sum(1 for r in rows if r["expected"]=="fast"    and r["tf_pred"]=="capable")
    tf_fn    = sum(1 for r in rows if r["expected"]=="capable" and r["tf_pred"]=="fast")

    # Edge-case only accuracy
    edge_rows   = [r for r in rows if r["edge"]]
    tf_edge_acc = (sum(r["tf_ok"] for r in edge_rows) / len(edge_rows) * 100
                   if edge_rows else None)
    emb_edge_acc= (sum(r["emb_ok"] for r in edge_rows) / len(edge_rows) * 100
                   if (edge_rows and emb_available) else None)

    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    col_w = 28
    def row(label, tf_val, emb_val):
        emb_str = str(emb_val) if emb_available else "N/A"
        print(f"  {label:<{col_w}}  TF-IDF: {str(tf_val):<14}  Embedding+NN: {emb_str}")

    row("Overall Accuracy",
        f"{tf_acc:.1f}%",
        f"{emb_acc:.1f}%" if emb_acc is not None else None)
    row("Edge-Case Accuracy",
        f"{tf_edge_acc:.1f}%" if tf_edge_acc is not None else "N/A",
        f"{emb_edge_acc:.1f}%" if emb_edge_acc is not None else None)
    row("Avg Routing Latency",
        f"{tf_lat:.2f} ms",
        f"{emb_lat:.2f} ms" if emb_lat is not None else None)
    row("Model Size",
        f"{tfidf_size_kb:.0f} KB",
        f"{emb_size_kb/1024:.1f} MB + ~22 MB (MiniLM)" if emb_size_kb else "~22 MB (MiniLM)")
    row("False Positives",
        f"{tf_fp} ({tf_fp/n*100:.0f}%)",
        None)
    row("False Negatives",
        f"{tf_fn} ({tf_fn/n*100:.0f}%)",
        None)

    print()
    print("  * = edge-case prompt (ambiguous / boundary prompt)")
    print()

    # Research conclusion
    print("-" * 80)
    print("RESEARCH FINDING:")
    print("-" * 80)
    if emb_available and emb_acc is not None:
        delta = emb_acc - tf_acc
        lat_cost = emb_lat - tf_lat if emb_lat else 0
        print(f"  Accuracy delta    : {delta:+.1f}% (Embedding vs TF-IDF)")
        print(f"  Latency overhead  : +{lat_cost:.1f} ms per request for the extra accuracy")
        if tf_edge_acc is not None and emb_edge_acc is not None:
            edge_delta = emb_edge_acc - tf_edge_acc
            print(f"  Edge-case delta   : {edge_delta:+.1f}% — where semantic understanding matters most")
        if delta > 0:
            print(f"\n  ->Embedding+NN is MORE ACCURATE but {lat_cost:.0f}ms slower.")
            print(f"    For high-stakes routing the latency trade-off is worth it.")
        elif delta < 0:
            print(f"\n  ->TF-IDF is MORE ACCURATE and {abs(lat_cost):.0f}ms faster.")
            print(f"    Semantic embeddings add cost without accuracy benefit here.")
        else:
            print(f"\n  ->Both routers achieve equal accuracy; TF-IDF wins on latency.")
    else:
        print("  Install sentence-transformers + torch to enable the comparison:")
        print("  pip install sentence-transformers torch")


def _model_size_kb(path: Path) -> float:
    try:
        return path.stat().st_size / 1024
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────
# INTERACTIVE MODE
# ─────────────────────────────────────────────────────────────

def interactive_mode():
    model = create_routing_model()
    print("\n" + "=" * 80)
    print("AI GATEWAY ROUTING MODEL — INTERACTIVE MODE")
    print("=" * 80)
    print("Enter prompts to see routing decisions. Type 'quit' to exit.\n")

    while True:
        try:
            prompt = input("\nPrompt: ").strip()
            if prompt.lower() in ("quit", "exit", "q"):
                break
            if not prompt:
                continue

            start  = time.time()
            result = model.route(prompt)
            lat    = (time.time() - start) * 1000

            print(f"\n  Decision    : {result.decision.value.upper()}")
            print(f"  Intent      : {result.intent}")
            print(f"  Confidence  : {result.confidence:.3f}")
            print(f"  Latency     : {lat:.2f} ms")
            print(f"  Reasoning   : {result.reasoning}")

        except KeyboardInterrupt:
            break
    print("\nGoodbye!")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the AI Gateway routing model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python poc.py                         # Default eval (TF-IDF)
  python poc.py --compare               # Compare TF-IDF vs Embedding NN
  python poc.py --file my_tests.json    # Custom test file
  python poc.py --interactive           # Live routing decisions
  python poc.py --quiet                 # Summary only
  python poc.py --json                  # Machine-readable output
        """
    )
    parser.add_argument("--file", "-f", default="test_suite.json",
                        help="Test suite JSON (default: test_suite.json)")
    parser.add_argument("--compare", "-c", action="store_true",
                        help="Compare TF-IDF vs Embedding+NN side by side")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive prompt mode")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Print summary only")
    parser.add_argument("--json", action="store_true",
                        help="Output results as JSON")
    args = parser.parse_args()

    if args.interactive:
        interactive_mode()
        return

    test_file = Path(args.file)
    if not test_file.exists():
        print(f"Error: test suite not found: {test_file}")
        sys.exit(1)

    test_suite = load_test_suite(str(test_file))

    if args.compare:
        run_comparison(test_suite)
        return

    summary = run_evaluation(
        test_suite,
        verbose=not args.quiet and not args.json
    )

    if args.json:
        output = {
            "total_prompts"       : summary["total_prompts"],
            "correct_predictions" : summary["correct_predictions"],
            "accuracy"            : summary["accuracy"],
            "false_positives"     : summary["false_positives"],
            "false_positive_rate" : summary["false_positive_rate"],
            "false_negatives"     : summary["false_negatives"],
            "false_negative_rate" : summary["false_negative_rate"],
            "avg_latency_ms"      : summary["avg_latency_ms"],
            "results": [
                {
                    "id"              : r.prompt_id,
                    "expected"        : r.expected,
                    "predicted"       : r.predicted,
                    "correct"         : r.correct,
                    "confidence"      : r.confidence,
                    "complexity_score": r.complexity_score,
                }
                for r in summary["results"]
            ],
        }
        print(json.dumps(output, indent=2))

    sys.exit(0 if summary["accuracy"] >= 75 else 1)


if __name__ == "__main__":
    main()
