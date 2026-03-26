"""
Full UI Dashboard for AI Gateway
==================================

Multi-tab Streamlit dashboard with:
- Tab 1: Dashboard - live metrics, routing charts, cost analysis
- Tab 2: Chat - send prompts and see routing decisions live
- Tab 3: Logs - full request log table with filters
- Tab 4: Cache - cache stats and threshold analysis
- Tab 5: PoC Runner - run poc.py and see accuracy results

Run with: streamlit run log_viewer.py
"""

import streamlit as st
import requests
import pandas as pd
import json
import subprocess
import sys
import time
from datetime import datetime

# ─────────────────────────────────────────────
GATEWAY_URL = "http://localhost:8000"
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="AI Gateway",
    page_icon="🔀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stMetric { background: #1e1e2e; border-radius: 10px; padding: 12px; }
    .fast-badge  { background:#22c55e; color:white; padding:2px 10px; border-radius:12px; font-size:13px; }
    .capable-badge { background:#6366f1; color:white; padding:2px 10px; border-radius:12px; font-size:13px; }
    .cache-hit   { color:#22c55e; font-weight:600; }
    .cache-miss  { color:#f59e0b; font-weight:600; }
    div[data-testid="stChatMessage"] { border-radius: 12px; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ─────────────────────────────────────────────────────────────────
def get(path, params=None, timeout=4):
    try:
        r = requests.get(f"{GATEWAY_URL}{path}", params=params, timeout=timeout)
        return r.json() if r.ok else {}
    except Exception:
        return {}


def post(path, payload, timeout=30):
    try:
        r = requests.post(f"{GATEWAY_URL}{path}", json=payload, timeout=timeout)
        return r.json() if r.ok else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}


def gateway_online():
    h = get("/health")
    return h.get("status") == "healthy", h


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔀 AI Gateway")
    online, health = gateway_online()
    if online:
        st.success("Gateway Online")
        st.caption(f"Fast: {health.get('fast_model','?')}")
        st.caption(f"Capable: {health.get('capable_model','?')}")
    else:
        st.error("Gateway Offline")
        st.code("python gateway_server.py", language="bash")

    st.divider()
    if st.button("🔄 Refresh"):
        st.rerun()
    auto = st.checkbox("Auto-refresh (5 s)")


# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_dash, tab_chat, tab_logs, tab_cache, tab_poc = st.tabs(
    ["📊 Dashboard", "💬 Chat", "📋 Logs", "🗄️ Cache", "🧪 PoC Runner"]
)


# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════
with tab_dash:
    st.header("Live Dashboard")

    stats = get("/stats")
    cost  = stats.get("cost_analysis", {})
    cache = stats.get("cache_stats", {})

    # ── Top metrics ──────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Requests",   stats.get("total_requests", 0))
    c2.metric("Fast Routes",      stats.get("fast_model_routes", 0))
    c3.metric("Capable Routes",   stats.get("capable_model_routes", 0))
    c4.metric("Cache Hit Rate",   f"{stats.get('cache_hit_rate', 0):.1f}%")
    c5.metric("Avg Latency",      f"{stats.get('avg_latency_ms', 0):.0f} ms")

    st.divider()

    # ── Charts row ───────────────────────────────────────────────────
    col_pie, col_bar = st.columns(2)

    with col_pie:
        st.subheader("Routing Split")
        fast_n    = stats.get("fast_model_routes", 0)
        capable_n = stats.get("capable_model_routes", 0)
        if fast_n + capable_n > 0:
            try:
                import plotly.graph_objects as go
                fig = go.Figure(go.Pie(
                    labels=["Fast (Llama 3.1 8B)", "Capable (Gemini 1.5 Flash)"],
                    values=[fast_n, capable_n],
                    hole=0.45,
                    marker_colors=["#22c55e", "#6366f1"],
                ))
                fig.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=260,
                                  showlegend=True, paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                df_pie = pd.DataFrame({"Model": ["Fast", "Capable"],
                                       "Requests": [fast_n, capable_n]})
                st.bar_chart(df_pie.set_index("Model"))
        else:
            st.info("No requests yet.")

    with col_bar:
        st.subheader("Cost Comparison")
        actual   = cost.get("actual_total_cost", 0)
        baseline = cost.get("baseline_cost_always_capable", 0)
        if baseline > 0:
            try:
                import plotly.graph_objects as go
                fig2 = go.Figure([
                    go.Bar(name="Smart Routing", x=["Cost ($)"], y=[actual],
                           marker_color="#22c55e"),
                    go.Bar(name="Always-Capable", x=["Cost ($)"], y=[baseline],
                           marker_color="#ef4444"),
                ])
                fig2.update_layout(barmode="group", height=260,
                                   margin=dict(t=0, b=0, l=0, r=0),
                                   paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig2, use_container_width=True)
            except ImportError:
                df_bar = pd.DataFrame({"Strategy": ["Smart Routing", "Always-Capable"],
                                       "Cost": [actual, baseline]})
                st.bar_chart(df_bar.set_index("Strategy"))
        else:
            st.info("Need requests with actual LLM calls.")

    st.divider()

    # ── Cost savings breakdown ────────────────────────────────────────
    st.subheader("Cost Savings Breakdown")
    ca, cb, cc = st.columns(3)
    ca.metric("Smart Routing Cost",   f"${actual:.6f}")
    cb.metric("Always-Capable Cost",  f"${baseline:.6f}")
    savings_pct = cost.get("cost_savings_percent", 0)
    cc.metric("Savings",
              f"{savings_pct:.1f}%",
              delta=f"${cost.get('cost_savings',0):.6f} saved",
              delta_color="normal")

    if savings_pct >= 25:
        st.success(f"Cost reduction target >25% achieved: {savings_pct:.1f}%")
    elif savings_pct > 0:
        st.warning(f"Cost reduction so far: {savings_pct:.1f}% (target >25%)")

    st.divider()

    # ── Token breakdown table ─────────────────────────────────────────
    st.subheader("Token Usage Breakdown")
    fi = cost.get("fast_input_tokens", 0)
    fo = cost.get("fast_output_tokens", 0)
    ci = cost.get("capable_input_tokens", 0)
    co_ = cost.get("capable_output_tokens", 0)

    tok_df = pd.DataFrame({
        "Model":        ["Fast (Llama 3.1 8B)", "Capable (Gemini 1.5 Flash)", "TOTAL"],
        "Input Tokens":  [fi, ci, fi + ci],
        "Output Tokens": [fo, co_, fo + co_],
        "Total Tokens":  [fi+fo, ci+co_, fi+fo+ci+co_],
        "Cost (USD)":    [
            f"${cost.get('fast_model_cost', 0):.6f}",
            f"${cost.get('capable_model_cost', 0):.6f}",
            f"${cost.get('actual_total_cost', 0):.6f}",
        ],
    })
    st.dataframe(tok_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── Static pricing reference (always visible) ─────────────────────
    st.subheader("Model Pricing Reference")
    st.caption("Pricing used for cost calculations (tiktoken cl100k_base encoding)")

    pr_col1, pr_col2 = st.columns(2)

    with pr_col1:
        st.markdown("**Fast Model — Groq Llama 3.1 8B**")
        pr1 = pd.DataFrame({
            "Type":        ["Input", "Output"],
            "Per 1K tokens": ["$0.00005", "$0.00008"],
            "Per 1M tokens": ["$0.05",    "$0.08"],
        })
        st.dataframe(pr1, use_container_width=True, hide_index=True)

    with pr_col2:
        st.markdown("**Capable Model — Gemini 1.5 Flash**")
        pr2 = pd.DataFrame({
            "Type":        ["Input", "Output"],
            "Per 1K tokens": ["$0.000075", "$0.0003"],
            "Per 1M tokens": ["$0.075",    "$0.30"],
        })
        st.dataframe(pr2, use_container_width=True, hide_index=True)

    st.info(
        "**Cost Savings Formula:** `savings = (baseline_cost - actual_cost) / baseline_cost × 100`  \n"
        "Baseline = all tokens priced at Capable model rates.  \n"
        "Token counting uses **tiktoken** (cl100k_base encoding) for accurate estimates."
    )


# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — CHAT
# ═══════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("Chat with the Gateway")
    st.caption("Each message is routed to either Fast (Llama 3.1 8B) or Capable (Gemini 1.5 Flash) based on complexity.")

    # Init history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Quick-test buttons
    st.subheader("Quick Test Prompts")
    qc1, qc2, qc3, qc4 = st.columns(4)
    quick = None
    if qc1.button("Simple: Capital of France?"):
        quick = "What is the capital of France?"
    if qc2.button("Complex: Design URL shortener"):
        quick = "Design a URL shortener service architecture"
    if qc3.button("Code: Binary search"):
        quick = "Write a Python function to implement binary search"
    if qc4.button("Repeat (cache test)"):
        quick = "What is the capital of France?"

    # Display history
    for msg in st.session_state.chat_history:
        role = msg["role"]
        with st.chat_message(role):
            st.write(msg["content"])
            if role == "assistant" and "meta" in msg:
                m = msg["meta"]
                model = m.get("model_used", "?")
                badge = (f'<span class="fast-badge">⚡ Fast Model</span>'
                         if model == "fast"
                         else f'<span class="capable-badge">🧠 Capable Model</span>')
                cache_tag = (f'<span class="cache-hit">● Cache HIT</span>'
                             if m.get("cache_hit")
                             else f'<span class="cache-miss">● Cache MISS</span>')
                st.markdown(
                    f"{badge} &nbsp; {cache_tag} &nbsp; "
                    f"**Intent:** {m.get('intent','?')} &nbsp; "
                    f"**Latency:** {m.get('latency_ms',0):.0f} ms &nbsp; "
                    f"**Confidence:** {m.get('confidence',0):.2f}",
                    unsafe_allow_html=True,
                )

    # Input
    prompt = st.chat_input("Type a prompt...") or quick
    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            if not online:
                st.error("Gateway is offline. Start it with `python gateway_server.py`")
            else:
                with st.spinner("Routing..."):
                    resp = post("/chat", {"prompt": prompt})

                if "error" in resp:
                    st.error(resp["error"])
                else:
                    answer   = resp.get("response", "")
                    model    = resp.get("model_used", "?")
                    intent   = resp.get("intent", "?")
                    lat      = resp.get("latency_ms", 0)
                    conf     = resp.get("confidence", 0)
                    chit     = resp.get("cache_hit", False)
                    reason   = resp.get("routing_reason", "")

                    st.write(answer)

                    badge = (f'<span class="fast-badge">⚡ Fast Model</span>'
                             if model == "fast"
                             else f'<span class="capable-badge">🧠 Capable Model</span>')
                    cache_tag = (f'<span class="cache-hit">● Cache HIT</span>'
                                 if chit
                                 else f'<span class="cache-miss">● Cache MISS</span>')
                    st.markdown(
                        f"{badge} &nbsp; {cache_tag} &nbsp; "
                        f"**Intent:** {intent} &nbsp; "
                        f"**Latency:** {lat:.0f} ms &nbsp; "
                        f"**Confidence:** {conf:.2f}",
                        unsafe_allow_html=True,
                    )
                    with st.expander("Routing reason"):
                        st.caption(reason)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "meta": {"model_used": model, "intent": intent,
                                 "latency_ms": lat, "confidence": conf,
                                 "cache_hit": chit},
                    })

    if st.session_state.chat_history and st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — LOGS
# ═══════════════════════════════════════════════════════════════════════
with tab_logs:
    st.header("Request Logs")

    # Filters
    fc1, fc2, fc3 = st.columns(3)
    model_f = fc1.selectbox("Model", ["All", "fast", "capable"])
    cache_f = fc2.selectbox("Cache", ["All", "Hit", "Miss"])
    limit   = fc3.slider("Show last N", 10, 500, 100)

    log_data = get("/logs", {"limit": limit})
    logs = log_data.get("logs", [])

    if not logs:
        st.info("No logs yet. Send prompts via the Chat tab or API.")
    else:
        if model_f != "All":
            logs = [l for l in logs if l.get("model_used") == model_f]
        if cache_f == "Hit":
            logs = [l for l in logs if l.get("cache_hit")]
        elif cache_f == "Miss":
            logs = [l for l in logs if not l.get("cache_hit")]

        if logs:
            df = pd.DataFrame(logs)
            df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%H:%M:%S")
            df["cache_hit"] = df["cache_hit"].map({True: "HIT ✅", False: "MISS"})
            df["prompt_snippet"] = df["prompt_snippet"].str[:70]

            show_cols = ["id", "timestamp", "prompt_snippet", "model_used",
                         "intent", "routing_reason", "latency_ms", "cache_hit", "tokens_total"]
            show_cols = [c for c in show_cols if c in df.columns]
            df = df[show_cols]
            df.columns = [c.replace("_", " ").title() for c in show_cols]

            st.dataframe(df, use_container_width=True, hide_index=True)
            st.caption(f"Showing {len(logs)} of {log_data.get('total', 0)} logs")

            col_dl, col_cl = st.columns([1, 5])
            col_dl.download_button(
                "⬇️ Export CSV",
                data=df.to_csv(index=False),
                file_name="gateway_logs.csv",
                mime="text/csv",
            )
            if col_cl.button("🗑️ Clear Logs"):
                requests.delete(f"{GATEWAY_URL}/logs", timeout=4)
                st.rerun()
        else:
            st.info("No logs match the current filters.")


# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — CACHE
# ═══════════════════════════════════════════════════════════════════════
with tab_cache:
    st.header("Cache Analysis")

    stats   = get("/stats")
    cache   = stats.get("cache_stats", {})
    entries = cache.get("entries", 0)
    thresh  = cache.get("threshold", 0.92)
    accesses = cache.get("total_accesses", 0)
    hits    = stats.get("cache_hits", 0)
    misses  = stats.get("cache_misses", 0)
    rate    = stats.get("cache_hit_rate", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cached Entries",    entries)
    c2.metric("Total Accesses",    accesses)
    c3.metric("Hit Rate",          f"{rate:.1f}%")
    c4.metric("Threshold",         thresh)

    st.divider()

    # Threshold explainer
    st.subheader("Threshold Behaviour")
    t_col1, t_col2 = st.columns(2)
    t_col1.info(
        "**Current threshold: {}**\n\n"
        "- Score ≥ {}: Cache HIT — return cached answer instantly\n"
        "- Score < {}: Cache MISS — route to LLM".format(thresh, thresh, thresh)
    )
    t_col2.warning(
        "**Trade-off:**\n\n"
        "- **Higher threshold (→ 1.0):** Fewer hits, more accurate matches\n"
        "- **Lower threshold (→ 0.7):** More hits, risk of stale/wrong answers\n\n"
        "Set via `CACHE_SIMILARITY_THRESHOLD` in `.env`"
    )

    # Hit/Miss bar
    if accesses > 0:
        st.subheader("Hit vs Miss Breakdown")
        try:
            import plotly.graph_objects as go
            fig = go.Figure([
                go.Bar(name="Cache Hits",   x=["Requests"], y=[hits],   marker_color="#22c55e"),
                go.Bar(name="Cache Misses", x=["Requests"], y=[misses], marker_color="#f59e0b"),
            ])
            fig.update_layout(barmode="stack", height=220,
                              margin=dict(t=0,b=0,l=0,r=0),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            df_hm = pd.DataFrame({"Status": ["Hits", "Misses"], "Count": [hits, misses]})
            st.bar_chart(df_hm.set_index("Status"))

    if st.button("🗑️ Clear Cache"):
        requests.delete(f"{GATEWAY_URL}/cache", timeout=4)
        st.success("Cache cleared.")
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════
# TAB 5 — PoC RUNNER
# ═══════════════════════════════════════════════════════════════════════
with tab_poc:
    st.header("PoC Runner — Routing Model Evaluator")
    st.caption("Runs `poc.py` in isolation (no gateway needed). Shows routing accuracy on the 20-prompt test suite.")

    import os
    poc_path  = os.path.join(os.path.dirname(__file__), "poc.py")
    suite_path = os.path.join(os.path.dirname(__file__), "test_suite.json")

    col_run, col_suite = st.columns([1, 3])

    with col_run:
        run_poc = st.button("▶ Run PoC", type="primary", use_container_width=True)

    with col_suite:
        if os.path.exists(suite_path):
            with open(suite_path) as f:
                suite = json.load(f)
            st.caption(f"Test suite: {len(suite)} prompts  |  "
                       f"{sum(1 for p in suite if p.get('expected_route')=='fast')} simple  /  "
                       f"{sum(1 for p in suite if p.get('expected_route')=='capable')} complex")

    if run_poc:
        if not os.path.exists(poc_path):
            st.error("poc.py not found.")
        else:
            with st.spinner("Running poc.py..."):
                result = subprocess.run(
                    [sys.executable, poc_path],
                    capture_output=True, text=True, timeout=60,
                    cwd=os.path.dirname(__file__)
                )
            output = result.stdout + result.stderr

            # ── Parse summary numbers ────────────────────────────────
            import re
            acc_m  = re.search(r"ACCURACY:\s+([\d.]+)%", output)
            fp_m   = re.search(r"False Positives:\s+(\d+)\s+\(([\d.]+)%\)", output)
            fn_m   = re.search(r"False Negatives:\s+(\d+)\s+\(([\d.]+)%\)", output)
            lat_m  = re.search(r"Avg Routing Latency:\s+([\d.]+)\s*ms", output)

            if acc_m:
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Accuracy",          f"{acc_m.group(1)}%")
                mc2.metric("False Positives",   f"{fp_m.group(2) if fp_m else '?'}%",
                           help="Simple prompt sent to Capable model")
                mc3.metric("False Negatives",   f"{fn_m.group(2) if fn_m else '?'}%",
                           help="Complex prompt sent to Fast model")
                mc4.metric("Avg Routing Latency", f"{lat_m.group(1) if lat_m else '?'} ms")

                if float(acc_m.group(1)) >= 75:
                    st.success("✅ Accuracy target >75% achieved!")
                else:
                    st.error("❌ Accuracy below 75% target")

            # ── Per-prompt results table ─────────────────────────────
            rows = []
            for line in output.splitlines():
                m = re.match(
                    r"\[(PASS|FAIL)\]\s+ID\s+(\d+):\s+(.+?)\.\.\.", line
                )
                if m:
                    status, pid, snippet = m.group(1), m.group(2), m.group(3)
                    exp_m  = re.search(r"Expected:\s+(\w+)", line)
                    pred_m = re.search(r"Predicted:\s+(\w+)", line)
                    conf_m = re.search(r"Confidence:\s+([\d.]+)", line)
                    rows.append({
                        "": "✅" if status == "PASS" else "❌",
                        "ID": int(pid),
                        "Prompt": snippet[:65],
                        "Expected": exp_m.group(1) if exp_m else "?",
                        "Predicted": pred_m.group(1) if pred_m else "?",
                        "Confidence": float(conf_m.group(1)) if conf_m else 0.0,
                    })

            if rows:
                st.subheader("Per-Prompt Results")
                df_poc = pd.DataFrame(rows)
                st.dataframe(df_poc, use_container_width=True, hide_index=True)

            # ── Raw output ───────────────────────────────────────────
            with st.expander("Raw poc.py output"):
                st.code(output, language="text")

    # ── Test suite preview ───────────────────────────────────────────
    st.divider()
    st.subheader("Test Suite Preview")
    if os.path.exists(suite_path):
        with open(suite_path) as f:
            suite = json.load(f)
        df_suite = pd.DataFrame(suite)
        df_suite["expected_route"] = df_suite["expected_route"].map(
            {"fast": "⚡ fast", "capable": "🧠 capable"}
        )
        st.dataframe(df_suite[["id", "prompt", "expected_route", "category", "reasoning"]],
                     use_container_width=True, hide_index=True)


# ── Auto-refresh ─────────────────────────────────────────────────────────────
if auto:
    time.sleep(5)
    st.rerun()
