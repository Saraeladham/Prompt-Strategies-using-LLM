"""
app.py
------
Streamlit UI for Twitter Sentiment Analysis.
Lets the user type a tweet and see both approaches side by side.

Run with:
    streamlit run app.py
"""

import streamlit as st
from approach_reliability import  analysis_reliability, load_model as load_rel_llm
from approach_reasoning   import  analysis_reasoning, load_model as load_rea_llm


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tweet Sentiment Analysis",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background-color: #0a0a0f; color: #e2e8f0; }

    section[data-testid="stSidebar"] {
        background-color: #0f0f1a;
        border-right: 1px solid #1e1e2e;
    }

    /* Cards for results */
    .result-card {
        background-color: #0f0f1a;
        border: 1px solid #1e1e2e;
        border-radius: 12px;
        padding: 20px 24px;
        margin-top: 10px;
    }

    .result-card h4 {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-bottom: 10px;
    }

    /* Sentiment badge */
    .badge-positive { color: #4ade80; font-size: 1.6rem; font-weight: 700; }
    .badge-negative { color: #f87171; font-size: 1.6rem; font-weight: 700; }
    .badge-neutral  { color: #94a3b8; font-size: 1.6rem; font-weight: 700; }

    /* Reasoning text box */
    .reasoning-box {
        background-color: #07070f;
        border-left: 3px solid #6366f1;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
        line-height: 1.8;
        white-space: pre-wrap;
        margin-top: 10px;
    }

    /* Tweet display box */
    .tweet-box {
        background-color: #0f0f1a;
        border: 1px solid #6366f1;
        border-radius: 12px;
        padding: 16px 20px;
        font-size: 1.05rem;
        margin: 16px 0;
        color: #e2e8f0;
    }

    /* Match/mismatch banner */
    .match-banner {
        text-align: center;
        padding: 10px;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 0.82rem;
        margin-top: 16px;
    }
    .match    { background-color: #052e16; color: #4ade80; border: 1px solid #166534; }
    .mismatch { background-color: #2d1515; color: #f87171; border: 1px solid #7f1d1d; }

    hr { border-color: #1e1e2e !important; }
</style>
""", unsafe_allow_html=True)


# ── Sentiment color helper ────────────────────────────────────────────────────
def sentiment_badge(label: str) -> str:
    colors = {
        "Positive": "badge-positive",
        "Negative": "badge-negative",
        "Neutral" : "badge-neutral"
    }
    icons = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}
    css   = colors.get(label, "badge-neutral")
    icon  = icons.get(label, "")
    return f'<span class="{css}">{icon} {label}</span>'


# ── Load models once ──────────────────────────────────────────────────────────
@st.cache_resource
def get_models():
    return load_rel_llm(), load_rea_llm()

rel_llm, rea_llm = get_models()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐦 Tweet Sentiment")
    st.markdown("*Prompt Strategy Comparison*")
    st.divider()

    st.markdown("### 📌 Approaches")
    st.markdown("""
**Reliability** · `llama-3.1-8b-instant`
- Light preprocessing
- Few-shot prompting
- Strict output format
- Temperature = 0
- Returns label only

**Reasoning (CoT)** · `qwen/qwen3-32b`
- Light preprocessing
- Chain-of-Thought
- Step by step analysis
- Detects sarcasm & irony
- Returns reasoning + label
    """)

    st.divider()
    st.markdown("### 💡 Try these")
    samples = [
        "I love the new update!!",
        "Oh great, another Monday...",
        "Worst service ever. Never again.",
        "Not bad I guess, could be better.",
        "Thanks for nothing, really helpful.",
        "The concert was loud but best night ever!",
    ]
    for s in samples:
        if st.button(s, use_container_width=True, key=s):
            st.session_state["prefill"] = s

    st.divider()
    st.markdown("""
    <div style='font-size:0.72rem; color:#374151; text-align:center;'>
        Stack: LangChain · Groq · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("## 🐦 Twitter Sentiment Analysis")
st.markdown("Compare **Reliability** vs **Reasoning** prompt strategies on the same tweet.")
st.divider()

# Prefill from sidebar
prefill = st.session_state.pop("prefill", "")

# Input
tweet = st.text_area(
    label="Enter a tweet:",
    value=prefill,
    placeholder="Type any tweet here...",
    height=100,
    key="tweet_input"
)

analyze_btn = st.button("🔍 Analyze Sentiment", use_container_width=False)

if analyze_btn and tweet.strip():

    # Show the tweet
    st.markdown(f'<div class="tweet-box">🐦 {tweet}</div>', unsafe_allow_html=True)

    # Run both approaches in parallel columns
    col1, col2 = st.columns(2)

    with col1:
        with st.spinner("⚡ Running Reliability..."):
            rel_label = analysis_reliability(tweet.strip(), rel_llm)

        st.markdown(f"""
        <div class="result-card">
            <h4>⚡ Reliability Approach</h4>
            <p style="font-size:0.82rem; color:#6b7280; margin-bottom:8px;">
                llama-3.1-8b-instant · Few-shot · Strict format · Temp=0
            </p>
            {sentiment_badge(rel_label)}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        with st.spinner("🧠 Running Reasoning..."):
            rea_result = analysis_reasoning(tweet.strip(), rea_llm)

        rea_label    = rea_result["sentiment"]
        rea_reasoning = rea_result["reasoning"]

        st.markdown(f"""
        <div class="result-card">
            <h4>🧠 Reasoning Approach (CoT)</h4>
            <p style="font-size:0.82rem; color:#6b7280; margin-bottom:8px;">
                qwen/qwen3-32b · Chain-of-Thought · Sarcasm detection · Temp=0.3
            </p>
            {sentiment_badge(rea_label)}
        </div>
        """, unsafe_allow_html=True)

    # Match / mismatch banner
    if rel_label == rea_label:
        st.markdown(
            '<div class="match-banner match">✅ Both approaches agree</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="match-banner mismatch">❌ Approaches disagree — likely sarcasm or ambiguity</div>',
            unsafe_allow_html=True
        )

    # Show reasoning in expander
    st.divider()
    with st.expander("🧠 View full Chain-of-Thought reasoning"):
        st.markdown(
            f'<div class="reasoning-box">{rea_reasoning}</div>',
            unsafe_allow_html=True
        )

elif analyze_btn and not tweet.strip():
    st.warning("Please enter a tweet first.")


# ── History ───────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

if analyze_btn and tweet.strip():
    st.session_state.history.append({
        "tweet"      : tweet,
        "reliability": rel_label,
        "reasoning"  : rea_label,
        "match"      : rel_label == rea_label
    })

if st.session_state.get("history"):
    st.divider()
    st.markdown("### 📊 Session History")
    import pandas as pd
    df = pd.DataFrame(st.session_state.history)
    df["Match"] = df["match"].apply(lambda x: "✅" if x else "❌")
    df = df.drop(columns=["match"])
    df.columns = ["Tweet", "Reliability", "Reasoning", "Match"]
    st.dataframe(df, use_container_width=True, hide_index=True)

    if st.button("🗑️ Clear history"):
        st.session_state.history = []
        st.rerun()