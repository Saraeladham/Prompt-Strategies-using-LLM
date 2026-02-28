"""
compare_results.py
------------------
Runs both approaches on the same tweets and
prints a side-by-side comparison table.

Shows where they agree and where they differ —
differences are usually the most interesting cases
(sarcasm, irony, ambiguity).
"""

import pandas as pd
from approach_reliability import  run_reliability, load_model as load_reliability_llm
from approach_reasoning   import  run_reasoning, load_model as load_reasoning_llm


# ── Test Tweets ───────────────────────────────────────────────────────────────
# Mix of easy, ambiguous, sarcastic, and mixed-signal tweets
TWEETS = [
    "I love the new update, everything works perfectly!",           # clear positive
    "Worst customer service ever. Never buying again.",             # clear negative
    "Heading to the gym after work.",                               # neutral
    "Oh great, another Monday morning meeting...",                  # sarcasm → negative
    "Not bad I guess, could be better.",                            # ambiguous
    "The concert was loud and crowded but honestly the best night", # mixed → positive
    "I waited 2 hours and the food was cold. Never coming back.",   # clear negative
    "Just got my coffee. Ready for the day.",                       # neutral
    "Thanks for nothing, really appreciate the help.",              # sarcasm → negative
    "This movie was surprisingly decent, didn't expect much.",      # mildly positive
]


def run_comparison():
    print("\n⚙️  Loading models...")
    llm_r = load_reliability_llm()
    llm_c = load_reasoning_llm()

    print("🔁 Running Reliability approach...")
    reliability_results = run_reliability(TWEETS, llm_r)

    print("🧠 Running Reasoning approach...")
    reasoning_results   = run_reasoning(TWEETS, llm_c)

    # ── Build comparison table ────────────────────────────────────────────────
    rows = []
    for rel, rea in zip(reliability_results, reasoning_results):
        match = "✅" if rel["sentiment"] == rea["sentiment"] else "❌"
        rows.append({
            "Tweet"        : rel["tweet"][:60] + "..." if len(rel["tweet"]) > 60 else rel["tweet"],
            "Reliability"  : rel["sentiment"],
            "Reasoning"    : rea["sentiment"],
            "Match"        : match
        })

    df = pd.DataFrame(rows)

    # ── Print table ───────────────────────────────────────────────────────────
    print("\n── Side-by-Side Comparison ───────────────────────────────────────────")
    print(df.to_string(index=False))

    # ── Summary stats ─────────────────────────────────────────────────────────
    total    = len(rows)
    matches  = sum(1 for r in rows if r["Match"] == "✅")
    mismatches = total - matches

    print(f"\n── Summary ────────────────────────────────────────────────────────────")
    print(f"  Total tweets   : {total}")
    print(f"  Agreements  ✅ : {matches}")
    print(f"  Disagreements ❌: {mismatches}")
    print(f"\n  Disagreements are usually sarcasm, irony, or ambiguous tweets.")
    print(f"  These are cases where Reasoning has the advantage.\n")

    return df


if __name__ == "__main__":
    run_comparison()