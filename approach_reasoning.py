'''approach_reasoning.py
Model: qwen/qwen3-32b
This approach uses a reasoning prompt to classify the sentiment of tweets. 
The model is asked to analyze the tweet and determine if it is positive, negative, or neutral based on the content. 
The prompt provides examples of tweets and their corresponding sentiments to guide the model in making its classification.

Techniques:
    - Light tweet preprocessing   → remove noise before LLM
    - Chain-of-Thought (CoT)      → step by step reasoning
    - Sarcasm/irony detection     → explicitly asked in prompt
    - Temperature = 0.3           → expressive but controlled
    - Structured final answer     → reasoning + label together
'''

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from preprocessing import clean_tweets

load_dotenv()

# initialize the LLM Model
def load_model()->ChatGroq:
    model = ChatGroq(
        api_key = os.getenv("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"),
        model_name = "qwen/qwen3-32b",
        temperature = 0.3,
        max_tokens = 500
    ) 
    return model


# Add the chain of thought prompt for reasoning
def build_reasoning_prompt(tweet:str)->str:
    prompt=f""" You are a Sentiment analysis expert. read the input tweets carefully and analyze the person
    who wrote the tweet feeling from the meaning of the tweet.
    
    Tweet {tweet}
    
    Think through it Carefully and step by step:
    1- what is he/she talking about?
    2- what is the emotion behind the tweet(anger, joy, sarcasm, frustration, excitement)?
    3- Are there any mixed signals, irony, or sarcasm that could flip the sentiment?
    4- Based on the overall message, what is the final sentiment?

    End your response with this exact line:
    Sentiment: [Positive/Negative/Neutral] """
    return prompt

# prase the output to extract the sentiment label
def parse_label(reasoning_text:str)->str:
    lines = reasoning_text.strip().splitlines()
    for line in reversed(lines):
        line = line.strip()
        if "Final Sentiment:" in line:
            # Extract just the label after the colon
            label = line.split("final Sentiment:")[-1].strip()
            # Clean brackets if present: [Positive] → Positive
            label = label.strip("[]").strip()
            return label
    return "Neutral"  # default if not found



# Run on a single tweet
def analysis_reasoning(tweet:str, model: ChatGroq)->str:
    # clean the tweet
    tweet = clean_tweets(tweet)
    # build the reasoning prompt
    prompt = build_reasoning_prompt(tweet)
    # get full reasoning + label from the model
    response = model.invoke(prompt)
    full_text = response.content.strip()
    # prase the output to extract the sentiment label
    label = parse_label(full_text)

    return {
        "tweet"    : tweet,
        "reasoning": full_text,
        "sentiment": label,
        "approach" : "Reasoning",
        "model"    : "qwen/qwen3-32b"
    }



# Run on multiple tweets and print results
def run_reasoning(tweets: list, llm: ChatGroq) -> list:
    results = []
    for tweet in tweets:
        result = analysis_reasoning(tweet, llm)
        results.append(result)
    return results


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_tweets = [
        "I love the new update, everything works perfectly!",
        "Worst customer service ever. Never buying again.",
        "Heading to the gym after work.",
        "Oh great, another Monday morning meeting...",      # sarcasm
        "Not bad I guess, could be better.",                # ambiguous
        "@Delta thanks for nothing!! #WorstAirline 😤",    # raw tweet with noise
    ]

    llm     = load_model()
    results = run_reasoning(test_tweets, llm)

    print("\n── Reasoning Approach (qwen/qwen3-32b) ─")
    for r in results:
        print(f"\nTweet: {r['tweet']}")
        print(f"Reasoning:\n{r['reasoning']}")
        print(f"Final Label: {r['sentiment']}")
        print("─" * 55)