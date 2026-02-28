'''Approach_reliability.py
Model= llama-3.3-70b-versatile
Techniques:
    - Light tweet preprocessing   → remove noise before LLM
    - Few-shot prompting          → anchors model to a pattern
    - Strict output format        → only returns the label
    - Temperature = 0             → deterministic, no randomness
    - max_tokens = 10             → forces a short clean response
    
    '''
    
# importing libraries 
import os 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from preprocessing import clean_tweets

load_dotenv()

# initialize the LLM Model
def load_model()-> ChatGroq:
    model =ChatGroq(
        api_key=os.getenv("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"),
        model="llama-3.1-8b-instant",
        temperature=0,
        max_tokens=30
    )
    return model


# Add the Few Shot Reliability prompt
def build_reliability_prompt(tweet:str)->str:
    prompt= f"""Classify the sentiment of the following tweet as Positive, Negative, or Neutral.
You are a Sentiment analysis expert. you will have a tweet as an input and you will classify the sentiment of
tweet, if they are happy then its Positive, sad the its Negative, if they are just stating a fact then its Neutral.

Examples:
Tweet:"I Love this product, i made all of my family buy it ."
Sentiment: Positive

Tweet:"This Ridiculous, I will never buy this again!!"
Sentiment: Negative

Tweet:"This product is ok, not bad but not great either."
Sentiment: Neutral

Tweet:"I just Finish my work and i am going home"
Sentiment: Neutral

Now Classify
Tweet:"{tweet}"
Sentiment: """

    return prompt
    


# Run on a single tweet
def analysis_reliability(tweet:str, model: ChatGroq)->str:
    # clean the tweet
    tweet = clean_tweets(tweet)
    # create the prompt with the cleaned tweet
    prompt = build_reliability_prompt(tweet)
    # get the response from the model
    response = model.invoke(prompt)
    # clean and validate the response
    text = response.content.strip()
    
    #  Search anywhere in the response for the label
    # handles cases where model adds extra words
    text_lower = text.lower()
    if "positive" in text_lower:
        return "Positive"
    elif "negative" in text_lower:
        return "Negative"
    elif "neutral" in text_lower:
        return "Neutral"
    else:
        return "Neutral"   # true fallback


# run on a list of tweets
def run_reliability(tweets:list, model: ChatGroq)->list:
    results = []
    for tweet in tweets:
        label = analysis_reliability(tweet, model)
        results.append({
            "Tweet": tweet,
            "Sentiment": label,
            "approach" : "Reliability",
            "model"    : "llama-3.3-70b-versatile"
        })
    return results



# Quick test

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
    results = run_reliability(test_tweets, llm)

    print("\n── Reliability Approach (llama-3.1-8b-instant) ───────────────")
    for r in results:
        print(f"  [{r['Sentiment']:8}]  {r['Tweet']}")