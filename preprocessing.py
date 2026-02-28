import re 

def clean_tweets(tweets: str) -> str:
    '''Clean the tweets by removing URLs, mentions, hashtags, and special characters.'''
    
    # Remove URLs
    tweets= re.sub(r"http\S+|www\S+","",tweets)
    
    # Remove mentions
    tweets= re.sub(r"@\w+","",tweets)
    # Remove Hashtags but keeping the the hashtaged word 
    tweets=re.sub(r"#","",tweets)
    # Remove whitespace
    tweets= re.sub(r"\s+"," ",tweets).strip() 
    
    return tweets


if __name__ == "__main__":
    test_tweets = [
        "@Delta thanks for nothing!! flight delayed AGAIN 😤 check https://t.co/abc123 #WorstAirline",
        "Just watched #Inception again, still mind-blowing!! @Nolan is a genius 🎬",
        "www.example.com is down AGAIN, worst service ever @Support #Angry #Frustrated",
        "love this so much 😍😍 #Happy #Blessed @bestfriend",
    ]

    print("── Preprocessing Test ─────────────────────────────────")
    for tweet in test_tweets:
        cleaned = clean_tweets(tweet)
        print(f"\n  Raw    : {tweet}")
        print(f"  Cleaned: {cleaned}")
