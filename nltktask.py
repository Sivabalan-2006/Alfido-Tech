import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt


sia = SentimentIntensityAnalyzer() 
texts = [
    "I love working on Artificial Intelligence projects!",
    "This internship has been a wonderful learning experience.",
    "The model didn’t perform well, and I’m a bit disappointed.",
    "Today was an average day, nothing special.",
    "I am very happy with my progress in this internship!"
]
sentiments = []

for text in texts:
    sentiment = sia.polarity_scores(text)
    sentiments.append(sentiment['compound'])
    print(f"\nText: {text}")
    print(f"Sentiment Scores: {sentiment}")
    
    if sentiment['compound'] >= 0.05:
        print("Overall Sentiment: 😊 Positive")
    elif sentiment['compound'] <= -0.05:
        print("Overall Sentiment: 😞 Negative")
    else:
        print("Overall Sentiment: 😐 Neutral")

plt.figure(figsize=(8, 4))
bars = plt.bar(range(len(texts)), sentiments, color=['green' if s > 0.05 else 'red' if s < -0.05 else 'gray' for s in sentiments])

plt.title("Sentiment Analysis Results (VADER)")
plt.xlabel("Text Samples")
plt.ylabel("Compound Sentiment Score")
plt.xticks(range(len(texts)), [f"Text {i+1}" for i in range(len(texts))], rotation=45)
plt.ylim(-1, 1)
plt.axhline(0, color='black', linewidth=0.8)


for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.03, f"{height:.2f}", ha='center', fontsize=9)

plt.tight_layout()
plt.show()


print("\n------------------------------------------")
print("Try your own sentence for Sentiment Analysis!")
user_text = input("Enter a sentence: ")

user_sentiment = sia.polarity_scores(user_text)
print("\nYour Text Sentiment Scores:", user_sentiment)

if user_sentiment['compound'] >= 0.05:
    print("Overall Sentiment: 😊 Positive")
    color = 'green'
elif user_sentiment['compound'] <= -0.05:
    print("Overall Sentiment: 😞 Negative")
    color = 'red'
else:
    print("Overall Sentiment: 😐 Neutral")
    color = 'gray'

plt.bar(['Your Text'], [user_sentiment['compound']], color=color)
plt.title("Your Sentiment Result")
plt.ylabel("Sentiment Score (-1 to +1)")
plt.ylim(-1, 1)
plt.axhline(0, color='black', linewidth=0.8)
plt.show()
