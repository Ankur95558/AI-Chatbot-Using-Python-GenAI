import nltk
import numpy as np
import random
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('wordnet')

from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

corpus = """
Hello, I am an AI chatbot.
I can help you with questions related to AI, Python, and Machine Learning.
Artificial Intelligence is the simulation of human intelligence in machines.
Python is a popular programming language for AI and data science.
Machine learning is a subset of AI that enables systems to learn from data.
Generative AI creates new content like text, images, and audio.
"""

def LemTokens(tokens):
    return [lemmatizer.lemmatize(token) for token in tokens]

def LemNormalize(text):
    return LemTokens(
        nltk.word_tokenize(
            text.lower().translate(
                dict((ord(p), None) for p in string.punctuation)
            )
        )
    )

sent_tokens = nltk.sent_tokenize(corpus)

GREETING_INPUTS = ("hello", "hi", "hey")
GREETING_RESPONSES = ["Hi!", "Hello!", "Hey there!", "Greetings!"]

def greeting(sentence):
    for word in sentence.split():
        if word.lower() in GREETING_INPUTS:
            return random.choice(GREETING_RESPONSES)

def chatbot_response(user_input):
    sent_tokens.append(user_input)
    vectorizer = TfidfVectorizer(tokenizer=LemNormalize, stop_words='english')
    tfidf = vectorizer.fit_transform(sent_tokens)
    similarity = cosine_similarity(tfidf[-1], tfidf)
    idx = similarity.argsort()[0][-2]
    flat = similarity.flatten()
    flat.sort()
    req_tfidf = flat[-2]
    sent_tokens.pop()

    if req_tfidf == 0:
        return "Sorry, I didn't understand that."
    else:
        return sent_tokens[idx]

print("AI Chatbot: Hello! Type 'bye' to exit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == 'bye':
        print("AI Chatbot: Goodbye! Have a great day.")
        break
    if greeting(user_input):
        print("AI Chatbot:", greeting(user_input))
    else:
        print("AI Chatbot:", chatbot_response(user_input))
