import joblib



import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

model = joblib.load("fake_news_model.pkl")

tfidf = joblib.load("tfidf_vectorizer.pkl")

print("Model loaded successfully!")



def predict_news(news):
    transformed_text = tfidf.transform([news])

    prediction = model.predict(transformed_text)

    if prediction[0] == 0:
        print("Prediction: FAKE NEWS")
    else:
        print("Prediction: REAL NEWS")


stop_words = set(stopwords.words('english'))
stop_words = stop_words - {'not', 'no', 'never'}

ps = PorterStemmer()


def preprocess_text(text):
    text = text.lower()

    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    text = re.sub(r'<.*?>', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()

    words = [word for word in words if word not in stop_words]

    

    return " ".join(words)



    def predict_news(news):

        cleaned_text = preprocess_text(news)

        transformed_text = tfidf.transform([cleaned_text])

        prediction = model.predict(transformed_text)

        if prediction[0] == 0:
            print("Prediction: FAKE NEWS")
        else:
            print("Prediction: REAL NEWS")


print("Fake label:", 0)
print("Real label:", 1)

print("Number of TF-IDF features:", len(tfidf.get_feature_names_out()))

print("Prediction for empty text:", model.predict(tfidf.transform([""]))[0])



news = input("Enter a news article: ")

predict_news(news)


test_articles = [
    "The Earth revolves around the Sun.",
    "The government announced a new infrastructure programme.",
    "The president met the prime minister to discuss economic development.",
    "Scientists discovered a new species of marine life."
]

for article in test_articles:
    cleaned = preprocess_text(article)
    vector = tfidf.transform([cleaned])

    print("\nArticle:", article)
    print("Cleaned:", cleaned)
    print("Non-zero TF-IDF features:", vector.nnz)
    print("Prediction:", model.predict(vector)[0])
    print("SVM decision score:", model.decision_function(vector)[0])


print("\n--- Testing on actual test dataset ---")

