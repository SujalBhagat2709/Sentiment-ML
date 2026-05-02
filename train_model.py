from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from data_preprocess import load_data

def train():
    
    df = load_data()
    
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["text"])
    
    model = LogisticRegression()
    model.fit(X, df["label"])
    
    return model, vectorizer


if __name__ == "__main__":
    
    model, vectorizer = train()
    
    test = ["I love this"]
    X_test = vectorizer.transform(test)
    
    print("Prediction:", model.predict(X_test))