import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("1. Loading dataset...")
# Load the dataset (adjust column names if your CSV uses different names)
df = pd.read_csv('bbc_news_data.csv')

# Display the first few rows to verify it loaded correctly
print(df.head())

# Define features (X) and target labels (y)
# Replace 'text' and 'category' with your CSV column names if they differ
X = df['text'] 
y = df['category']

print("\n2. Splitting data into training and testing sets...")
# 80% of data for training the model, 20% for testing its accuracy
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n3. Converting text into numerical features using TF-IDF...")
# TF-IDF converts words into numerical importance scores
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n4. Training the Logistic Regression model...")
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

print("\n5. Evaluating the model...")
predictions = model.predict(X_test_tfidf)
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%\n")
print("Detailed Classification Report:")
print(classification_report(y_test, predictions))

print("\n6. Testing with a custom sample news headline/article...")
sample_news = ["SpaceX successfully launches a new rocket into orbit."]
sample_tfidf = vectorizer.transform(sample_news)
predicted_category = model.predict(sample_tfidf)[0]
print(f"Sample News: '{sample_news[0]}'")
print(f"Predicted Category: {predicted_category}")