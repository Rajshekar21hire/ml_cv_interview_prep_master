"""Tiny email classifier demo using TF-IDF and scikit-learn
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

texts = [
    'Win money now!!!',
    'Lowest price for Viagra',
    'Meeting at 10am tomorrow',
    'Project update attached',
    'You have been selected for a prize',
    'Let us schedule a call',
    'Cheap loans available',
    'Please review the attached document'
]
labels = [1,1,0,0,1,0,1,0]  # 1 = spam, 0 = ham

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42)

vec = TfidfVectorizer()
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

models = {
    'LogisticRegression': LogisticRegression(max_iter=200),
    'NaiveBayes': MultinomialNB()
}

for name, m in models.items():
    m.fit(Xtr, y_train)
    preds = m.predict(Xte)
    print('\nModel:', name)
    print(classification_report(y_test, preds))
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))
