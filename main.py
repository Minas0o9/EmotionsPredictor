from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
#essential libraries
texts = [
    "I am so happy today!",
    "This is terrible, I hate it.",
    "I feel sad and lonely.",
    "That was amazing surprize!",
    "I am very angry right now.",
    "I am scared of the dark.",
    "You make me laugh so much.",
    "I'm dissapointd and upset."
]
labels = [
    "joy",
    "anger",
    "sadness",
    "surprise",
    "anger",
    "fear",
    "joy",
    "sadness"
]
#database
vectorizer = TfidfVectorizer()#database@ vectracnum enq vor komp@ iran haskana
X = vectorizer.fit_transform(texts)#vectoracrac baber@ 'dasavorum' enq @st karevorutyan(shat handipox barer@ karevor chen ev hakarak@)
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.25)#dasavoreluc heto arden sarqum enq testavorman u sovorelu nyuter@

model = LogisticRegression()
model.fit(X_train, y_train)#train enq anum

y_pred = model.predict(X_test)#testavorum enq

print("Report")
print(classification_report(y_test, y_pred))

new_text = ["I'm feeling wonderful today!"]
X_new = vectorizer.transform(new_text)
print("\n Input:", new_text[0])
print("Predicted emotion:", model.predict(X_new)[0])