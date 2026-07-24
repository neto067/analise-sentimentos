from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd
import spacy

from scipy.sparse import hstack

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# CAMINHOS
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

arquivo_treino = DATA_DIR / "B2W_10000_70.csv"
arquivo_teste = DATA_DIR / "B2W_10000_30.csv"

# LEITURA DOS DADOS
treino = pd.read_csv(arquivo_treino)
teste = pd.read_csv(arquivo_teste)

print(f"Treinamento: {len(treino)} avaliações")
print(f"Teste: {len(teste)} avaliações")

# CLASSE DE SENTIMENTO
def sentimento(nota):

    return "positivo" if nota >= 3 else "negativo"


treino["sentimento"] = treino["overall_rating"].apply(sentimento)
teste["sentimento"] = teste["overall_rating"].apply(sentimento)

# PRÉ-PROCESSAMENTO
nlp = spacy.blank("pt")

stopwords = nlp.Defaults.stop_words.union(
    ENGLISH_STOP_WORDS
)


def preprocessar(texto):

    texto = str(texto).lower()

    texto = re.sub(r"http\S+|www\S+", "", texto)
    texto = re.sub(r"\d+", "", texto)
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    doc = nlp.make_doc(texto)

    palavras = [

        token.text

        for token in doc

        if token.is_alpha
        and token.text not in stopwords
        and len(token.text) > 2

    ]

    return " ".join(palavras)


for coluna in ["review_title", "review_text"]:

    treino[coluna] = treino[coluna].fillna("").apply(preprocessar)
    teste[coluna] = teste[coluna].fillna("").apply(preprocessar)

# TF-IDF
vectorizer_title = TfidfVectorizer(
    min_df=3,
    max_df=0.80,
    ngram_range=(1, 2)
)

vectorizer_text = TfidfVectorizer(
    min_df=3,
    max_df=0.80,
    ngram_range=(1, 2)
)

X_train_title = vectorizer_title.fit_transform(
    treino["review_title"]
)

X_train_text = vectorizer_text.fit_transform(
    treino["review_text"]
)

X_test_title = vectorizer_title.transform(
    teste["review_title"]
)

X_test_text = vectorizer_text.transform(
    teste["review_text"]
)

# CONCATENAÇÃO DAS FEATURES
X_train = hstack((X_train_title, X_train_text))
X_test = hstack((X_test_title, X_test_text))

y_train = treino["sentimento"]
y_test = teste["sentimento"]

# MODELO
modelo = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

print("\nTreinando modelo...\n")

modelo.fit(X_train, y_train)

# PREDIÇÃO
predicoes = modelo.predict(X_test)

teste["predicao"] = predicoes

# MÉTRICAS
accuracy = accuracy_score(y_test, predicoes)

relatorio = classification_report(
    y_test,
    predicoes
)

matriz = confusion_matrix(
    y_test,
    predicoes
)

print(f"Acurácia: {accuracy:.4f}")

print("\nRelatório de Classificação:\n")

print(relatorio)

print("\nMatriz de Confusão:\n")

print(matriz)

# SALVANDO RELATÓRIO
with open(
    RESULTS_DIR / "classification_report_ml.txt",
    "w",
    encoding="utf-8"
) as arquivo:

    arquivo.write(relatorio)

# MATRIZ DE CONFUSÃO
disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Negativo", "Positivo"]
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Matriz de Confusão - Logistic Regression")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix_ml.png",
    dpi=300
)

plt.close()

# SALVANDO PREDIÇÕES
teste[
    [
        "review_title",
        "review_text",
        "overall_rating",
        "sentimento",
        "predicao"
    ]
].to_csv(
    RESULTS_DIR / "predicoes_ml.csv",
    index=False,
    encoding="utf-8-sig"
)

# FIM
print("\nArquivos gerados:")

print("- results/classification_report_ml.txt")
print("- results/confusion_matrix_ml.png")
print("- results/predicoes_ml.csv")