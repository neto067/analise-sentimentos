from pathlib import Path
import re

import matplotlib.pyplot as plt
import pandas as pd
from unidecode import unidecode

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

arquivo = DATA_DIR / "B2W_10000_30.csv"

# LEITURA DA BASE
teste = pd.read_csv(arquivo)

# CLASSE DE SENTIMENTO
def sentimento(nota):
    return "positivo" if nota >= 3 else "negativo"


teste["sentimento"] = teste["overall_rating"].apply(sentimento)

# LÉXICO POSITIVO
positivas = {
    "bom": 1,
    "boa": 1,
    "otimo": 2,
    "otima": 2,
    "excelente": 3,
    "perfeito": 3,
    "perfeita": 3,
    "maravilhoso": 3,
    "maravilhosa": 3,
    "gostei": 2,
    "adorei": 3,
    "amei": 3,
    "recomendo": 2,
    "funciona": 2,
    "funcionando": 2,
    "rapido": 1,
    "rapida": 1,
    "qualidade": 1,
    "feliz": 2,
    "satisfeito": 2,
    "satisfeita": 2,
    "fantastico": 3,
    "fantastica": 3,
    "eficiente": 2,
    "original": 2,
    "bonito": 1,
    "bonita": 1,
    "surpreendeu": 2,
    "confiavel": 2
}

# LÉXICO NEGATIVO
negativas = {
    "ruim": 1,
    "pessimo": 3,
    "pessima": 3,
    "horrivel": 3,
    "defeito": 2,
    "problema": 2,
    "problemas": 2,
    "quebrado": 3,
    "quebrada": 3,
    "estragado": 3,
    "estragada": 3,
    "erro": 2,
    "atraso": 2,
    "demora": 2,
    "demorou": 2,
    "cancelado": 3,
    "cancelada": 3,
    "devolucao": 2,
    "troca": 1,
    "reembolso": 2,
    "odiei": 3,
    "fraco": 2,
    "fraca": 2,
    "lento": 2,
    "lenta": 2,
    "enganado": 2,
    "decepcionado": 3,
    "insatisfeito": 3,
    "insatisfeita": 3,
    "defeituoso": 3
}

# BIGRAMAS
bigramas_positivos = {
    "muito bom",
    "muito boa",
    "super recomendo",
    "vale pena",
    "chegou antes",
    "excelente produto",
    "otima qualidade",
    "bom produto",
    "produto excelente",
    "entrega rapida",
    "funciona perfeitamente",
    "gostei muito"
}

bigramas_negativos = {
    "nao gostei",
    "nao recomendo",
    "nao funciona",
    "nao funcionou",
    "muito ruim",
    "produto ruim",
    "produto pessimo",
    "veio quebrado",
    "chegou quebrado",
    "entrega atrasada",
    "demorou muito",
    "produto defeito",
    "veio errado"
}

# MODIFICADORES
negacoes = {
    "nao",
    "nunca",
    "jamais"
}

intensificadores = {
    "muito",
    "super",
    "bem",
    "extremamente"
}

# ANÁLISE LÉXICA
def analise_lexica(texto):

    texto = str(texto).lower()
    texto = unidecode(texto)

    texto = re.sub(r"[^a-z0-9\s]", " ", texto)

    tokens = texto.split()

    score = 0

    # Bigramas

    for i in range(len(tokens) - 1):

        bigrama = tokens[i] + " " + tokens[i + 1]

        if bigrama in bigramas_positivos:
            score += 3

        elif bigrama in bigramas_negativos:
            score -= 3

    # Unigramas

    i = 0

    while i < len(tokens):

        token = tokens[i]

        # Negação

        if token in negacoes and i + 1 < len(tokens):

            prox = tokens[i + 1]

            if prox in positivas:
                score -= positivas[prox] + 1
                i += 2
                continue

            elif prox in negativas:
                score += negativas[prox] + 1
                i += 2
                continue

        # Intensificador

        if token in intensificadores and i + 1 < len(tokens):

            prox = tokens[i + 1]

            if prox in positivas:
                score += positivas[prox] + 1
                i += 2
                continue

            elif prox in negativas:
                score -= negativas[prox] + 1
                i += 2
                continue

        # Palavras isoladas

        if token in positivas:
            score += positivas[token]

        elif token in negativas:
            score -= negativas[token]

        i += 1

    return "positivo" if score >= 0 else "negativo"

# PREDIÇÃO
teste["predicao"] = teste["review_text"].apply(analise_lexica)

# MÉTRICAS
accuracy = accuracy_score(teste["sentimento"],teste["predicao"])

relatorio = classification_report(teste["sentimento"],teste["predicao"])

matriz = confusion_matrix(teste["sentimento"],teste["predicao"])

print(f"\nAcurácia: {accuracy:.4f}")

print("\nRelatório de Classificação:")
print(relatorio)

print("\nMatriz de Confusão:")
print(matriz)

# SALVANDO RESULTADOS
with open(
    RESULTS_DIR / "classification_report_lexico.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(relatorio)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=["Negativo", "Positivo"]
)

disp.plot()

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix_lexico.png",
    dpi=300
)

plt.close()

teste.to_csv(
    RESULTS_DIR / "predicoes_lexico.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivos gerados:")
print("- results/classification_report_lexico.txt")
print("- results/confusion_matrix_lexico.png")
print("- results/predicoes_lexico.csv")