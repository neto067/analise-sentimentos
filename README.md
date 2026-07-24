# Análise de Sentimentos em Avaliações de Produtos

## Descrição

Este projeto foi desenvolvido para a disciplina de Inteligência Artificial com o objetivo de implementar e comparar duas abordagens para classificação binária de sentimentos em avaliações de produtos.

As avaliações são classificadas em:

- Positivo
- Negativo

A base utilizada é composta por avaliações da B2W, contendo o texto da avaliação e a nota atribuída pelo consumidor.

---

## Objetivos

O projeto contempla os seguintes requisitos:

- Implementar análise de sentimentos utilizando pelo menos um algoritmo de Aprendizado de Máquina supervisionado;
- Implementar análise de sentimentos utilizando um analisador léxico, sem treinamento de modelos;
- Comparar os resultados obtidos pelas duas abordagens.

---

## Estrutura do Projeto

```
analise-sentimentos/
│
├── data/
│   └── B2W_10000_30.csv
│
├── results/
│   ├── classification_report_ml.txt
│   ├── classification_report_lexico.txt
│   ├── confusion_matrix_ml.png
│   ├── confusion_matrix_lexico.png
│   ├── predicoes_ml.csv
│   └── predicoes_lexico.csv
│
├── src/
│   ├── Machine_learning.py
│   └── Lexical_analyzers.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Tecnologias Utilizadas

- Python 3
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Unidecode

---

## Instalação

Clone o repositório:

```bash
git clone <url-do-repositorio>
```

Acesse a pasta:

```bash
cd analise-sentimentos
```

Crie o ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente.

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

CMD:

```cmd
.venv\Scripts\activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

---

# Abordagem 1 — Aprendizado de Máquina

Foi utilizado um algoritmo supervisionado para classificação automática das avaliações.

Fluxo:

- Pré-processamento dos textos;
- Vetorização utilizando TF-IDF;
- Treinamento do classificador;
- Predição;
- Avaliação utilizando:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Matriz de Confusão

Execução:

```bash
python src/Machine_learning.py
```

---

# Abordagem 2 — Analisador Léxico

A classificação é realizada sem treinamento de modelos.

O algoritmo utiliza:

- Léxico de palavras positivas;
- Léxico de palavras negativas;
- Bigramas;
- Tratamento de negações;
- Intensificadores;
- Normalização do texto com Unidecode.

Execução:

```bash
python src/Lexical_analyzers.py
```

---

## Resultados

Os scripts geram automaticamente:

- Relatório de classificação;
- Matriz de confusão;
- Arquivo CSV contendo as predições.

Todos os arquivos são salvos na pasta **results/**.

---

## Comparação das Abordagens

| Critério | Aprendizado de Máquina | Analisador Léxico |
|----------|------------------------|-------------------|
| Necessita treinamento | Sim | Não |
| Utiliza dados rotulados | Sim | Não |
| Facilidade de implementação | Média | Alta |
| Capacidade de generalização | Alta | Limitada |
| Dependência de vocabulário | Baixa | Alta |

O modelo supervisionado apresentou melhor desempenho geral na classificação das avaliações, enquanto o analisador léxico demonstrou uma solução simples e interpretável, porém mais limitada em textos complexos, ironias e variações linguísticas.
