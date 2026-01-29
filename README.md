# 🧠 Classificação e Modelagem de Tópicos em Textos com Python

Este projeto demonstra duas abordagens clássicas de **Processamento de
Linguagem Natural (NLP)** usando Python:

1.  **Classificação de textos supervisionada** com TF-IDF + Naive Bayes\
2.  **Modelagem de tópicos não supervisionada** usando LDA (Latent
    Dirichlet Allocation)

O objetivo é classificar e analisar textos simples em português,
divididos em categorias como **tecnologia**, **domésticos** e
**comida**.

------------------------------------------------------------------------

## 🚀 Funcionalidades

-   Classificação automática de textos
-   Avaliação do modelo com métricas (precision, recall, f1-score)
-   Predição de novas frases
-   Extração de tópicos latentes com LDA
-   Pré-processamento de texto com remoção de stopwords

------------------------------------------------------------------------

## 🛠️ Tecnologias Utilizadas

-   Python
-   scikit-learn
-   gensim
-   nltk
-   TF-IDF
-   Naive Bayes Multinomial
-   LDA (Latent Dirichlet Allocation)

------------------------------------------------------------------------

## 📦 Instalação

Instale as dependências com:

``` bash
pip install scikit-learn gensim nltk
```

Na primeira execução, o NLTK fará o download das stopwords em português
automaticamente.

------------------------------------------------------------------------

## ▶️ Como Funciona

### 1️⃣ Classificação de Textos (Supervisionada)

-   Vetorização dos textos com **TF-IDF**
-   Treinamento do modelo **Multinomial Naive Bayes**
-   Avaliação com `classification_report`
-   Predição de novos textos

Categorias: - tecnologia - domésticos - comida

------------------------------------------------------------------------

### 2️⃣ Modelagem de Tópicos (Não Supervisionada)

-   Tokenização e limpeza dos textos
-   Remoção de stopwords
-   Criação de dicionário e corpus
-   Treinamento do modelo **LDA**
-   Exibição dos tópicos encontrados

Cada tópico apresenta as palavras mais relevantes automaticamente.

------------------------------------------------------------------------

## 📊 Exemplos de Uso

-   Classificar frases automaticamente por assunto
-   Estudo de NLP e Machine Learning
-   Projetos acadêmicos
-   Demonstração prática de aprendizado supervisionado e não
    supervisionado

------------------------------------------------------------------------

## ⚠️ Observações

-   Dataset pequeno, focado em aprendizado e testes
-   Resultados podem variar conforme os textos
-   Ideal para fins educacionais e portfólio

------------------------------------------------------------------------

## 📌 Possíveis Melhorias

-   Aumentar o conjunto de dados
-   Usar modelos mais avançados (SVM, Random Forest)
-   Aplicar stemming ou lemmatization
-   Visualização gráfica dos tópicos
-   Interface web ou API
