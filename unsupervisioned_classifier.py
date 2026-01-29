import gensim
from gensim import corpora
from gensim.utils import simple_preprocess
import nltk
from nltk.corpus import stopwords

# Download de recursos
nltk.download('stopwords')

# Textos
texts = [
    # Tecnologia
    "Eu amo programar em Python",
    "Python é uma linguagem de programação",
    "Estou aprendendo a programar",
    "O curso de Python é ótimo",
    "Eu gosto de aprender novas linguagens de programação",
    "Quero trabalhar com desenvolvimento de software",
    "Estou estudando inteligência artificial",
    "Machine learning é muito interessante",
    "Programar em Python facilita a vida",
    "Estou fazendo um projeto usando Python",
    "Aprender lógica de programação é essencial",
    "Estou estudando programação orientada a objetos",

    # Domésticos
    "A máquina de lavar está quebrada",
    "Eu preciso consertar minha máquina de lavar",
    "O forno está quebrado",
    "A geladeira parou de funcionar",
    "Preciso de um técnico para consertar minha geladeira",
    "O conserto do micro-ondas foi caro",
    "Minha televisão não está ligando",
    "O ar-condicionado não está gelando",
    "A batedeira queimou",
    "O liquidificador parou de funcionar",
    "A lava-louças está com defeito",
    "O ventilador faz muito barulho",

    # Comida
    "Eu gosto de pizza",
    "Pizza é minha comida favorita",
    "Eu amo pizza de pepperoni",
    "A pizza de marguerita é deliciosa",
    "A pizza está muito saborosa",
    "Eu adoro comer hambúrguer",
    "Comida italiana é muito boa",
    "Hoje vou pedir pizza para o jantar",
    "Prefiro pizza com bastante queijo",
    "A lasanha estava deliciosa",
    "Comi um pastel muito bom",
    "Adoro experimentar comidas diferentes"
]

# Stopwords
stop_words = set(stopwords.words('portuguese'))

# Pré-processamento
processed_texts = [
    [word for word in simple_preprocess(text) if word not in stop_words]
    for text in texts
]

# Dicionário e corpus
dictionary = corpora.Dictionary(processed_texts)
corpus = [dictionary.doc2bow(text) for text in processed_texts]

# Modelo LDA

lda_model = gensim.models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=3,
    random_state=42,
    passes=15,
    alpha='auto',
    per_word_topics=True
)

# Tópicos encontrados
for idx, topic in lda_model.print_topics(num_words=6):
    print(f"Tópico {idx}: {topic}\n")
