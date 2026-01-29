from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn import metrics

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

labels = [
    # Tecnologia
    "tecnologia", "tecnologia", "tecnologia", "tecnologia",
    "tecnologia", "tecnologia", "tecnologia", "tecnologia",
    "tecnologia", "tecnologia", "tecnologia", "tecnologia",

    # Domésticos
    "domésticos", "domésticos", "domésticos", "domésticos",
    "domésticos", "domésticos", "domésticos", "domésticos",
    "domésticos", "domésticos", "domésticos", "domésticos",

    # Comida
    "comida", "comida", "comida", "comida",
    "comida", "comida", "comida", "comida",
    "comida", "comida", "comida", "comida"
]


X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)

model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
predicted_labels = model.predict(X_test)

print(metrics.classification_report(y_test, predicted_labels, zero_division=0))

new_texts = ["Eu preciso aprender Python", "A pizza está deliciosa"]
new_labels_predicted = model.predict(new_texts)
print(new_labels_predicted)