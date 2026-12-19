#--------------------------------------------------------------------------------------------------
#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
#--------------------------------------------------------------------------------------------------
import pandas as pd #ferramenta para trabalhar com tabelas
import spacy #biblioteca(lib) para trabalhar com Processamento de linguagem natural
import joblib #lib para exportar e importar modelos de machine learning
import matplotlib.pyplot as plt #lib para gerar gráficos
from sklearn.model_selection import train_test_split #divide os dados de teste e dados de treino
from sklearn.model_selection import GroupKFold, cross_val_predict #testam o modelo com descrições que ele nunca viu
from sklearn.metrics import accuracy_score #calcula a porcentagem de acertos
from sklearn.metrics import classification_report #gera um relatório com o desempenho da classificação do modelo
from sklearn.metrics import ConfusionMatrixDisplay #gera a imagem da matriz de confusão

#--------------------------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET E DOS MODELOS TREINADOS
#--------------------------------------------------------------------------------------------------
print("carregando dataset e modelos...")
df = pd.read_csv("dataset_chamados_com_responsavel.csv") #lê o arquivo de chamados
modelo_categoria = joblib.load("modelo_triagem_categoria_V1.pkl") #modelos criados pelo model-creator-V1.py
modelo_responsavel = joblib.load("modelo_triagem_responsavel_V1.pkl")

#--------------------------------------------------------------------------------------------------
#ETAPA 3: PRE-PROCESSAMENTO DE TEXTOS (igual ao model-creator-V1.py)
#--------------------------------------------------------------------------------------------------
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem spacy treinado para entender a lingua portuguesa

def preproc(texto):
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower() #retorna todas as palavras para forma base (singular infinitivo) e deixa todas as letras minúsculas
        for token in doc
        if not token.is_punct #ignora todos os sinais de pontuação
    ])

print("processando chamados, pode levar alguns segundos")

df['texto-preproc'] = df['texto'].apply(preproc)

#--------------------------------------------------------------------------------------------------
#ETAPA 4: SEPARAÇÃO DOS DADOS DE TESTE
#--------------------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['categoria'],
    test_size=0.2,
    random_state=42
)

X_train_resp, X_test_resp, y_train_resp, y_test_resp = train_test_split(
    df['texto-preproc'],
    df['responsável'],
    test_size=0.2,
    random_state=42
)
#mesma divisão do model-creator-V1.py: os dados de teste são os 600 chamados que ficaram fora do treino

#--------------------------------------------------------------------------------------------------
#ETAPA 5: PREVISÕES, COMPARAÇÃO E ACURÁCIA
#--------------------------------------------------------------------------------------------------
prev_categoria = modelo_categoria.predict(X_test) #previsões dos dois modelos para os dados de teste
prev_responsavel = modelo_responsavel.predict(X_test_resp)

print("erros de categoria:", (prev_categoria != y_test).sum()) #compara o previsto com o real e conta as diferenças
print("erros de responsável:", (prev_responsavel != y_test_resp).sum())
print(f"acurácia da categoria: {accuracy_score(y_test, prev_categoria):.1%}")
print(f"acurácia do responsável: {accuracy_score(y_test_resp, prev_responsavel):.1%}")

#--------------------------------------------------------------------------------------------------
#ETAPA 6: MATRIZES DE CONFUSÃO
#--------------------------------------------------------------------------------------------------
#linhas = realidade, colunas = previsão do modelo; os acertos ficam na diagonal
ConfusionMatrixDisplay.from_predictions(y_test, prev_categoria, cmap="Blues", xticks_rotation=25)
plt.title("Matriz de confusão - Categoria")
plt.savefig("matriz_categoria.png", bbox_inches="tight")

ConfusionMatrixDisplay.from_predictions(y_test_resp, prev_responsavel, cmap="Blues", xticks_rotation=25)
plt.title("Matriz de confusão - Responsável")
plt.savefig("matriz_responsavel.png", bbox_inches="tight")

#--------------------------------------------------------------------------------------------------
#ETAPA 7: ANÁLISE DAS DIFICULDADES COM DESCRIÇÕES INÉDITAS
#--------------------------------------------------------------------------------------------------
#as descrições se repetem na base, então o teste acima só tem frases que o modelo já viu no treino e não mostra dificuldade
#aqui os modelos são treinados de novo em 5 rodadas, e cada descrição é prevista sem ter participado do treino
grupos = df['texto-preproc'] #chamados com a mesma descrição ficam sempre juntos, no treino ou no teste
df['prev-categoria'] = cross_val_predict(modelo_categoria, df['texto-preproc'], df['categoria'], groups=grupos, cv=GroupKFold(5))
df['prev-responsavel'] = cross_val_predict(modelo_responsavel, df['texto-preproc'], df['responsável'], groups=grupos, cv=GroupKFold(5))

ineditas = df.drop_duplicates('texto') #conta cada descrição uma vez só
print("\ndesempenho com descrições inéditas:")
print(classification_report(ineditas['categoria'], ineditas['prev-categoria']))
print(classification_report(ineditas['responsável'], ineditas['prev-responsavel']))

erros = ineditas[ineditas['categoria'] != ineditas['prev-categoria']]
print("descrições com categoria errada:")
print(erros[['texto', 'categoria', 'prev-categoria', 'prev-responsavel']].to_string(index=False))

#--------------------------------------------------------------------------------------------------
#RESPOSTA ATIVIDADE - Etapa 5 (avaliação dos modelos)
#--------------------------------------------------------------------------------------------------
#Previsões e comparação: nos 600 chamados de teste, os dois modelos acertaram todas as categorias e todos os responsáveis registrados no dataset.
#Acurácia: 100% na categoria e 100% no responsável.
#Matrizes de confusão: todos os valores estão na diagonal, ou seja, nenhum erro (matriz_categoria.png e matriz_responsavel.png).
#Maior dificuldade: só aparece com descrições inéditas. A categoria mais difícil é Hardware e o profissional é Bruno Lima (8 acertos em 11 descrições). Depois vêm Acesso e Ana Souza (20 em 21).
#Limitações: o resultado de 100% é otimista, porque a base tem só 94 descrições diferentes e todas as do teste também estavam no treino.
#Com descrições inéditas, os modelos acertam 90 das 94 (96%). Os 4 erros são frases com palavras que quase não aparecem em outros chamados, como "Notebook superaquecendo".
#Essas 4 descrições são as mais repetidas da base (587 dos 3000 chamados). Para melhorar, o ideal é treinar com descrições mais variadas, principalmente de Hardware.
