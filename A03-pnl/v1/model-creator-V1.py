#--------------------------------------------------------------------------------------------------
#ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
#--------------------------------------------------------------------------------------------------
import pandas as pd #ferramenta para trabalhar com tabelas
from sklearn.naive_bayes import MultinomialNB
import spacy #biblioteca(lib) para trabalhar com Processamento de linguagem natural
import joblib #lib para exportar e importar modelos de machine learning
from sklearn.feature_extraction.text import TfidfVectorizer #tf-idf transforma palavras em números
from sklearn.pipeline import make_pipeline #conecta os fluxos do processamento
from sklearn.model_selection import train_test_split #divide os dados de teste e dados de treino
from sklearn.metrics import classification_report #gera um relatório com o desempenho da classificação do modelo

#--------------------------------------------------------------------------------------------------
#ETAPA 2: CARREGAMENTO DO DATASET
#--------------------------------------------------------------------------------------------------
print("carregando dataset...")
df = pd.read_csv("dataset_chamados_com_responsavel.csv") #lê o arquivo de chamados

print(df.columns.tolist()) #mostra as colunas do dataset
print(df['categoria'].value_counts()) #conta quantos chamados existem em cada categoria
print(df.groupby('categoria')['responsável'].value_counts()) #conta quantos chamados cada profissional atende em cada categoria

#--------------------------------------------------------------------------------------------------
#ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
#--------------------------------------------------------------------------------------------------
nlp = spacy.load("pt_core_news_sm") #carrega o modelo de linguagem spacy treinado para entender a lingua portuguesa

#--------------------------------------------------------------------------------------------------
#ETAPA 4: PRE-PROCESSAMENTO DE TEXTOS
#--------------------------------------------------------------------------------------------------
def preproc(texto):
    doc = nlp(texto)

    return " ".join([
        token.lemma_.lower() #retorna todas as palavras para forma base (singular infinitivo) e deixa todas as letras minúsculas
        for token in doc
        if not token.is_punct #ignora todos os sinais de pontuação
    ])
# Os computadores estão funcionando"
#token.lema -> O computador estar funcionar!
#_.lower() -> o computador estar funcionar!
#if not token.is_punct -> o computador estar funcionar

print("processando chamados, pode levar alguns segundos")

df['texto-preproc'] = df['texto'].apply(preproc)
#aplica a função preproc na coluna "texto" do dataset_chamados_com_responsavel.csv e salva os textos pé-processados numa coluna nova chamada "texto-preproc"

#--------------------------------------------------------------------------------------------------
#ETAPA 5: DIVISÃO DOS DADOS EM TREINO E TESTE
#--------------------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['texto-preproc'],
    df['categoria'],
    test_size=0.2,
    random_state=42 #fixa o sorteio para o model-audit.py usar os mesmos dados de teste
)
#divide os dados em dois grupos: X são os textos da coluna "texto" e y os dados de "categoria", eles são divididos em treino (80%) e teste (20%) do modelo de ML

#mesma divisão para o segundo modelo, agora com os dados de "responsável"
X_train_resp, X_test_resp, y_train_resp, y_test_resp = train_test_split(
    df['texto-preproc'],
    df['responsável'],
    test_size=0.2,
    random_state=42
)

#--------------------------------------------------------------------------------------------------
#ETAPA 6: CRIAÇÃO DO PIPELINE DE MACHINE LEARNING E TREINAMENTO DO MODELO
#--------------------------------------------------------------------------------------------------
model_pipeline = make_pipeline(
    TfidfVectorizer(), #converte o texto pre-processado em uma matriz númerica
    MultinomialNB() #recebe os números gerados pelo Tf-idf e aprende a relacionar os padrões com as categorias
)
model_pipeline.fit(X_train,y_train) #treinamento do modelo

#mesmo pipeline para o segundo modelo, que identifica o profissional responsável
model_pipeline_resp = make_pipeline(
    TfidfVectorizer(),
    MultinomialNB()
)
model_pipeline_resp.fit(X_train_resp,y_train_resp) #treinamento do segundo modelo

#--------------------------------------------------------------------------------------------------
#ETAPA 7: SALVAMENTO DOS MODELOS TREINADOS
#--------------------------------------------------------------------------------------------------

joblib.dump(model_pipeline,"modelo_triagem_categoria_V1.pkl")
joblib.dump(model_pipeline_resp,"modelo_triagem_responsavel_V1.pkl")

#--------------------------------------------------------------------------------------------------
#ETAPA 8: TESTE DOS MODELOS COM UM CHAMADO NOVO
#--------------------------------------------------------------------------------------------------
chamado = "O servidor de arquivos está fora do ar" 
chamado_preproc = preproc(chamado) #o chamado novo passa pelo mesmo pré-processamento do treino

print("chamado:", chamado)
print("categoria:", model_pipeline.predict([chamado_preproc])[0])
print("profissional recomendado:", model_pipeline_resp.predict([chamado_preproc])[0])

