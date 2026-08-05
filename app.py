import os
import streamlit as st
import nltk

# Define um diretório local seguro para os dados do NLTK no Render
nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
os.makedirs(nltk_data_dir, exist_ok=True)
if nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(nltk_data_dir)

# Faz o download explícito dos recursos necessários no diretório local
@st.cache_resource
def download_nltk_resources():
    for resource in ['vader_lexicon', 'punkt', 'punkt_tab', 'stopwords']:
        nltk.download(resource, download_dir=nltk_data_dir, quiet=True)

download_nltk_resources()

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from deep_translator import GoogleTranslator

# Configurações iniciais de análise
stop_words = set(stopwords.words('portuguese'))
sia = SentimentIntensityAnalyzer()

# Interface da aplicação Streamlit
st.title("Analisador de Sentimentos (PT-BR)")

# Campo de texto para o usuário
texto_pt = st.text_area("Digite seu texto em português:")

# Botão de execução
if st.button("Analisar Sentimento"):
    if texto_pt.strip():
        # Tokenização e remoção de stopwords
        tokenizacao = word_tokenize(texto_pt)
        filtered_text = [word for word in tokenizacao if word.lower() not in stop_words]
        
        # Tradução para o inglês para análise no VADER
        texto_en = GoogleTranslator(source='pt', target='en').translate(texto_pt)
        
        # Pontuação de sentimento
        scores = sia.polarity_scores(texto_en)
        compound = scores['compound']
        neg = scores['neg']
        posi = scores['pos']
        neutralidade = scores['neu']

        # Classificação do resultado
        if compound >= 0.05:
            label = "Positivo 🟢"
        elif compound <= -0.05:
            label = "Negativo 🔴"
        else:
            label = "Neutro ⚪"
            
        # Exibição dos resultados
        st.write(f"**Resultado:** {label}")
        st.write('Positivo:', posi)
        st.write('Negativo:', neg)
        st.write('Neutro:', neutralidade)
        st.write(f"**Pontuação Compound:** {compound}")

        st.subheader('FATIAMENTO')
        st.write(tokenizacao)

        st.subheader('STOP WORDS (Texto Filtrado)')
        st.write(filtered_text)  
 
    else:
        st.warning("Por favor, insira um texto para análise.")
