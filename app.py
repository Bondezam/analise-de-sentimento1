import streamlit as st
import nltk
from deep_translator import GoogleTranslator

# Evita recarregar os pacotes do NLTK a cada interação
@st.cache_resource
def setup_nltk():
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)

setup_nltk()

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('portuguese'))
sia = SentimentIntensityAnalyzer()

# Interface da aplicação
st.title("Analisador de Sentimentos (PT-BR)")

# Campo para o usuário digitar o texto em português
texto_pt = st.text_area("Digite seu texto em português:")

# Botão de execução
if st.button("Analisar Sentimento"):
    if texto_pt.strip():
        tokenizacao = word_tokenize(texto_pt)
        filtered_text = [word for word in tokenizacao if word.lower() not in stop_words]
        
        # Traduz para o inglês para garantir precisão no VADER
        texto_en = GoogleTranslator(source='pt', target='en').translate(texto_pt)
        
        # Calcula a pontuação de sentimento
        scores = sia.polarity_scores(texto_en)
        compound = scores['compound']

        neg = scores['neg']
        posi = scores['pos']
        neutralidade = scores['neu']

        # Classifica com base na pontuação compound
        if compound >= 0.05:
            label = "Positivo 🟢"
        elif compound <= -0.05:
            label = "Negativo 🔴"
        else:
            label = "Neutro ⚪"
            
        # Exibe os resultados na tela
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
