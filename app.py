# app.py
import streamlit as st
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from deep_translator import GoogleTranslator
from nltk import word_tokenize
from nltk.corpus import stopwords



# Baixa o léxico de sentimentos do VADER
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt_tab')
nltk.download('stopwords')



stop_words = set(stopwords.words('portuguese'))





# Inicializa o analisador de sentimentos
sia = SentimentIntensityAnalyzer()


# Interface da aplicação
st.title("Analisador de Sentimentos (PT-BR)")


# Campo para o usuário digitar o texto em português
texto_pt = st.text_area("Digite seu texto em português:")



# Botão de execução
if st.button("Analisar Sentimento"):
    tokenizacao = nltk.word_tokenize(texto_pt)
    filtered_text = [word for word in tokenizacao if word not in stop_words]
    if texto_pt.strip():
        # Traduz para o inglês para garantir precisão no VADER
        texto_en = GoogleTranslator(source='pt', target='en').translate(texto_pt)
        
        # Calcula a pontuação de sentimento
        scores = sia.polarity_scores(texto_en)
        compound = scores['compound'] # pontuação


        neg =  scores['neg']
        posi = scores ['pos']
        neutralidade  =  scores['neu']


        
        # Classifica com base na pontuação compound
        if compound >= 0.05:
            label = "Positivo 🟢"
        elif compound <= -0.05:
            label = "Negativo 🔴"
        else:
            label = "Neutro ⚪"
            
        # Exibe os resultados na tela
        st.write(f"**Resultado:** {label}")


        # st.title('postivo',scores['pos'])
        # st.title('negativo',scores['neg'])
        # # st.title('neutro', scores['neu'])
        
        st.write('postivo', posi)
        st.write('Negativo', neg)
        st.write('Neutro: ', neutralidade)


        st.write(f"**Pontuação Compound:** {compound}")


        
        st.title('FATIAMENTO')


        st.write(tokenizacao)



        st.title('STOP WORDS')
        st.write(filtered_text)  
 
    else:
        st.warning("Por favor, insira um texto para análise.")
















# import nltk
# from nltk import word_tokenize
# from nltk.sentiment.vader import SentimentIntensityAnalyzer




# # 1: 


# texto = "The sky is blue"


# # nltk.download('punkt_tab')
# # nltk.download('vader_lexicon')
# # nltk.download('averaged_perceptron_tagger_eng')
# # nltk.download('')



# analyzer = SentimentIntensityAnalyzer()
# tokenizacao = nltk.word_tokenize(texto)
# print(tokenizacao)


# x = nltk.pos_tag(tokenizacao)
# print(x)




# score = analyzer.polarity_scores(texto)


# if score['pos'] > 0.5:
#     print('Usuário Feliz')
# elif score ['pos'] == 0:
#     print('neutro')


# else:
#     print('Usuário insatisfeito')    



# print(score)