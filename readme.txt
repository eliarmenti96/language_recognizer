# 🌍 Language Recognition #

Questo progetto è un semplice sistema di riconoscimento delle lingue sviluppato in Python.  
L’idea è di prendere una frase in input e predire la lingua tra diverse possibilità (inglese, italiano, francese, spagnolo, tedesco, russo, giapponese, coreano, cinese, turco, ebraico).  

Per la parte di Machine Learning ho usato **scikit-learn**: i testi vengono trasformati in n-grammi di caratteri tramite `CountVectorizer`, normalizzati e poi passati a due modelli di classificazione diversi. Da una parte c’è la **Logistic Regression**, veloce e precisa per la classificazione testuale, dall’altra il **K-Nearest Neighbors**, che sfrutta la similarità tra frasi con distanza coseno. In questo modo è possibile confrontare le prestazioni di un approccio lineare e di uno basato sulla vicinanza dei dati.  

Per rendere il progetto utilizzabile da browser ho integrato una piccola interfaccia web con **Flask**: l’utente può inserire una frase e ottenere il risultato sia dal modello logistico che da quello KNN.  

Il progetto è pensato come esercizio pratico di NLP e Machine Learning, ma può essere esteso facilmente con dataset più grandi, nuovi algoritmi o un’interfaccia più curata.

----------------------------------------------------------------------------------------------------

This project is a simple language recognition system developed in Python.
The idea is to take a sentence as input and predict its language among several options (English, Italian, French, Spanish, German, Russian, Japanese, Korean, Chinese, Turkish, Hebrew).

For the Machine Learning part, I used scikit-learn: texts are transformed into character n-grams using CountVectorizer, normalized, and then passed to two different classification models. On one side, there is Logistic Regression, fast and accurate for text classification, and on the other, K-Nearest Neighbors (KNN), which exploits sentence similarity using cosine distance. This allows comparison of the performance of a linear approach versus a distance-based approach.

To make the project usable from a browser, I integrated a small web interface with Flask: users can input a sentence and get predictions from both the Logistic Regression and the KNN models.

The project is intended as a practical exercise in NLP and Machine Learning but can be easily extended with larger datasets, new algorithms, or a more refined interface.