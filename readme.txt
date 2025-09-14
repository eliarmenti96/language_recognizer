# 🌍 Language Recognition #

Questo progetto è un semplice sistema di riconoscimento delle lingue sviluppato in Python.  
L’idea è di prendere una frase in input e predire la lingua tra diverse possibilità (inglese, italiano, francese, spagnolo, tedesco, russo, giapponese, coreano, cinese, turco, ebraico).  

Per la parte di Machine Learning ho usato **scikit-learn**: i testi vengono trasformati in n-grammi di caratteri tramite `CountVectorizer`, normalizzati e poi passati a due modelli di classificazione diversi. Da una parte c’è la **Logistic Regression**, veloce e precisa per la classificazione testuale, dall’altra il **K-Nearest Neighbors**, che sfrutta la similarità tra frasi con distanza coseno. In questo modo è possibile confrontare le prestazioni di un approccio lineare e di uno basato sulla vicinanza dei dati.  

Per rendere il progetto utilizzabile da browser ho integrato una piccola interfaccia web con **Flask**: l’utente può inserire una frase e ottenere il risultato sia dal modello logistico che da quello KNN.  

Il progetto è pensato come esercizio pratico di NLP e Machine Learning, ma può essere esteso facilmente con dataset più grandi, nuovi algoritmi o un’interfaccia più curata.