from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer
from sklearn.metrics import classification_report
from flask import Flask, render_template, request, jsonify


app = Flask(__name__)

# 1. Preparazione dei dati
dati = [
    # Inglese (en)
    ("Hello, how are you?", "en"),
    ("Good morning!", "en"),
    ("Hello, how tall are you?", "en"),
    ("Good evening!", "en"),
    ("See you later!", "en"),
    ("What time is it?", "en"),
    ("I love this song", "en"),
    ("Can you help me?", "en"),
    ("Where is the station?", "en"),
    ("Nice to meet you", "en"),
    ("What’s your name?", "en"),
    ("I don’t understand", "en"),
    ("Have a nice day!", "en"),

    # Francese (fr)
    ("Bonjour, comment ça va ?", "fr"),
    ("Bonne journée", "fr"),
    ("Bonjour, quelle est votre taille ?", "fr"),
    ("Bonsoir", "fr"),
    ("Salut, tu vas bien ?", "fr"),
    ("Où est la gare ?", "fr"),
    ("Je ne comprends pas", "fr"),
    ("Quel âge as-tu ?", "fr"),
    ("J'aime cette chanson", "fr"),
    ("Tu peux m'aider ?", "fr"),
    ("Bonne soirée", "fr"),
    ("Ravi de te rencontrer", "fr"),
    ("Quel est ton nom ?", "fr"),

    # Italiano (it)
    ("Ciao, come stai?", "it"),
    ("Buongiorno!", "it"),
    ("Ciao, quanto sei alto?", "it"),
    ("Buona sera", "it"),
    ("Come ti chiami?", "it"),
    ("Non capisco", "it"),
    ("Dove si trova la stazione?", "it"),
    ("Mi piace questa canzone", "it"),
    ("Puoi aiutarmi?", "it"),
    ("Piacere di conoscerti", "it"),
    ("Che ore sono?", "it"),
    ("Ci vediamo dopo", "it"),
    ("Nel mezzo del cammin di nostra vita mi ritrovai per una selva oscura", "it"),
    ("Dov'è il mio caffè", "it"),
    ("C'è un po' di casino a Milano dopo le 5 di pomeriggio", "it"),

    # Spagnolo (es)
    ("Hola, ¿cómo estás?", "es"),
    ("Buenos días", "es"),
    ("Hola, ¿cuánto mides?", "es"),
    ("Buenas noches", "es"),
    ("¿Dónde está la estación?", "es"),
    ("No entiendo", "es"),
    ("¿Cuál es tu nombre?", "es"),
    ("¿Me puedes ayudar?", "es"),
    ("Me gusta esta canción", "es"),
    ("Encantado de conocerte", "es"),
    ("¿Qué hora es?", "es"),
    ("Hasta luego", "es"),
    ("Buenas tardes", "es"),

    # Tedesco (de)
    ("Hallo, wie geht's?", "de"),
    ("Guten Morgen", "de"),
    ("Hallo, wie groß bist du?", "de"),
    ("Gute Nacht", "de"),
    ("Wie heißt du?", "de"),
    ("Ich verstehe nicht", "de"),
    ("Wo ist der Bahnhof?", "de"),
    ("Ich mag dieses Lied", "de"),
    ("Kannst du mir helfen?", "de"),
    ("Freut mich", "de"),
    ("Wie spät ist es?", "de"),
    ("Bis später", "de"),
    ("Schönen Tag noch", "de"),

    # Russo (ru)
    ("Привет, как дела?", "ru"),
    ("Доброе утро", "ru"),
    ("Привет, какой у тебя рост?", "ru"),
    ("Спокойной ночи", "ru"),
    ("Как тебя зовут?", "ru"),
    ("Я не понимаю", "ru"),
    ("Где вокзал?", "ru"),
    ("Мне нравится эта песня", "ru"),
    ("Ты можешь мне помочь?", "ru"),
    ("Приятно познакомиться", "ru"),
    ("Сколько времени?", "ru"),
    ("Увидимся позже", "ru"),
    ("Хорошего дня!", "ru"),

    # Giapponese (ja)
    ("こんにちは、お元気ですか？", "ja"),
    ("おはようございます", "ja"),
    ("こんにちは、あなたの身長は？", "ja"),
    ("おやすみなさい", "ja"),
    ("お名前は何ですか？", "ja"),
    ("わかりません", "ja"),
    ("駅はどこですか？", "ja"),
    ("この歌が好きです", "ja"),
    ("手伝ってくれますか？", "ja"),
    ("はじめまして", "ja"),
    ("今何時ですか？", "ja"),
    ("また後でね", "ja"),
    ("良い一日を！", "ja"),

    # Coreano (ko)
    ("안녕하세요, 어떻게 지내세요?", "ko"),
    ("좋은 아침입니다", "ko"),
    ("안녕하세요, 키가 얼마예요?", "ko"),
    ("안녕히 주무세요", "ko"),
    ("이름이 뭐예요?", "ko"),
    ("이해하지 못했어요", "ko"),
    ("역이 어디예요?", "ko"),
    ("이 노래 좋아요", "ko"),
    ("도와줄 수 있어요?", "ko"),
    ("처음 뵙겠습니다", "ko"),
    ("지금 몇 시예요?", "ko"),
    ("나중에 봐요", "ko"),
    ("좋은 하루 보내세요", "ko"),

    # Cinese (zh)
    ("你好，你好吗？", "zh"),
    ("早上好", "zh"),
    ("你好，你多高？", "zh"),
    ("晚安", "zh"),
    ("你叫什么名字？", "zh"),
    ("我不明白", "zh"),
    ("车站在哪里？", "zh"),
    ("我喜欢这首歌", "zh"),
    ("你能帮我吗？", "zh"),
    ("很高兴认识你", "zh"),
    ("现在几点了？", "zh"),
    ("回头见", "zh"),
    ("祝你今天愉快", "zh"),

    # Turco (tr)
    ("Merhaba, nasılsın?", "tr"),
    ("Günaydın", "tr"),
    ("Merhaba, boyun kaç?", "tr"),
    ("İyi geceler", "tr"),
    ("Adın ne?", "tr"),
    ("Anlamıyorum", "tr"),
    ("İstasyon nerede?", "tr"),
    ("Bu şarkıyı seviyorum", "tr"),
    ("Bana yardım eder misin?", "tr"),
    ("Tanıştığımıza memnun oldum", "tr"),
    ("Saat kaç?", "tr"),
    ("Görüşürüz", "tr"),
    ("İyi günler", "tr"),
    ("Türkiye Cumhuriyeti, demokratik, laik ve sosyal bir hukuk devletidir", "tr"),

    # Ebraico (he)
    ("שלום, מה שלומך?", "he"),
    ("בוקר טוב", "he"),
    ("שלום, מה גובהך?", "he"),
    ("לילה טוב", "he"),
    ("איך קוראים לך?", "he"),
    ("אני לא מבין", "he"),
    ("איפה התחנה?", "he"),
    ("אני אוהב את השיר הזה", "he"),
    ("אתה יכול לעזור לי?", "he"),
    ("נעים להכיר", "he"),
    ("מה השעה?", "he"),
    ("נתראה אחר כך", "he"),
    ("שיהיה לך יום טוב", "he")
]


# 3. Separiamo frasi e etichette
frasi = [frase for frase, lingua in dati]
etichette = [lingua for frase, lingua in dati]

# 4. Trasformazione del testo in feature numeriche
vectorizer = CountVectorizer(analyzer='char', ngram_range=(2, 5))
normalizer = Normalizer()
X = vectorizer.fit_transform(frasi)
X_normalized = normalizer.fit_transform(X)


# 5. Suddivisione in training e test set
X_train, X_test, y_train, y_test = train_test_split(X_normalized, etichette, test_size=0.3, random_state=42)

# 6. LR
logistica = LogisticRegression(max_iter=1000)
logistica.fit(X_train, y_train)
y_pred_lr = logistica.predict(X_test)

# 7. Modello K-Nearest Neighbors
k_vicini = KNeighborsClassifier(n_neighbors=7, weights='distance', metric='cosine')
k_vicini.fit(X_train, y_train)
y_pred_knn = k_vicini.predict(X_test)

# 8. Valutazione dei modelli
print("=== Logistic Regression ===")
print(classification_report(y_test, y_pred_lr))

print("=== KNN Classifier ===")
print(classification_report(y_test, y_pred_knn))

# 9. Test su frasi nuove
frasi_nuove = ["Vuolsi così colà dove si puote", "Che loco, ¿vamos a tomar unos mates o qué onda?", "G'day mate, fancy a snag on the barbie?", "Hoi zäme, gönd mir hüt no go poschte?", "Naber kanka, bugün ne var ne yok?"]
X_nuove = vectorizer.transform(frasi_nuove)
pred_lr_nuove = logistica.predict(X_nuove)
pred_knn_nuove = k_vicini.predict(X_nuove)

""" Lato Front-End """

print("\n=== Predizione su frasi nuove ===")
for frase, p_lr, p_knn in zip(frasi_nuove, pred_lr_nuove, pred_knn_nuove):
    print(f"Frase: '{frase}'\n  Logistic → {p_lr}\n  KNN → {p_knn}\n")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")
    X_new = vectorizer.transform([user_message])
    pred_lr = logistica.predict(X_new)[0]
    pred_knn = k_vicini.predict(X_new)[0]
    response = {
        "logistic": pred_lr,
        "knn": pred_knn
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
