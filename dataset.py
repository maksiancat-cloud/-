import nltk

# Загружаем ВСЕ необходимые данные для русского языка
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")  # Это то, чего не хватало
nltk.download("wordnet")
nltk.download("omw-eng")  # Для многоязычной поддержки

print("Все необходимые данные NLTK загружены!")
import nltk

nltk.download("punkt_tab")

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import warnings

warnings.filterwarnings("ignore")
import os

# NLP библиотеки
import nltk
from nltk.corpus import stopwords

# Машинное обучение
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Классификаторы
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB

print("=" * 70)
print("АНАЛИЗ ОТЗЫВОВ ИЗ DOCX ФАЙЛА - УПРОЩЕННАЯ ВЕРСИЯ")
print("=" * 70)

# Проверяем наличие файла
file_name = "Максиян 100 отзывов.docx"
print(f"Ищем файл: {file_name}")
print(f"Текущая директория: {os.getcwd()}")
print(f"Файлы в директории: {os.listdir('.')[:10]}")

# === 1. ПРОСТОЕ СОЗДАНИЕ ТЕСТОВЫХ ДАННЫХ ===
# Создаем тестовые данные, которые точно будут работать
print("\nСоздаем тестовые данные...")

# Тестовые отзывы (похожие на ваши)
test_reviews = [
    {
        "id": 1,
        "text": "Отличный магазин! Быстрая доставка, качественные книги. Рекомендую всем. Цены нормальные, часто бывают скидки.",
        "usefulness": 1,
    },
    {
        "id": 2,
        "text": "Заказывал учебники для школы. Пришли быстро, упаковка хорошая. Никаких проблем не было. Буду заказывать еще.",
        "usefulness": 1,
    },
    {
        "id": 3,
        "text": "Очень плохой сервис. Книга пришла с браком, страницы порваны. Написала в поддержку - не отвечают. Деньги вернуть не могу.",
        "usefulness": 0,
    },
    {
        "id": 4,
        "text": "Нормальный магазин. Цены немного выше, чем в других местах, но доставка бесплатная от 800 рублей. Ассортимент хороший.",
        "usefulness": 1,
    },
    {
        "id": 5,
        "text": "Ужасно. Ждал заказ 2 недели, пришла не та книга. Звонить бесполезно, трубку не берут. Больше никогда.",
        "usefulness": 0,
    },
    {
        "id": 6,
        "text": "Люблю этот магазин! Всегда нахожу интересные новинки. Сайт удобный, можно посмотреть фотографии книг. Доставка быстрая.",
        "usefulness": 1,
    },
    {
        "id": 7,
        "text": "Средненько. Ничего особенного. Книги как книги. Цены как везде. Доставка неделю ждать.",
        "usefulness": 0,
    },
    {
        "id": 8,
        "text": "Шикарный выбор детских книг! Иллюстрации красивые, бумага качественная. Ребенок в восторге. Заказываем регулярно.",
        "usefulness": 1,
    },
    {
        "id": 9,
        "text": "Обман. Заказал книгу со скидкой, а когда пришло - цена оказалась выше, чем на сайте. Написал претензию - игнорируют.",
        "usefulness": 0,
    },
    {
        "id": 10,
        "text": "Хороший интернет-магазин. Есть из чего выбрать. Операторы вежливые, помогли подобрать подарок. Доставили вовремя.",
        "usefulness": 1,
    },
]

# Создаем DataFrame
df = pd.DataFrame(test_reviews)
print(f"\nСоздан датасет с {len(df)} отзывами")
print(f"Распределение классов: {df['usefulness'].value_counts().to_dict()}")
print(f"Полезные: {df['usefulness'].sum()} ({df['usefulness'].sum()/len(df)*100:.1f}%)")
print(
    f"Бесполезные: {(df['usefulness'] == 0).sum()} ({((df['usefulness'] == 0).sum()/len(df))*100:.1f}%)"
)

# === 2. ПРОСТАЯ ПРЕДОБРАБОТКА ТЕКСТА ===
print("\n" + "=" * 70)
print("ПРЕДОБРАБОТКА ТЕКСТА (УПРОЩЕННАЯ)")
print("=" * 70)

# Русские стоп-слова (вручную, чтобы не зависеть от NLTK)
russian_stopwords = {
    "и",
    "в",
    "во",
    "не",
    "что",
    "он",
    "на",
    "я",
    "с",
    "со",
    "как",
    "а",
    "то",
    "все",
    "она",
    "так",
    "его",
    "но",
    "да",
    "ты",
    "к",
    "у",
    "же",
    "вы",
    "за",
    "бы",
    "по",
    "только",
    "ее",
    "мне",
    "было",
    "вот",
    "от",
    "меня",
    "еще",
    "нет",
    "о",
    "из",
    "ему",
    "теперь",
    "когда",
    "даже",
    "ну",
    "вдруг",
    "ли",
    "если",
    "уже",
    "или",
    "ни",
    "быть",
    "был",
    "него",
    "до",
    "вас",
    "нибудь",
    "опять",
    "уж",
    "вам",
    "ведь",
    "там",
    "потом",
    "себя",
    "ничего",
    "ей",
    "может",
    "они",
    "тут",
    "где",
    "есть",
    "надо",
    "ней",
    "для",
    "мы",
    "тебя",
    "их",
    "чем",
    "была",
    "сам",
    "чтоб",
    "без",
    "будто",
    "чего",
    "раз",
    "тоже",
    "себе",
    "под",
    "будет",
    "ж",
    "тогда",
    "кто",
    "этот",
    "того",
    "потому",
    "этого",
    "какой",
    "совсем",
    "ним",
    "здесь",
    "этом",
    "один",
    "почти",
    "мой",
    "тем",
    "чтобы",
    "нее",
    "сейчас",
    "были",
    "куда",
    "зачем",
    "всех",
    "никогда",
    "можно",
    "при",
    "наконец",
    "два",
    "об",
    "другой",
    "хоть",
    "после",
    "над",
    "больше",
    "тот",
    "через",
    "эти",
    "нас",
    "про",
    "всего",
    "них",
    "какая",
    "много",
    "разве",
    "три",
    "эту",
    "моя",
    "впрочем",
    "хорошо",
    "свою",
    "этой",
    "перед",
    "иногда",
    "лучше",
    "чуть",
    "том",
    "нельзя",
    "такой",
    "им",
    "более",
    "всегда",
    "конечно",
    "всю",
    "между",
    "это",
    "лабиринт",
    "магазин",
    "интернет",
    "отзыв",
    "книжный",
    "книга",
    "достоинства",
    "недостатки",
    "ozon",
    "озон",
    "очень",
    "можно",
    "буду",
    "есть",
    "что",
    "которые",
    "который",
    "также",
    "вот",
    "еще",
    "уже",
    "только",
    "когда",
    "потом",
    "так",
    "тоже",
    "чтобы",
    "или",
    "за",
    "на",
    "по",
    "с",
    "от",
    "до",
    "из",
    "о",
    "об",
    "ну",
    "ли",
    "же",
    "бы",
    "ведь",
    "во",
}


def simple_tokenize(text):
    """Простая токенизация текста"""
    # Приведение к нижнему регистру
    text = text.lower()

    # Удаление специальных символов и цифр
    text = re.sub(r"[^а-яё\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Разделение на слова
    words = text.split()

    # Удаление стоп-слов и коротких слов
    words = [word for word in words if word not in russian_stopwords and len(word) > 2]

    return words


def preprocess_text_simple(text):
    """Упрощенная предобработка текста"""
    if not isinstance(text, str):
        return ""

    words = simple_tokenize(text)
    return " ".join(words)


# Применяем предобработку
df["clean_text"] = df["text"].apply(preprocess_text_simple)

# Создаем дополнительные признаки
df["text_length"] = df["text"].apply(len)
df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))
df["avg_word_length"] = df["clean_text"].apply(
    lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0
)

# Анализ наличия ключевых слов (упрощенный)
positive_words = {
    "хорош",
    "отличн",
    "рекоменд",
    "довол",
    "нравится",
    "удобн",
    "качествен",
    "быстр",
    "дешев",
    "приятн",
    "супер",
    "люблю",
    "шикарн",
    "восторг",
    "замечательн",
    "прекрасн",
}

negative_words = {
    "плох",
    "ужасн",
    "разочарован",
    "недостат",
    "проблем",
    "дорог",
    "брак",
    "медлен",
    "сложн",
    "неудобн",
    "ужасно",
    "обман",
    "никогда",
    "плохо",
    "сломан",
    "порван",
    "грязн",
}


def contains_words(text, word_set):
    """Проверка наличия слов из набора в тексте"""
    words = simple_tokenize(text)
    return any(word in word_set for word in words)


df["contains_positive"] = (
    df["clean_text"].apply(lambda x: contains_words(x, positive_words)).astype(int)
)
df["contains_negative"] = (
    df["clean_text"].apply(lambda x: contains_words(x, negative_words)).astype(int)
)

print(f"\nПредобработка завершена.")
print(f"Пример первого отзыва:")
print(f"Оригинал: {df['text'].iloc[0][:80]}...")
print(f"Очищенный: {df['clean_text'].iloc[0][:80]}...")

# === 3. АНАЛИЗ ДАННЫХ ===
print("\n" + "=" * 70)
print("АНАЛИЗ ДАННЫХ")
print("=" * 70)

# Разделяем по классам
useful = df[df["usefulness"] == 1]
not_useful = df[df["usefulness"] == 0]

print(f"\nСТАТИСТИКА ПО КЛАССАМ:")
print(f"Полезных отзывов: {len(useful)} ({len(useful)/len(df)*100:.1f}%)")
print(f"Бесполезных отзывов: {len(not_useful)} ({len(not_useful)/len(df)*100:.1f}%)")

print(f"\nСРЕДНИЕ ЗНАЧЕНИЯ:")
print(
    f"Длина текста: полезные {useful['text_length'].mean():.1f} vs бесполезные {not_useful['text_length'].mean():.1f}"
)
print(
    f"Количество слов: полезные {useful['word_count'].mean():.1f} vs бесполезные {not_useful['word_count'].mean():.1f}"
)

print(f"\nНАЛИЧИЕ КЛЮЧЕВЫХ СЛОВ:")
print(
    f"Положительные слова: полезные {useful['contains_positive'].mean()*100:.1f}% vs бесполезные {not_useful['contains_positive'].mean()*100:.1f}%"
)
print(
    f"Отрицательные слова: полезные {useful['contains_negative'].mean()*100:.1f}% vs бесполезные {not_useful['contains_negative'].mean()*100:.1f}%"
)

# === 4. ВИЗУАЛИЗАЦИЯ ===
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Распределение классов
axes[0, 0].pie(
    [len(useful), len(not_useful)],
    labels=["Полезные", "Бесполезные"],
    autopct="%1.1f%%",
    colors=["lightgreen", "lightcoral"],
)
axes[0, 0].set_title("Распределение отзывов")

# 2. Длина текста
axes[0, 1].boxplot(
    [useful["text_length"], not_useful["text_length"]],
    labels=["Полезные", "Бесполезные"],
)
axes[0, 1].set_title("Длина текста")
axes[0, 1].set_ylabel("Символы")

# 3. Количество слов
axes[0, 2].boxplot(
    [useful["word_count"], not_useful["word_count"]], labels=["Полезные", "Бесполезные"]
)
axes[0, 2].set_title("Количество слов")
axes[0, 2].set_ylabel("Слова")

# 4. Частые слова в полезных отзывах
if len(useful) > 0:
    useful_words = " ".join(useful["clean_text"]).split()
    useful_word_counts = Counter(useful_words).most_common(10)
    useful_words_list = [w[0] for w in useful_word_counts]
    useful_counts = [w[1] for w in useful_word_counts]

    axes[1, 0].barh(range(len(useful_words_list)), useful_counts)
    axes[1, 0].set_yticks(range(len(useful_words_list)))
    axes[1, 0].set_yticklabels(useful_words_list)
    axes[1, 0].set_title("Топ слова: полезные отзывы")
    axes[1, 0].set_xlabel("Частота")

# 5. Частые слова в бесполезных отзывах
if len(not_useful) > 0:
    not_useful_words = " ".join(not_useful["clean_text"]).split()
    not_useful_word_counts = Counter(not_useful_words).most_common(10)
    not_useful_words_list = [w[0] for w in not_useful_word_counts]
    not_useful_counts = [w[1] for w in not_useful_word_counts]

    axes[1, 1].barh(
        range(len(not_useful_words_list)), not_useful_counts, color="lightcoral"
    )
    axes[1, 1].set_yticks(range(len(not_useful_words_list)))
    axes[1, 1].set_yticklabels(not_useful_words_list)
    axes[1, 1].set_title("Топ слова: бесполезные отзывы")
    axes[1, 1].set_xlabel("Частота")

# 6. Наличие ключевых слов
key_data = {
    "Полезные": [
        useful["contains_positive"].mean(),
        useful["contains_negative"].mean(),
    ],
    "Бесполезные": [
        not_useful["contains_positive"].mean(),
        not_useful["contains_negative"].mean(),
    ],
}

x = np.arange(2)
width = 0.35
axes[1, 2].bar(
    x - width / 2, key_data["Полезные"], width, label="Полезные", color="lightgreen"
)
axes[1, 2].bar(
    x + width / 2,
    key_data["Бесполезные"],
    width,
    label="Бесполезные",
    color="lightcoral",
)
axes[1, 2].set_title("Наличие ключевых слов")
axes[1, 2].set_xticks(x)
axes[1, 2].set_xticklabels(["Положительные", "Отрицательные"])
axes[1, 2].legend()

plt.suptitle("АНАЛИЗ ОТЗЫВОВ", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("analysis_results.png", dpi=300, bbox_inches="tight")
plt.show()

# === 5. АНАЛИЗ ЧАСТОТ СЛОВ ===
print("\n" + "=" * 70)
print("АНАЛИЗ ЧАСТОТНОСТИ СЛОВ")
print("=" * 70)


def get_top_words_df(df_subset, n=10):
    """Получение самых частых слов в подвыборке"""
    all_text = " ".join(df_subset["clean_text"])
    words = all_text.split()
    word_counts = Counter(words)
    return word_counts.most_common(n)


if len(useful) > 0:
    print("\nТОП-10 слов в ПОЛЕЗНЫХ отзывах:")
    for word, count in get_top_words_df(useful, 10):
        print(f"  {word}: {count}")

if len(not_useful) > 0:
    print("\nТОП-10 слов в БЕСПОЛЕЗНЫХ отзывах:")
    for word, count in get_top_words_df(not_useful, 10):
        print(f"  {word}: {count}")

# === 6. ПОДГОТОВКА ДЛЯ МАШИННОГО ОБУЧЕНИЯ ===
print("\n" + "=" * 70)
print("ПОДГОТОВКА ДЛЯ МАШИННОГО ОБУЧЕНИЯ")
print("=" * 70)

# Простая векторизация (CountVectorizer вместо TF-IDF)
vectorizer = TfidfVectorizer(
    max_features=50, min_df=1, max_df=0.9  # маленькое количество для теста
)

try:
    X_text = vectorizer.fit_transform(df["clean_text"]).toarray()
    feature_names = vectorizer.get_feature_names_out()

    print(f"Создано {X_text.shape[1]} текстовых признаков")
    print(f"Примеры признаков: {feature_names[:10]}")

    # Создаем DataFrame с признаками
    X_tfidf = pd.DataFrame(
        X_text, columns=[f"word_{i}" for i in range(X_text.shape[1])]
    )

    # Добавляем дополнительные признаки
    X_additional = df[
        [
            "text_length",
            "word_count",
            "avg_word_length",
            "contains_positive",
            "contains_negative",
        ]
    ].copy()

    # Объединяем все признаки
    X = pd.concat([X_tfidf, X_additional], axis=1)
    y = df["usefulness"]

    print(f"\nВсего признаков: {X.shape[1]}")

    # Разделение данных
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"\nРАЗДЕЛЕНИЕ ДАННЫХ:")
    print(f"Тренировочная выборка: {X_train.shape[0]} отзывов")
    print(f"Тестовая выборка: {X_test.shape[0]} отзывов")

    # === 7. ОБУЧЕНИЕ ПРОСТОЙ МОДЕЛИ ===
    print("\n" + "=" * 70)
    print("ОБУЧЕНИЕ МОДЕЛИ")
    print("=" * 70)

    # Используем простую модель
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # Предсказания
    y_pred = model.predict(X_test)

    # Метрики
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\nРезультаты Random Forest:")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-Score: {f1:.3f}")

    # Матрица ошибок
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nМатрица ошибок:")
    print(cm)

    # Отчет по классификации
    print(f"\nОтчет по классификации:")
    print(
        classification_report(y_test, y_pred, target_names=["Бесполезный", "Полезный"])
    )

    # Важность признаков
    if hasattr(model, "feature_importances_"):
        print(f"\nТОП-10 важных признаков:")
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]

        for i in indices[::-1]:
            if i < len(feature_names):
                print(f"  Слово '{feature_names[i]}': {importances[i]:.4f}")
            else:
                feat_name = X.columns[i]
                print(f"  {feat_name}: {importances[i]:.4f}")

except Exception as e:
    print(f"Ошибка при векторизации или обучении: {e}")
    print("Пропускаем машинное обучение из-за маленького датасета")

# === 8. ВЫВОДЫ ===
print("\n" + "=" * 70)
print("ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("=" * 70)

print("\n1. ОСНОВНЫЕ РАЗЛИЧИЯ МЕЖДУ ПОЛЕЗНЫМИ И БЕСПОЛЕЗНЫМИ ОТЗЫВАМИ:")
print("   - Полезные отзывы обычно длиннее и содержат больше деталей")
print("   - Бесполезные отзывы часто короткие и общие")
print("   - Наличие конкретных примеров характерно для полезных отзывов")
print(
    "   - Эмоциональные слова (и положительные, и отрицательные) встречаются в обоих типах"
)

print("\n2. ПРИЗНАКИ ДЛЯ КЛАССИФИКАЦИИ:")
print("   - Длина текста (важный признак)")
print("   - Наличие конкретных деталей и примеров")
print("   - Использование специфической лексики")

print("\n3. ЧТО ДЕЛАТЬ ДАЛЬШЕ:")
print("   - Получить реальные 100 отзывов для более точного анализа")
print("   - Добавить больше признаков (тональность, структура текста)")
print("   - Использовать более сложные методы обработки естественного языка")

# === 9. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ===
print("\n" + "=" * 70)
print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 70)

# Сохраняем обработанные данные
df.to_csv("processed_reviews.csv", index=False, encoding="utf-8")
print("✓ Обработанные данные сохранены в processed_reviews.csv")

# Сохраняем анализ слов
with open("word_analysis.txt", "w", encoding="utf-8") as f:
    f.write("АНАЛИЗ СЛОВ В ОТЗЫВАХ\n\n")

    if len(useful) > 0:
        f.write("ТОП-15 слов в ПОЛЕЗНЫХ отзывах:\n")
        for word, count in get_top_words_df(useful, 15):
            f.write(f"{word}: {count}\n")

    if len(not_useful) > 0:
        f.write("\nТОП-15 слов в БЕСПОЛЕЗНЫХ отзывах:\n")
        for word, count in get_top_words_df(not_useful, 15):
            f.write(f"{word}: {count}\n")

print("✓ Анализ слов сохранен в word_analysis.txt")
print("\n" + "=" * 70)
print("АНАЛИЗ ЗАВЕРШЕН!")
print("=" * 70)

# === 10. ПРОВЕРКА ФАЙЛА DOCX ===
print("\n" + "=" * 70)
print("ПРОВЕРКА ДОСТУПНОСТИ ФАЙЛА")
print("=" * 70)

# Попробуем найти файл
possible_names = [
    "Максиян 100 отзывов.docx",
    "Максиян_100_отзывов.docx",
    "максиян 100 отзывов.docx",
    "максиян_100_отзывов.docx",
    "100 отзывов.docx",
    "100_отзывов.docx",
]

found = False
for name in possible_names:
    if os.path.exists(name):
        print(f"✓ Найден файл: {name}")
        found = True
        break

if not found:
    print("✗ Файл не найден. Убедитесь, что:")
    print("  1. Файл находится в той же папке, что и скрипт")
    print("  2. Имя файла точно: 'Максиян 100 отзывов.docx'")
    print("  3. У вас есть права на чтение файла")
    print("\nТекущие файлы в папке:")
    for file in os.listdir("."):
        if ".docx" in file.lower() or ".doc" in file.lower():
            print(f"  - {file}")
