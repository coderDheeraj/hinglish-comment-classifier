import re
from collections import Counter

import pandas as pd

HINGLISH_STOP_WORDS = {
    "a", "about", "after", "all", "am", "an", "and", "are", "as", "at", "be",
    "because", "been", "before", "being", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
    "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
    "me", "more", "most", "my", "no", "not", "of", "on", "or", "our", "out",
    "she", "so", "some", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "too", "up", "us", "very",
    "was", "we", "were", "what", "when", "where", "which", "who", "will",
    "with", "would", "you", "your", "aap", "aur", "bahut", "bhi", "hai",
    "hain", "ho", "h", "ka", "kar", "ke", "ki", "ko", "kya", "mein", "me",
    "na", "par", "se", "tha", "the", "thi", "to", "vo", "wo", "ya", "ye",
    "yeh",
}


def classify_comments(model, comments):
    probabilities = model.predict_proba(comments)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    return pd.DataFrame(
        {
            "comment": comments,
            "sentiment": predictions,
            "confidence": confidence,
        }
    )


def common_terms(comments, limit=10):
    words = Counter()
    phrases = Counter()
    for comment in comments:
        tokens = re.findall(r"[a-z0-9]+", comment.lower())
        words.update(
            token for token in tokens
            if len(token) > 1 and token not in HINGLISH_STOP_WORDS
        )
        for size in (2, 3):
            phrases.update(
                " ".join(tokens[index:index + size])
                for index in range(len(tokens) - size + 1)
                if all(
                    len(token) > 1 and token not in HINGLISH_STOP_WORDS
                    for token in tokens[index:index + size]
                )
            )
    return words.most_common(limit), phrases.most_common(limit)
