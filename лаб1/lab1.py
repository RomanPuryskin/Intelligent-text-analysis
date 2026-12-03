#!/usr/bin/env python3
"""
Лабораторная работа 1

Читаем русский текст из файла и выводим все пары соседних слов, где
  * на первом и втором месте стоят существительные или прилагательные
  * слова совпадают по роду, числу и падежу.
"""
import itertools
import os
import re
import sys

import nltk
import pymorphy3
from nltk import sent_tokenize, word_tokenize

# Файл с текстом лежит в одной папке с программой
TEXT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "text.txt")

# Допускаем только русские слова
WORD_RE = re.compile(r"^[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*$")

# Интересующие части речи ( у нас существительные и прилагательные )
POS_OK = {"NOUN", "ADJF"}

# Особые падежи pymorphy3 приводим к основным
CASE_NORM = {"gen1": "gent", "gen2": "gent",
             "acc1": "accs", "acc2": "accs",
             "loc1": "loct", "loc2": "loct"}

# анализатор
morph = pymorphy3.MorphAnalyzer()


# функция чтобы подгрузить модели токенизатора
def download_nltk():
    for res in ("punkt", "punkt_tab"):
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            print(f"не удалось загрузить {res}: {e}", file=sys.stderr)


# из функции возвращаем разборы слов по подходящим частям речи
def get_variants(word, strict):
    parses = morph.parse(word)
    if parses[0].tag.POS not in POS_OK:
        return []
    if strict:
        parses = parses[:1]
    return [p for p in parses if p.tag.POS in POS_OK]


# возвращаем падеж из тега
def case_of(tag):
    return CASE_NORM.get(tag.case, tag.case)


# определяем род слова
def genders(tag):
    if "ms-f" in tag:
        return {"masc", "femn"}
    return {tag.gender} if tag.gender else set()


# в этой функции определяем согласованность слов ( по роду числу и падежу )
def agree(p1, p2):
    t1, t2 = p1.tag, p2.tag
    if t1.number is None or t1.number != t2.number:
        return False
    c1, c2 = case_of(t1), case_of(t2)
    if c1 is None or c1 != c2:
        return False
    if t1.number == "sing":
        if not (genders(t1) & genders(t2)):
            return False
    return True


def find_pairs(text, strict=False):
    result = []

    # Сегментация на предложения
    for sentence in sent_tokenize(text, language="russian"):

        # Токенизация на слова
        tokens = word_tokenize(sentence, language="russian")

        #  Соседние токены: оба должны быть словами
        for left, right in zip(tokens, tokens[1:]):
            if not (WORD_RE.match(left) and WORD_RE.match(right)):
                continue
            v1 = get_variants(left.lower(), strict)
            v2 = get_variants(right.lower(), strict)
            matches = [(p1, p2) for p1, p2 in itertools.product(v1, v2) if agree(p1, p2)]
            if matches:
                # из всех подходящих вариантов берём наиболее вероятный
                p1, p2 = max(matches, key=lambda m: m[0].score * m[1].score)
                result.append((p1.normal_form, p2.normal_form))
    return result


def main():
    download_nltk()
    try:
        with open(TEXT_FILE, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"Не найден файл {TEXT_FILE}. Положите text.txt рядом с lab1.py.",
              file=sys.stderr)
        sys.exit(1)

    for a, b in find_pairs(text):
        print(a, b)


if __name__ == "__main__":
    main()
