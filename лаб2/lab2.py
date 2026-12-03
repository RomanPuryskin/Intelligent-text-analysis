import argparse
from itertools import product
from pathlib import Path

from gensim.models import KeyedVectors

SUFFIX = "_NOUN"
DEFAULT_PAIR = ["крышка", "шуруп"]
TOP_N = 10

# Ближайшие к результату операции слова, оставляем только существительные
def similar_nouns(model, plus, minus=(), n=TOP_N):
    limit = min(n * 3, len(model))
    while True:
        raw = model.most_similar(positive=list(plus), negative=list(minus), topn=limit)
        found = [(w, s) for w, s in raw if w.endswith(SUFFIX)]
        if len(found) >= n or limit >= len(model):
            return found[:n]
        limit = min(limit * 2, len(model))


# Ближайшие существительные к слову
def neighbours(model, word, breadth):
    close = similar_nouns(model, [word], n=breadth + 1)
    return [w for w, _ in close if w != word][:breadth]


# Генератор: выдаёт (a, b, c) и десятку для a + b - c, где есть оба целевых слова
def search_formulas(model, targets, breadth):
    first, second = (neighbours(model, t, breadth) for t in targets)
    for a, b in product(first, second):
        if a == b:
            continue
        for c, _ in similar_nouns(model, (a, b), n=breadth):
            if c in targets:
                continue
            ranking = similar_nouns(model, (a, b), (c,))
            words = {w for w, _ in ranking}
            if len(ranking) == TOP_N and set(targets) <= words:
                yield (a, b, c), ranking


def show(formula, ranking, targets):
    a, b, c = (w.removesuffix(SUFFIX) for w in formula)
    print(f"Формула: {a} + {b} - {c}\n")
    print(f"Топ-{TOP_N} существительных:")
    positions = {}
    for i, (w, score) in enumerate(ranking, 1):
        positions[w] = i
        print(f"{i:>2}. {w.removesuffix(SUFFIX):<16}{score:.6f}")
    print("\nЗаданная пара:")
    for t in targets:
        print(f"  {t.removesuffix(SUFFIX)} - {positions[t]}-е место")


def parse_args():
    p = argparse.ArgumentParser(description="Поиск формулы a + b - c для пары существительных")
    p.add_argument("words", nargs="*", default=DEFAULT_PAIR)
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("cbow.txt"))
    p.add_argument("--candidates", type=int, default=20)
    args = p.parse_args()
    args.words = [w.lower() for w in args.words]
    if len(args.words) != 2 or args.words[0] == args.words[1]:
        p.error("Нужно указать два разных слова")
    if args.candidates < 2:
        p.error("--candidates должно быть не меньше 2")
    if not args.model.is_file():
        p.error(f"Файл модели не найден: {args.model}")
    return args


def main():
    args = parse_args()
    model = KeyedVectors.load_word2vec_format(args.model, binary=False)

    targets = [w + SUFFIX for w in args.words]
    absent = [t.removesuffix(SUFFIX) for t in targets if t not in model]
    if absent:
        raise SystemExit("В модели нет слов: " + ", ".join(absent))

    hit = next(search_formulas(model, targets, args.candidates), None)
    if hit is None:
        raise SystemExit("Формула не найдена, можно увеличить --candidates")
    show(*hit, targets)


if __name__ == "__main__":
    main()