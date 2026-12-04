import argparse
import re

DEFAULT_MODEL = "ai-forever/ruBert-large"
DEFAULT_TEXT = "Конспектов нет, а впереди [MASK] и паника у студентов, так как много предметов"
REQUIRED_WORDS = ("сессия", "ужас")
TOP_K = 10
RUSSIAN_WORD = re.compile(r"[а-яёА-ЯЁ]+")


def parse_args():
    parser = argparse.ArgumentParser(description="Подбор слов на место [MASK] с помощью BERT")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Предложение с одной маской [MASK]")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Название модели на Hugging Face")
    parser.add_argument("--revision", default=None, help="Ревизия модели (необязательно)")
    args = parser.parse_args()
    args.text = args.text.strip()
    if args.text.count("[MASK]") != 1:
        parser.error("В предложении должна быть ровно одна маска [MASK].")
    return parser, args


def load_model(parser, name, revision):
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name, revision=revision)
        mdl = AutoModelForMaskedLM.from_pretrained(name, revision=revision, return_dict=True)
        mdl.eval()
        return torch, tok, mdl
    except (ImportError, OSError) as err:
        parser.exit(2, f"Ошибка загрузки BERT: {err}\n")


def mask_distribution(parser, torch, tok, mdl, text):
    enc = tok(text, return_tensors="pt")
    ids = enc["input_ids"][0]
    positions = (ids == tok.mask_token_id).nonzero(as_tuple=True)[0]
    if positions.numel() != 1:
        parser.error("После токенизации должна остаться одна маска.")

    with torch.inference_mode():
        logits = mdl(**enc).logits
    return torch.softmax(logits[0, positions.item()], dim=-1)


def top_russian_words(torch, tok, probs, k=TOP_K):
    candidates = [i for w, i in tok.get_vocab().items() if RUSSIAN_WORD.fullmatch(w)]
    values, idx = torch.topk(probs[candidates], k)
    words = [tok.decode([candidates[i]]) for i in idx.tolist()]
    return words, values.tolist()


def main():
    parser, args = parse_args()
    torch, tok, mdl = load_model(parser, args.model, args.revision)

    vocab = {w.lower() for w in tok.get_vocab()}
    probs = mask_distribution(parser, torch, tok, mdl, args.text)
    words, values = top_russian_words(torch, tok, probs)
    words_lower = [w.lower() for w in words]

    print(f"Модель: {args.model}")
    print(f"Предложение: {args.text}")
    print(f"\nТоп-{TOP_K} русских слов")
    for pos, (w, p) in enumerate(zip(words, values), start=1):
        print(f"{pos:2}. {w:<20} {p:8.3%}")

    print("\nПроверка заданной пары")
    for target in REQUIRED_WORDS:
        target = target.lower()
        if target in words_lower:
            print(f"«{target}» — {words_lower.index(target) + 1}-е место.")
        elif target not in vocab:
            print(f"«{target}» — вне первой десятки (в словаре модели нет целого слова).")
        else:
            print(f"«{target}» — вне первой десятки.")

if __name__ == "__main__":
    main()