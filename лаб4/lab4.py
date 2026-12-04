import argparse
import re
from pathlib import Path

import torch
from pymorphy3 import MorphAnalyzer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


MODEL_ID = "ai-forever/rugpt3large_based_on_gpt2"
TARGET_WORDS = ("сессия", "ужас")
PROMPT = (
    "Словарь студенческих состояний.\n\nДедлайн: стресс, паника, жуть, кошмар.\nХвост: долг, пересдача, неудовлетворительно, расстройство.\nКонтрольная: волнение, тревога, страх, паника.\nЗимняя"
)
MAX_NEW_TOKENS = 100
RUSSIAN_WORD = re.compile(r"\b[а-яё]+\b", re.IGNORECASE)

MORPH = MorphAnalyzer()
TARGET_LEMMAS = tuple(MORPH.parse(word)[0].normal_form for word in TARGET_WORDS)


def lemmas(word):
    return {analysis.normal_form for analysis in MORPH.parse(word)}


def check_prompt(prompt):
    """Проверяем, нет ли в промпте форм искомых слов."""
    for word in RUSSIAN_WORD.findall(prompt):
        if lemmas(word.lower()) & set(TARGET_LEMMAS):
            raise ValueError(f"В промпте есть запрещённая словоформа «{word}».")


def load_model(source):
    """Пробуем safetensors, затем ветку refs/pr/1, затем обычные веса."""
    attempts = (
        {"use_safetensors": True},
        {"use_safetensors": True, "revision": "refs/pr/1"},
        {},
    )
    last_error = None
    for options in attempts:
        try:
            return AutoModelForCausalLM.from_pretrained(source, **options).eval()
        except (OSError, ValueError) as error:
            last_error = error
    raise last_error


def generate(model, tokenizer, prompt, sample=False):
    inputs = tokenizer(prompt, return_tensors="pt")
    prompt_length = inputs["input_ids"].shape[1]
    if prompt_length + MAX_NEW_TOKENS > model.config.max_position_embeddings:
        raise ValueError("Промпт вместе с продолжением превышает контекст модели.")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    options = {"do_sample": False}
    if sample:
        options = {"do_sample": True, "top_k": 5, "top_p": 0.95, "temperature": 1.0}

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
            **options,
        )

    # Первые токены результата принадлежат промпту. Берём текст после них.
    new_tokens = output[0, prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def find_pair(prompt, continuation):
    """Ищем любые словоформы пары, сначала первое слово, после него второе."""
    # Ищем с границы промпта, чтобы не засчитать слово, начатое до неё.
    words = RUSSIAN_WORD.findall(prompt + continuation, len(prompt))
    words = [word.lower() for word in words]
    first_lemma, second_lemma = TARGET_LEMMAS

    first_index = next((i for i, w in enumerate(words) if first_lemma in lemmas(w)), None)
    if first_index is None:
        return None
    second_index = next(
        (i for i in range(first_index + 1, len(words)) if second_lemma in lemmas(words[i])),
        None,
    )
    if second_index is None:
        return None
    return first_index + 1, second_index + 1


def run_one(model, tokenizer, prompt, sample):
    check_prompt(prompt)
    continuation = generate(model, tokenizer, prompt, sample)
    positions = find_pair(prompt, continuation)
    return continuation, positions


def main():
    parser = argparse.ArgumentParser(description="Генерация текста с RuGPT3Large")
    parser.add_argument("--prompt", default=PROMPT, help="Начало текста")
    parser.add_argument("--prompts-file", help="Файл с промптами, по одному в строке")
    parser.add_argument("--model-dir", help="Папка со скачанной моделью")
    parser.add_argument("--sample", action="store_true", help="Сэмплирование вместо жадного режима")
    parser.add_argument("--seed", type=int, default=0, help="Сид при сэмплировании")
    args = parser.parse_args()

    if args.prompts_file:
        lines = Path(args.prompts_file).read_text(encoding="utf-8").splitlines()
        prompts = [line.strip() for line in lines if line.strip()]
    else:
        prompts = [args.prompt]
    if not prompts or not all(p.strip() for p in prompts):
        raise ValueError("Промпт должен содержать текст.")

    torch.set_num_threads(3)
    source = args.model_dir or MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = load_model(source)

    first, second = TARGET_WORDS
    found = False
    for prompt in prompts:
        if args.sample:
            set_seed(args.seed)
        try:
            continuation, positions = run_one(model, tokenizer, prompt, args.sample)
        except ValueError as error:
            print(f"Пропуск: {error}\n")
            continue

        print(f"Промпт\n{prompt}\n")
        print(f"Сгенерированное продолжение\n{continuation}\n")
        if positions is None:
            found = False
        else:
            found = True

    return 0 if found else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        raise SystemExit(str(error)) from None