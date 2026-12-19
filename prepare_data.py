"""
prepare_data.py - 공통 전처리 (모든 실험에서 한 번만 실행)
보고서: (2) 데이터 전처리

할 일
  1. 데이터셋 불러오기 (전체에서 seed 고정 무작위 추출, 행마다 ko/en 방향 맞춤)
  2. 기본 정제 (NFC 정규화, 1글자 이하·언어 섞임·중복 제거)
  3. 길이 분포 기록 -> 언어별 p95(글자 수)로 길이 제한
  4. val / test 고정, train 30만 저장
  5. train 데이터로만 문자 사전 만들기

출력
  data/         : train.tsv, val.tsv, test.tsv, vocab_ko.json, vocab_en.json
  results/data/ : length_hist.png, stats.json
"""
import os
import re
import json
import random
import unicodedata
from collections import Counter

import matplotlib
matplotlib.use("Agg")                  # 화면 없는 서버에서도 그래프 저장
import matplotlib.pyplot as plt
from datasets import load_dataset

# ===================== 설정 =====================
SEED = 42
N_RAW = 400_000                        # 정제·필터로 줄어들 것을 감안해 넉넉히 추출
N_TRAIN, N_VAL, N_TEST = 300_000, 5_000, 5_000
LENGTH_PERCENTILE = 95                 # 언어별 이 백분위 길이까지만 사용
DATA_DIR = "data"
RES_DIR = os.path.join("results", "data")
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]   # PAD=0, UNK=1, BOS=2, EOS=3 (Practice 7과 같은 순서)

HANGUL = re.compile(r"[가-힣]")


# ---------- 1. 불러오기 ----------
DATASET = "nayohan/025_daily_translation"   # AIHub 025 일상생활 및 구어체 한-영 (수업 지정 12m 통합본의 하위 데이터셋)


def load_raw():
    """행마다 원문 언어(source)가 en 또는 ko -> (ko, en) 순서로 맞춤. 번역문은 사람 번역(target_text) 사용"""
    ds = load_dataset(DATASET, split="train")
    print(f"전체 {len(ds):,}쌍 / 열 {ds.column_names}")
    ds = ds.shuffle(seed=SEED).select(range(N_RAW))
    pairs, direction = [], Counter()
    for src_lang, src_text, tgt_text in zip(ds["source"], ds["source_text"], ds["target_text"]):
        direction[src_lang] += 1
        if src_lang == "ko":
            pairs.append((src_text, tgt_text))       # 원문 한국어 -> (ko, en)
        elif src_lang == "en":
            pairs.append((tgt_text, src_text))       # 원문 영어   -> (ko, en)
    print("원문 언어 분포:", dict(direction))
    return pairs, dict(direction)


# ---------- 2. 기본 정제 ----------
def normalize(s):
    s = unicodedata.normalize("NFC", s or "")    # 분해된 한글(ㅎ+ㅏ+ㄴ) -> 완성형(한), Practice 7 15쪽
    s = re.sub(r"\s+", " ", s).strip()          # 탭·줄바꿈·연속 공백 -> 공백 하나 (tsv 저장용)
    return s


def clean(pairs):
    out, seen, drop = [], set(), Counter()
    for ko, en in pairs:
        ko, en = normalize(ko), normalize(en)
        if len(ko) <= 1 or len(en) <= 1:
            drop["too_short"] += 1
        elif not HANGUL.search(ko) or HANGUL.search(en):
            drop["mixed_language"] += 1          # ko에 한글이 없거나 en에 한글이 섞임
        elif (ko, en) in seen:
            drop["duplicate"] += 1
        else:
            seen.add((ko, en))
            out.append((ko, en))
    return out, dict(drop)


# ---------- 3. 길이 분포 + 필터 ----------
def percentile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))]


def length_filter(pairs):
    ko_len = [len(ko) for ko, _ in pairs]
    en_len = [len(en) for _, en in pairs]
    max_ko = percentile(ko_len, LENGTH_PERCENTILE)
    max_en = percentile(en_len, LENGTH_PERCENTILE)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name, lens, cut in [(axes[0], "Korean", ko_len, max_ko),
                                (axes[1], "English", en_len, max_en)]:
        ax.hist(lens, bins=range(0, percentile(lens, 99) + 2), color="#4a7ab5")
        ax.axvline(cut, color="#d1495b", linestyle="--", label=f"p{LENGTH_PERCENTILE} = {cut}")
        ax.set_title(f"{name} sentence length")
        ax.set_xlabel("characters")
        ax.set_ylabel("count")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RES_DIR, "length_hist.png"), dpi=120)
    plt.close(fig)

    kept = [(ko, en) for ko, en in pairs if len(ko) <= max_ko and len(en) <= max_en]
    info = {
        "max_ko_chars": max_ko,
        "max_en_chars": max_en,
        "ko_mean": round(sum(ko_len) / len(ko_len), 1),
        "en_mean": round(sum(en_len) / len(en_len), 1),
    }
    return kept, info


# ---------- 4. 분할 ----------
def split(pairs):
    need = N_VAL + N_TEST + N_TRAIN
    if len(pairs) < need:
        raise ValueError(f"남은 문장 {len(pairs):,}개 < 필요 {need:,}개 -> N_RAW를 늘리세요")
    random.Random(SEED).shuffle(pairs)
    val = pairs[:N_VAL]
    test = pairs[N_VAL:N_VAL + N_TEST]
    train = pairs[N_VAL + N_TEST:need]
    return train, val, test


def save_tsv(pairs, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("ko\ten\n")
        for ko, en in pairs:
            f.write(f"{ko}\t{en}\n")


# ---------- 5. 문자 사전 ----------
def build_vocab(sentences):
    counter = Counter(ch for s in sentences for ch in s)
    itos = SPECIALS + sorted(counter)
    return {ch: i for i, ch in enumerate(itos)}   # 문자 -> ID


def unk_rate(sentences, vocab):
    total = sum(len(s) for s in sentences)
    unk = sum(ch not in vocab for s in sentences for ch in s)
    return round(unk / total, 5)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    stats = {"seed": SEED}

    raw, direction = load_raw()
    stats["dataset"] = DATASET
    stats["n_raw"] = len(raw)
    stats["source_language"] = direction

    cleaned, drop = clean(raw)
    stats["n_after_clean"] = len(cleaned)
    stats["dropped_clean"] = drop

    filtered, length_info = length_filter(cleaned)
    stats["length"] = length_info
    stats["n_after_length_filter"] = len(filtered)

    train, val, test = split(filtered)
    for name, pairs in [("train", train), ("val", val), ("test", test)]:
        save_tsv(pairs, os.path.join(DATA_DIR, f"{name}.tsv"))
    stats["split"] = {"train": len(train), "val": len(val), "test": len(test)}

    for lang, idx in [("ko", 0), ("en", 1)]:
        vocab = build_vocab(p[idx] for p in train)
        with open(os.path.join(DATA_DIR, f"vocab_{lang}.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False)
        stats[f"vocab_{lang}"] = {
            "size": len(vocab),
            "unk_rate_val": unk_rate([p[idx] for p in val], vocab),
            "unk_rate_test": unk_rate([p[idx] for p in test], vocab),
        }

    with open(os.path.join(RES_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\n예시:")
    for ko, en in train[:3]:
        print(f"  {ko}  ->  {en}")


if __name__ == "__main__":
    main()
