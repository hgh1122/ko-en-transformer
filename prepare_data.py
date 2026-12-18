"""
prepare_data.py - 공통 전처리 (모든 실험에서 한 번만 실행)
보고서: (2) 데이터 전처리

할 일
  1. 데이터셋 불러오기 (전체에서 seed 고정 무작위 추출)      [완료]
  2. 정제                                                    [TODO: 기준 결정 후]
  3. 길이 분포 기록 -> 길이 제한 결정 -> 필터                 [TODO: 히스토그램 확인 후]
  4. val / test 고정, train 30만 + 부분집합(10만, 20만) 저장  [완료]
  5. train(30만) 데이터로만 문자 사전 만들기 (모든 실험 공통) [완료]

출력
  data/         : train_100k.tsv, train_200k.tsv, train_300k.tsv, val.tsv, test.tsv,
                  vocab_ko.json, vocab_en.json
  results/data/ : stats.json
"""
import os
import json
import random
from collections import Counter

from datasets import load_dataset

# ===================== 설정 =====================
SEED = 42
N_RAW = 400_000                        # 정제·필터로 줄어들 것을 감안해 넉넉히 추출
N_VAL, N_TEST = 5_000, 5_000
TRAIN_SIZES = [100_000, 200_000, 300_000]   # 데이터 양 비교 실험 (작은 셋 = 큰 셋의 앞부분)
DATA_DIR = "data"
RES_DIR = os.path.join("results", "data")
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]   # PAD=0, UNK=1, BOS=2, EOS=3 (Practice 7과 같은 순서)


# ---------- 1. 불러오기 ----------
def load_raw():
    ds = load_dataset("nayohan/aihub-en-ko-translation-12m", split="train")
    print("전체 문장 수:", len(ds), "/ 열:", ds.column_names)
    print("첫 행:", ds[0])
    ko_col, en_col = "ko", "en"        # TODO: 위 출력에서 실제 열 이름 확인 후 맞추기
    ds = ds.shuffle(seed=SEED).select(range(N_RAW))
    return list(zip(ds[ko_col], ds[en_col]))     # [(ko, en), ...]


# ---------- 2. 정제 (TODO) ----------
def clean(pairs):
    return pairs, {}


# ---------- 3. 길이 필터 (TODO) ----------
def length_filter(pairs):
    return pairs


# ---------- 4. 분할 ----------
def split(pairs):
    need = N_VAL + N_TEST + max(TRAIN_SIZES)
    if len(pairs) < need:
        raise ValueError(f"남은 문장 {len(pairs)}개 < 필요 {need}개 -> N_RAW를 늘리세요")
    random.Random(SEED).shuffle(pairs)
    val = pairs[:N_VAL]
    test = pairs[N_VAL:N_VAL + N_TEST]
    train = pairs[N_VAL + N_TEST:need]           # 30만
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

    raw = load_raw()
    stats["n_raw"] = len(raw)

    cleaned, drop = clean(raw)
    stats["n_after_clean"] = len(cleaned)
    stats["dropped_clean"] = drop

    filtered = length_filter(cleaned)
    stats["n_after_length_filter"] = len(filtered)

    train, val, test = split(filtered)
    save_tsv(val, os.path.join(DATA_DIR, "val.tsv"))
    save_tsv(test, os.path.join(DATA_DIR, "test.tsv"))
    for n in TRAIN_SIZES:
        save_tsv(train[:n], os.path.join(DATA_DIR, f"train_{n // 1000}k.tsv"))
    stats["split"] = {"train": TRAIN_SIZES, "val": len(val), "test": len(test)}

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


if __name__ == "__main__":
    main()
