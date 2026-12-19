"""
train.py - 학습
보고서: (4) 학습 설정, (5) 학습 결과

출발점: Practice 7 qa_core.py 학습 코드 (Source Code 09~13)
  그대로: Teacher forcing, CrossEntropy(PAD 무시), AdamW, clip 1.0, seed 고정, epoch마다 train/valid loss
  변경  : 배치 32 -> 128, epoch 180 -> 30, 저장 기준 = valid loss 최저 epoch

사용법
  python train.py --config configs/exp1_baseline.json                       # 학습
  python train.py --config configs/exp1_baseline.json --max_steps 300       # 학습률 짧게 확인
  python train.py --config configs/exp1_baseline.json --max_steps 300 --lr 0.0005

출력
  checkpoints/<name>.pt          : valid loss가 가장 낮았던 모델 (+ 설정)
  results/<name>/history.csv     : epoch, train, valid, 시간
  results/<name>/loss.png        : loss 궤적 그래프
  results/<name>/steps.csv, step_loss.png : --max_steps 확인용
"""
import os
import sys
import csv
import json
import time
import random
import argparse

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import TranslationTransformer, count_parameters, PAD, UNK, BOS, EOS

DATA_DIR = "data"


# ---------- 1. 재현성 (Practice 7 Source Code 09) ----------
def setup(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- 2. 데이터 ----------
def load_vocab(lang):
    with open(os.path.join(DATA_DIR, f"vocab_{lang}.json"), encoding="utf-8") as f:
        return json.load(f)                          # {"<pad>": 0, ..., "한": 419, ...}


def load_pairs(name):
    with open(os.path.join(DATA_DIR, f"{name}.tsv"), encoding="utf-8") as f:
        next(f)                                      # 헤더(ko\ten) 건너뛰기
        return [line.rstrip("\n").split("\t") for line in f]


class PairDataset(Dataset):
    """한 쌍 -> (한국어 ID, 영어 ID) 가변 길이 텐서"""

    def __init__(self, pairs, vocab_ko, vocab_en):
        self.pairs, self.vocab_ko, self.vocab_en = pairs, vocab_ko, vocab_en

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ko, en = self.pairs[i]
        src = [self.vocab_ko.get(ch, UNK) for ch in ko] + [EOS]   # 사전에 없는 글자 -> UNK
        tgt = [self.vocab_en.get(ch, UNK) for ch in en]
        return torch.tensor(src), torch.tensor(tgt)


def collate(batch):
    """Teacher forcing (Practice 7 23쪽): 디코더 입력 = BOS + 정답, 맞힐 값 = 정답 + EOS"""
    src = [s for s, _ in batch]
    dec_in = [torch.cat([torch.tensor([BOS]), t]) for _, t in batch]
    labels = [torch.cat([t, torch.tensor([EOS])]) for _, t in batch]
    pad = lambda xs: pad_sequence(xs, batch_first=True, padding_value=PAD)  # 배치 안에서 가장 긴 길이로
    return pad(src), pad(dec_in), pad(labels)        # [B, S], [B, T], [B, T]


# ---------- 3. valid loss (Practice 7 Source Code 09~10) ----------
@torch.no_grad()
def token_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for src, dec_in, labels in loader:
        src, dec_in, labels = src.to(device), dec_in.to(device), labels.to(device)
        logits, _ = model(src, dec_in)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                                           ignore_index=PAD, reduction="sum")
        total += loss.item()
        count += labels.ne(PAD).sum().item()
    return total / count                             # PAD 제외 글자 하나당 평균


# ---------- 4. 그래프 ----------
def plot(xs, series, path, xlabel, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, ys in series.items():
        ax.plot(xs, ys, marker="o" if len(xs) <= 50 else None, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("cross-entropy loss (per token)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------- 5. 학습 (Practice 7 Source Code 11~13) ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_steps", type=int, default=0, help="0이면 전체 학습, 아니면 이 step 수만 돌고 종료")
    parser.add_argument("--lr", type=float, default=None, help="config의 학습률 대신 사용")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    if args.lr is not None:
        cfg["lr"] = args.lr
    name = cfg["name"] if not args.max_steps else f"lrcheck_lr{cfg['lr']}"
    out_dir = os.path.join("results", name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    device = setup(cfg["seed"])
    vocab_ko, vocab_en = load_vocab("ko"), load_vocab("en")
    train_set = PairDataset(load_pairs("train"), vocab_ko, vocab_en)
    valid_set = PairDataset(load_pairs("val"), vocab_ko, vocab_en)
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate)
    valid_loader = DataLoader(valid_set, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate)

    model = TranslationTransformer(len(vocab_ko), len(vocab_en), d_model=cfg["d_model"],
                                   heads=cfg["heads"], layers=cfg["layers"],
                                   d_ff=cfg["d_ff"], dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    print(f"[{name}] device={device} | 파라미터 {count_parameters(model):,}개 | "
          f"train {len(train_set):,} / valid {len(valid_set):,} | "
          f"1 epoch = {len(train_loader):,} step | 설정 {cfg}")

    history, step_log, step, diverged = [], [], 0, False
    best_valid = float("inf")
    start = time.perf_counter()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total, count = 0.0, 0
        epoch_start = time.perf_counter()
        # 진행 막대: 터미널에서만 표시 (nohup 로그 파일에는 epoch 요약 줄만 남김)
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg['epochs']}", unit="step",
                   disable=not sys.stderr.isatty(), dynamic_ncols=True, leave=False)
        for src, dec_in, labels in bar:
            src, dec_in, labels = src.to(device), dec_in.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)                         # 기울기 초기화
            logits, _ = model(src, dec_in)                                # Forward  [B, T, V]
            loss = criterion(logits.flatten(0, 1), labels.flatten())      # Loss     [B*T, V] vs [B*T]
            loss.backward()                                               # Backward
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)             # Clip
            optimizer.step()                                              # Update

            if not torch.isfinite(loss):                                  # 발산 감지 (학습률 확인용)
                print(f"step {step}: loss가 {loss.item()} -> 발산. 학습률을 낮춰 보세요.")
                step_log.append((step, float("nan")))
                diverged = True
                break
            n = labels.ne(PAD).sum().item()
            total += loss.item() * n
            count += n
            step += 1
            if step % 20 == 0:
                bar.set_postfix(loss=f"{loss.item():.3f}")

            if args.max_steps:                                            # 학습률 확인 모드
                step_log.append((step, loss.item()))
                if step % 50 == 0:
                    print(f"step {step:4d} loss={loss.item():.4f}")
                if step >= args.max_steps:
                    break

        if diverged or (args.max_steps and step >= args.max_steps):
            break
        if args.max_steps:                                                # 확인 모드는 valid 생략
            continue

        valid = token_loss(model, valid_loader, device)
        elapsed = time.perf_counter() - epoch_start
        history.append({"epoch": epoch, "train": total / count, "valid": valid, "seconds": round(elapsed, 1)})
        mark = ""
        if valid < best_valid:                                            # valid loss 최저일 때만 저장
            best_valid = valid
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "valid": valid},
                       os.path.join("checkpoints", f"{name}.pt"))
            mark = " <- 저장"
        done_time = time.perf_counter() - start
        remain = done_time / epoch * (cfg["epochs"] - epoch)                  # 지금까지 epoch 평균으로 남은 시간 추정
        print(f"epoch={epoch:3d}/{cfg['epochs']} ({epoch / cfg['epochs']:.0%}) train={total / count:.4f} "
              f"valid={valid:.4f} ({elapsed:.0f}초, 남은 예상 {remain / 60:.0f}분){mark}", flush=True)

        with open(os.path.join(out_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train", "valid", "seconds"])
            writer.writeheader()
            writer.writerows(history)
        plot([h["epoch"] for h in history],
             {"train": [h["train"] for h in history], "valid": [h["valid"] for h in history]},
             os.path.join(out_dir, "loss.png"), "epoch", f"{name} loss")

    total_time = time.perf_counter() - start
    if args.max_steps:
        with open(os.path.join(out_dir, "steps.csv"), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("step", "loss")] + step_log)
        plot([s for s, _ in step_log], {f"lr={cfg['lr']}": [l for _, l in step_log]},
             os.path.join(out_dir, "step_loss.png"), "step", f"learning rate check (lr={cfg['lr']})")
    memory = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0
    print(f"총 {total_time:.0f}초 | GPU 최대 메모리 {memory:.2f} GB | 결과: {out_dir}")


if __name__ == "__main__":
    main()
