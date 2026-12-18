"""
model.py - Encoder-Decoder Transformer (한 -> 영 글자 단위 번역)
보고서: (3) 모델 설계

출발점: Practice 7의 TinyTransformer (Source Code 06~08)
바꾼 점 (이유는 decision_log.md "모델 설계")
  - 층 수 1 -> 3                  : 데이터 128문장 -> 30만 문장
  - 위치 정보 학습형 -> Sinusoidal : Lecture 6 15~16쪽, 길이 제한 없음
  - d_model 96 -> 256             : 헤드 1/4/8로 나누어떨어짐 (d_k = d_m / h, Lecture 6 30쪽)
  - FFN 192 -> 512                : d_model의 2배 비율 유지
  - 헤드 수                       : 실험 변수 (baseline 4 -> 1, 8 비교)

텐서 모양 표기: B = 배치, S = 한국어 길이, T = 영어 길이, D = d_model, h = 헤드 수
"""
import math

import torch
import torch.nn as nn

PAD, UNK, BOS, EOS = 0, 1, 2, 3          # prepare_data.py의 SPECIALS 순서와 같음


# ---------- 1. 위치 정보: Sinusoidal (Lecture 6, 15~16쪽) ----------
class SinusoidalPosition(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/D))"""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                                   # [max_len, 1]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # [D/2]
        pe = torch.zeros(max_len, d_model)                                        # [max_len, D]
        pe[:, 0::2] = torch.sin(pos * div)          # 짝수 차원
        pe[:, 1::2] = torch.cos(pos * div)          # 홀수 차원
        self.register_buffer("pe", pe)               # 학습하지 않는 고정값 (모델과 함께 저장)

    def forward(self, length):
        return self.pe[:length]                      # [L, D]


# ---------- 2. 디코더 한 층 (Practice 7 Source Code 07~08과 같은 구조) ----------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(3)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, causal, target_pad, source_pad):
        # (1) Masked self-attention: 지금까지 만든 영어 글자만 봄 (Lecture 6, 34~37쪽)
        h, _ = self.self_attn(x, x, x, attn_mask=causal,
                              key_padding_mask=target_pad, need_weights=False)
        x = self.norms[0](x + self.drop(h))                       # Add & Norm

        # (2) Cross-attention: 영어 글자(Q)가 한국어 표현(K, V) 중 어디를 볼지 (Lecture 6, 19쪽)
        h, attn = self.cross_attn(x, memory, memory, key_padding_mask=source_pad,
                                  need_weights=True, average_attn_weights=False)
        x = self.norms[1](x + self.drop(h))                       # attn: [B, h, T, S] 헤드별 가중치

        # (3) FFN (Lecture 6, 43쪽)
        x = self.norms[2](x + self.drop(self.ff(x)))
        return x, attn


# ---------- 3. 전체 모델 ----------
class TranslationTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, heads=4, layers=3, d_ff=512, dropout=0.0):
        super().__init__()
        assert d_model % heads == 0, "d_model은 헤드 수로 나누어떨어져야 함 (d_k = d_m / h)"
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.position = SinusoidalPosition(d_model)
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=d_ff,
                                       dropout=dropout, batch_first=True)
            for _ in range(layers)
        ])
        self.decoder = nn.ModuleList([DecoderLayer(d_model, heads, d_ff, dropout) for _ in range(layers)])
        self.output = nn.Linear(d_model, tgt_vocab)

    def embed(self, ids, table):
        # Practice 7과 같음: E(token) * sqrt(D) + P(position)
        return table(ids) * math.sqrt(self.d_model) + self.position(ids.size(1))   # [B, L, D]

    def encode(self, source):
        source_pad = source.eq(PAD)                           # [B, S] True = PAD 자리
        x = self.embed(source, self.src_embed)                # [B, S, D]
        for layer in self.encoder:
            x = layer(x, src_key_padding_mask=source_pad)     # Self-attention + FFN
        return x, source_pad                                  # memory [B, S, D]

    def decode(self, target, memory, source_pad):
        T = target.size(1)
        causal = torch.ones(T, T, dtype=torch.bool, device=target.device).triu(1)  # 미래 위치 True(차단)
        x = self.embed(target, self.tgt_embed)                # [B, T, D]
        attentions = []
        for layer in self.decoder:
            x, attn = layer(x, memory, causal, target.eq(PAD), source_pad)
            attentions.append(attn)                           # 층마다 [B, h, T, S]
        return self.output(x), attentions                     # logits [B, T, 영어 사전 크기]

    def forward(self, source, target):
        memory, source_pad = self.encode(source)
        return self.decode(target, memory, source_pad)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------- 확인용: python model.py ----------
if __name__ == "__main__":
    src_vocab, tgt_vocab = 2000, 120                          # 예시 크기 (실제 값은 vocab_*.json)
    source = torch.randint(4, src_vocab, (2, 10))             # [B=2, S=10]
    target = torch.randint(4, tgt_vocab, (2, 7))              # [B=2, T=7]
    source[1, 7:] = PAD                                       # 두 번째 문장은 뒤 3칸이 PAD

    # Lecture 6 41쪽 확인: 헤드 수를 바꿔도 전체 파라미터 수는 같은가
    for heads in [1, 4, 8]:
        model = TranslationTransformer(src_vocab, tgt_vocab, heads=heads)
        logits, attentions = model(source, target)
        print(f"heads={heads}: 파라미터 {count_parameters(model):,}개 | "
              f"logits {list(logits.shape)} | attention(마지막 층) {list(attentions[-1].shape)}")
