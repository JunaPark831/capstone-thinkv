"""방법 4 · 은닉 상태 탐침(기록 부분): 토큰마다 은닉 벡터를 저장한다. 분류기 학습은 probe.py.
전부 저장하면 레이어당 약 1.1GB(13만 토큰 × 4096칸 × 2바이트)라 4개 간격으로 9개만 둔다(약 10GB).
"""
import torch

KIND = "hidden"
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28, 32]     # 0 = 임베딩(문맥을 못 봄, 대조용), 32 = 마지막 레이어 출력
CHANNELS = [f"h{l}" for l in LAYERS]


def measure(hidden_states):
    """hidden_states: 레이어마다 (1, T, 차원) → (고른 레이어, T, 차원), 16비트로 줄여 저장"""
    return torch.stack([hidden_states[l][0] for l in LAYERS if l < len(hidden_states)]).half()
