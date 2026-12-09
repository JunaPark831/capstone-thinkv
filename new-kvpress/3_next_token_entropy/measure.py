"""방법 3 · 다음 토큰 엔트로피: 모델이 다음 토큰을 얼마나 망설이는가.
entropy = 다음 토큰 확률분포의 엔트로피(0 = 한 토큰으로 확신, 클수록 후보가 많음), top1 = 가장 높은 후보의 확률.
어텐션이 필요 없어 빠르고, 레이어 구분이 없다(마지막 출력에서만 나온다).
"""
import torch

KIND = "logits"
CHANNELS = ["entropy", "top1"]


def measure(logits):
    """logits (T, 어휘 수) → (채널, T)"""
    logp = torch.log_softmax(logits.float(), -1)
    p = logp.exp()
    return torch.stack([-(p * logp).sum(-1), p.amax(-1)])
