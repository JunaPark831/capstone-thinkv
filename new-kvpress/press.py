"""새 방법이 낸 유형 라벨로 KV 캐시를 압축한다.
압축 방식은 3단계 ThinKV(thinkv/press.py: 유형별 양자화 + 예산을 넘으면 퇴출) 그대로이고, 128토큰 구간의 라벨을 정하는 부분만 바꾼다:
토큰마다 유형을 정하고, 구간 라벨은 직전 구간 토큰들의 다수결로 한다(ThinKV 도 직전 구간에서 잰 값으로 이번 구간 라벨을 정한다).
방법 1~3은 값 하나이므로 '이번 풀이에서 지금까지 나온 값'의 3분위수로 토큰마다 낮음·중간·높음을 나눈다(압축하면 값의 분포가 달라져서 미리 잰 경계를 못 쓴다).
"""
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from transformers import LogitsProcessor

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common  # noqa: E402
import thinkv.press as tp  # noqa: E402
from thinkv.press import ThinKVPress  # noqa: E402

M1, M2, M3 = (common.method(n) for n in common.METHODS[:3])
WORDS = common.load_py(HERE / "5_type_words/method_a.py").WORDS          # {"R": "Reasoning:", "E": "Execution:", "T": "Transition:"}
SCALAR = ("attention_distance", "prompt_mass", "entropy")


@dataclass
class NewPress(ThinKVPress):
    source: str = "entropy"            # attention_distance | prompt_mass | entropy | probe | words
    order: str = "RTE"                 # 방법 1~3: 값이 낮은 3분의 1 → order[0], 가운데 → order[1], 높은 3분의 1 → order[2]
    classify: Callable | None = None   # 은닉 벡터 (차원,) → "E"/"R"/"T". probe 의 라벨, 그리고 방법 5-B 가 단어를 넣을지 정할 때
    hidden_layer: int = 32             # classify 가 볼 은닉 상태 번호 (4_hidden_probe/measure.py 의 LAYERS 와 같은 번호)
    decode: Callable | None = None     # 토큰 번호 → 글자. words 가 글에서 유형 단어를 찾을 때

    def reset(self):
        super().reset()
        if self.source not in ("attention_distance", "prompt_mass"):
            tp.MEASURE_LAYER = -1                                         # 어텐션을 안 쓰는 방법은 측정을 끈다
        self.sig, self.types = [], []                                     # 토큰마다 하나씩: 값(방법 1~3) 또는 유형(방법 4·5)
        self.tail, self.cur, self.last_type = "", "R", None

    def _phi(self, q, k, scaling):                                        # thinkv/press.py 의 어텐션 훅이 self.layer 에서 토큰마다 부른다
        H, Hkv = q.shape[1], k.shape[1]
        row = ((q[0, :, 0].view(Hkv, H // Hkv, -1) @ k[0].transpose(-1, -2)) * scaling).float().softmax(-1).mean((0, 1))[None]
        g = torch.tensor([row.shape[1] - 1], device=row.device)           # 캐시의 마지막 칸 = 지금 토큰 (프롬프트와 최근 토큰은 퇴출되지 않는다)
        if self.source == "attention_distance":
            v = M1.measure(row, g, self.prompt_len)[M1.CHANNELS.index("recent64"), 0]
        else:
            v = M2.measure(row, g, self.prompt_len)[M2.CHANNELS.index("prompt"), 0]
        self.sig.append(float(v))
        return torch.zeros(())

    def _on_logits(self, mod, inp, out):
        if out.shape[1] == 1:                                             # 프롬프트를 읽는 첫 통과는 뺀다
            self.sig.append(float(M3.measure(out[0])[M3.CHANNELS.index("entropy"), 0]))

    def _on_hidden(self, h):
        self.last_type = self.classify(h[0, -1])
        if h.shape[1] == 1 and self.source == "probe":
            self.types.append(self.last_type)

    def _on_token(self, mod, args):
        if args[0].shape[1] == 1:
            self.tail = (self.tail + self.decode(int(args[0][0, 0])))[-16:]
            self.cur = next((t for t, w in WORDS.items() if self.tail.endswith(w)), self.cur)
            self.types.append(self.cur)

    def _label(self, m):
        a, val = (m - 2) * self.tau, float("nan")
        if m == 1:
            lab = "R"                                                     # 첫 구간은 아직 본 것이 없다 (ThinKV 와 같게)
        elif self.source in SCALAR:
            x = np.array(self.sig[:a + self.tau])
            assert len(x) == a + self.tau, (len(x), a + self.tau)
            grade = np.digitize(x[a:], np.quantile(x, [1 / 3, 2 / 3]))    # 토큰마다 낮음 0 · 중간 1 · 높음 2
            lab, val = self.order[np.bincount(grade, minlength=3).argmax()], float(x[a:].mean())
        else:
            block = self.types[a:a + self.tau]
            assert len(block) == self.tau, (len(block), self.tau)
            lab = Counter(block).most_common(1)[0][0]
        self.log["labels"].append(lab)
        self.log["phi_block"].append(val)
        return lab

    @contextmanager
    def __call__(self, model):
        hooks, old = [], tp.phi_win256_mid
        tp.phi_win256_mid = self._phi
        if self.source == "entropy":
            hooks.append(model.lm_head.register_forward_hook(self._on_logits))
        if self.classify:
            layers = model.model.layers
            if self.hidden_layer >= len(layers):                          # 마지막 번호 = 마지막 정규화까지 지난 출력
                hooks.append(model.model.norm.register_forward_hook(lambda mod, inp, out: self._on_hidden(out)))
            else:                                                         # 그 밖의 번호 = 그 레이어로 들어가는 값
                hooks.append(layers[self.hidden_layer].register_forward_pre_hook(
                    lambda mod, args, kwargs: self._on_hidden(args[0] if args else kwargs["hidden_states"]), with_kwargs=True))
        if self.source == "words":
            hooks.append(model.model.embed_tokens.register_forward_pre_hook(self._on_token))
        try:
            with super().__call__(model):
                yield
        finally:
            tp.phi_win256_mid = old
            for h in hooks:
                h.remove()


class Inserter(LogitsProcessor):
    """방법 5-B: generate 의 logits_processor. 생각 글의 첫머리와 문단이 끝난 자리에서 분류기(press.last_type)가 지금 구간과 다른 유형을
    말하면 그 유형 단어의 토큰을 차례로 강제로 쓰게 한다. marks = 넣은 횟수."""

    def __init__(self, press, word_ids, is_break, think_end=None):
        self.press, self.word_ids, self.is_break, self.think_end = press, word_ids, is_break, think_end
        self.queue, self.typ, self.thinking, self.first, self.marks = [], None, True, True, 0

    def __call__(self, input_ids, scores):
        last = int(input_ids[0, -1])
        self.thinking = self.thinking and last != self.think_end          # 생각이 끝난 뒤(답 부분)에는 넣지 않는다
        if not self.queue and self.thinking and (self.first or self.is_break(last)) and self.press.last_type != self.typ:
            self.typ = self.press.last_type
            self.queue = list(self.word_ids[self.typ])
            self.marks += 1
        self.first = False
        if self.queue:
            forced = self.queue.pop(0)
            scores = torch.full_like(scores, float("-inf"))
            scores[0, forced] = 0
        return scores
