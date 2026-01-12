from __future__ import annotations

from typing import Iterable, Optional, Sequence

from sglang.srt.utils.common import get_bool_env_var

RETURN_LOGIT = get_bool_env_var("RETURN_LOGIT")


class LogprobValue(float):

    __slots__ = ("logit",)

    def __new__(cls, value: float, logit: Optional[float] = None):
        obj = super().__new__(cls, value)
        obj.logit = logit
        return obj

    def __getnewargs__(self):
        return (float(self), self.logit)


def _to_list(values: Optional[Sequence | Iterable]):
    if values is None:
        return None
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)


def wrap_logprobs_with_logits(logprobs, logits: Optional[Sequence | Iterable] = None, force_tuple: bool = False):

    if logprobs is None:
        return None

    logprob_list = _to_list(logprobs)
    logits_list = _to_list(logits)

    if logits_list is not None and len(logprob_list) != len(logits_list):
        raise ValueError("Mismatch between logprobs and logits lengths: " f"{len(logprob_list)} vs {len(logits_list)}")

    wrapped = [
        LogprobValue(
            float(logprob),
            float(logits_list[idx]) if logits_list is not None else None,
        )
        for idx, logprob in enumerate(logprob_list)
    ]

    if force_tuple or isinstance(logprobs, tuple):
        return tuple(wrapped)
    return wrapped
