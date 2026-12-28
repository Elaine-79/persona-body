"""Write gate shared by manual tool saves and auto-distilled candidates.

Order: rule check -> exact hash (whitespace-normalized) -> vector near-duplicate
(cosine against every active row; a batch is gated sequentially and each accepted
candidate is written before the next one, so earlier batch items are already in
the table and take part in the comparison) -> save.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

from .embedder import validate_blob

DUP_THRESHOLD = 0.92
MIN_CHARS = 6
MAX_CHARS = 2000

_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)

# Pure acknowledgements / greetings. Compared after stripping punctuation,
# whitespace and symbols and lower-casing.
_SMALLTALK = frozenset(
    {
        "好", "好的", "好滴", "好嘞", "好呀", "好吧", "行", "行吧", "可以", "没问题", "是", "是的", "对", "对的",
        "收到", "了解", "明白", "明白啦", "知道了", "我知道了", "继续", "嗯", "嗯嗯", "哦", "哦哦", "噢",
        "谢谢", "谢谢你", "多谢", "辛苦了", "你好", "您好", "哈喽", "嗨", "在吗", "在不在",
        "晚安", "早安", "早上好", "晚上好", "哈哈", "哈哈哈", "哈哈哈", "呵呵",
        "ok", "okay", "k", "thanks", "thankyou", "thx", "hi", "hello", "hey", "bye", "goodbye", "yes", "no",
        "呀", "啊", "呢", "吧", "啦", "哦", "嘛", "哈", "哟", "哇", "噢", "好的好的", "收到收到",
    }
)
_SMALLTALK_WORDS = tuple(sorted(_SMALLTALK, key=len, reverse=True))

RULE_DETAILS = {
    "empty": "内容为空",
    "too_short": f"内容过短（少于 {MIN_CHARS} 字）",
    "too_long": f"内容过长（超过 {MAX_CHARS} 字，一条记忆应是一句可独立成立的话）",
    "smalltalk": "是寒暄/应酬，没有长期有用的事实",
}


def normalize_exact(text: str) -> str:
    """Whitespace-insensitive canonical form for exact duplicate detection."""
    return " ".join(text.split())


def exact_hash(text: str) -> str:
    return hashlib.sha256(normalize_exact(text).encode("utf-8")).hexdigest()


def rule_check(content) -> str | None:
    """Return a reason code if the candidate is rejected by rules, else None."""
    if not isinstance(content, str):
        return "empty"
    text = content.strip()
    if not text:
        return "empty"
    if len(text) < MIN_CHARS:
        return "too_short"
    if len(text) > MAX_CHARS:
        return "too_long"
    core = _NON_WORD_RE.sub("", text).lower()
    if not core:
        # only punctuation / symbols / emoji
        return "smalltalk"
    if core in _SMALLTALK or _only_smalltalk(core):
        return "smalltalk"
    # a single character repeated ("哈哈哈哈好", "嗯嗯嗯嗯嗯") carries no fact
    if len(set(core)) == 1 and len(core) <= 12:
        return "smalltalk"
    if unicodedata.category(text[0]) in {"So", "Sk"} and len(core) <= 2:
        return "smalltalk"
    return None


def _only_smalltalk(core: str) -> bool:
    """True when the whole string is a run of acknowledgements/particles.

    e.g. "收到，谢谢！" -> "收到谢谢" -> consumed by "收到" + "谢谢".
    A string with any leftover content word is not smalltalk.
    """
    if not core:
        return False
    pos = 0
    while pos < len(core):
        matched = None
        for word in _SMALLTALK_WORDS:
            if core.startswith(word, pos):
                matched = word
                break
        if matched is None:
            return False
        pos += len(matched)
    return pos > 0


def max_active_similarity(vec: np.ndarray, rows) -> tuple[str | None, float, int]:
    """Return (best_id, best_cosine, invalid_count) over stored active vectors.

    ``rows`` are sqlite Rows with ``id`` and ``vec``. Invalid vectors are skipped
    and counted; they never abort the gate.
    """
    q = np.asarray(vec, dtype=np.float32).reshape(-1)
    q_norm = float(np.linalg.norm(q.astype(np.float64)))
    if not np.isfinite(q_norm) or q_norm <= 0:
        return None, -1.0, 0
    best_id: str | None = None
    best = -1.0
    invalid = 0
    usable_ids: list[str] = []
    vecs: list[np.ndarray] = []
    norms: list[float] = []
    for row in rows:
        try:
            v, norm = validate_blob(row["vec"])
        except ValueError:
            invalid += 1
            continue
        usable_ids.append(row["id"])
        vecs.append(v)
        norms.append(norm)
    if not usable_ids:
        return None, best, invalid
    matrix = np.vstack(vecs).astype(np.float32)
    dots = matrix @ q
    scores = dots.astype(np.float64) / (np.asarray(norms) * q_norm)
    idx = int(np.argmax(scores))
    best = float(scores[idx])
    if not np.isfinite(best):
        return None, -1.0, invalid
    best_id = usable_ids[idx]
    return best_id, best, invalid
