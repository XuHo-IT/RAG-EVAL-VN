"""Cho phép test logic thuần mà không phải cài torch/sentence-transformers.

`rag.chunking` và `eval.metrics` import model ở cấp module, nên chỉ cần import
chúng là kéo theo cả stack ~2 GB và, ở lần chạy đầu, 6–7 GB trọng số model.
Test ở đây chỉ kiểm phần cắt chunk và tính điểm — những phần không cần model —
nên các module nặng được thay bằng bản giả trước khi import.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeTokenizer:
    """Tokenizer tách theo khoảng trắng — đủ để kiểm logic cắt và gộp chunk.

    Không mô phỏng subword. Các test chỉ khẳng định hành vi theo *số* token nên
    không phụ thuộc vào cách tách token cụ thể của model thật.
    """

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Giữ lại từ để decode dựng lại được văn bản; chunk_fixed encode rồi
        # decode trên cùng một instance nên trạng thái này là đủ.
        self._words = text.split()
        return list(range(len(self._words)))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        words = getattr(self, "_words", [])
        return " ".join(words[i] for i in ids if i < len(words))


class _FakeEmbedder:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()


def _install_stubs() -> None:
    """Đặt module giả vào sys.modules trước khi code thật import chúng."""
    if "models" not in sys.modules:
        models = types.ModuleType("models")
        # chunking._get_tokenizer() dùng get_embedder(name).tokenizer
        models.get_embedder = lambda name=None: _FakeEmbedder()  # type: ignore[attr-defined]
        models.get_reranker = lambda: None  # type: ignore[attr-defined]
        models.get_llm = lambda: (None, None)  # type: ignore[attr-defined]
        sys.modules["models"] = models

    if "rag.embedding" not in sys.modules:
        embedding = types.ModuleType("rag.embedding")
        embedding.embed_texts = lambda texts, model=None: np.zeros(  # type: ignore[attr-defined]
            (len(texts), 8), dtype=np.float32
        )
        sys.modules["rag.embedding"] = embedding


_install_stubs()
