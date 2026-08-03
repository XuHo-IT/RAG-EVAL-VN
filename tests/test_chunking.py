"""Kiểm phần cắt chunk — logic thuần, không cần model (xem tests/conftest.py)."""

from __future__ import annotations

import numpy as np
import pytest

from rag.chunking import (
    _merge_pieces,
    _regex_split_sentences,
    chunk_fixed,
    chunk_recursive,
    count_tokens,
)

MODEL = "fake-model"


class TestChunkFixed:
    def test_van_ban_ngan_hon_size_thanh_mot_chunk(self):
        assert chunk_fixed("một hai ba", MODEL, size=10, overlap=2) == ["một hai ba"]

    def test_van_ban_rong_khong_sinh_chunk(self):
        assert chunk_fixed("", MODEL, size=10, overlap=2) == []
        assert chunk_fixed("   ", MODEL, size=10, overlap=2) == []

    def test_cat_thanh_nhieu_chunk_khi_dai_hon_size(self):
        text = " ".join(str(i) for i in range(20))
        chunks = chunk_fixed(text, MODEL, size=5, overlap=0)
        assert len(chunks) == 4
        assert chunks[0] == "0 1 2 3 4"

    def test_overlap_tao_phan_chong_lan(self):
        text = " ".join(str(i) for i in range(10))
        no_overlap = chunk_fixed(text, MODEL, size=5, overlap=0)
        with_overlap = chunk_fixed(text, MODEL, size=5, overlap=2)
        # Chồng lấn nghĩa là bước nhảy ngắn hơn nên sinh ra nhiều chunk hơn.
        assert len(with_overlap) > len(no_overlap)
        assert with_overlap[1].split()[0] == "3"

    def test_overlap_bang_size_khong_treo_vong_lap(self):
        # step = max(1, size - overlap) chặn bước nhảy 0; nếu không sẽ lặp vô hạn.
        text = " ".join(str(i) for i in range(12))
        chunks = chunk_fixed(text, MODEL, size=4, overlap=4)
        assert chunks  # kết thúc được, không treo
        assert all(count_tokens(c, MODEL) <= 4 for c in chunks)


class TestChunkRecursive:
    def test_ton_trong_ranh_gioi_doan_van(self):
        text = "Câu một ở đây.\n\nCâu hai ở đoạn khác."
        chunks = chunk_recursive(text, MODEL, size=4, overlap=0)
        assert len(chunks) >= 2

    def test_van_ban_ngan_hon_size_khong_bi_cat(self):
        # count_tokens(text) <= size nên _recursive_split trả nguyên văn bản.
        text = "a\n\nb\n\nc\n\nd"
        assert chunk_recursive(text, MODEL, size=10, overlap=0) == [text]

    def test_gop_cac_mau_nho_lai_khi_phai_cat(self):
        text = "a\n\nb\n\nc\n\nd"
        chunks = chunk_recursive(text, MODEL, size=2, overlap=0)
        # Bị cắt theo "\n\n" rồi gộp lại thành các chunk ~2 token.
        assert len(chunks) == 2
        assert chunks == ["a b", "c d"]

    def test_van_ban_rong_tra_ve_rong(self):
        assert chunk_recursive("", MODEL, size=10, overlap=2) == []


class TestMergePieces:
    def test_khong_vuot_qua_size_khi_co_the(self):
        pieces = ["một hai", "ba bốn", "năm sáu"]
        chunks = _merge_pieces(pieces, MODEL, size=4, overlap=0)
        for c in chunks:
            assert count_tokens(c, MODEL) <= 4

    def test_giu_duoi_lam_overlap(self):
        pieces = ["a", "b", "c", "d"]
        chunks = _merge_pieces(pieces, MODEL, size=2, overlap=1)
        # Mẩu cuối của chunk trước phải xuất hiện lại ở đầu chunk sau.
        assert chunks[1].split()[0] == chunks[0].split()[-1]

    def test_danh_sach_rong(self):
        assert _merge_pieces([], MODEL, size=10, overlap=2) == []


class TestSplitSentences:
    @pytest.mark.parametrize(
        "text,expected_count",
        [
            ("Câu một. Câu hai. Câu ba.", 3),
            ("Chỉ một câu thôi", 1),
            ("Hỏi gì? Trả lời! Hết.", 3),
        ],
    )
    def test_tach_cau_bang_regex(self, text, expected_count):
        assert len(_regex_split_sentences(text)) == expected_count

    def test_khong_tra_ve_cau_rong(self):
        assert all(s.strip() for s in _regex_split_sentences("A.  B.   C."))


def test_count_tokens_dem_theo_tokenizer():
    assert count_tokens("một hai ba", MODEL) == 3
    assert count_tokens("", MODEL) == 0


def test_numpy_san_sang():
    # conftest thay rag.embedding bằng bản giả; khẳng định nó dùng được.
    from rag.embedding import embed_texts

    assert np.asarray(embed_texts(["a", "b"])).shape == (2, 8)
