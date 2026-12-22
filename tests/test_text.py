import unicodedata

from vnrag.text import clean_text, split_sentences, tokenize


def test_clean_text_composes_decomposed_vietnamese():
    decomposed = unicodedata.normalize("NFD", "Quyền của người lao động")
    assert decomposed != "Quyền của người lao động"
    assert clean_text(decomposed) == "Quyền của người lao động"


def test_clean_text_drops_invisible_characters_and_extra_spaces():
    assert clean_text("\ufeffLuật\u200b  Căn\xa0cước \r\n  2023 ") == "Luật Căn cước\n2023"


def test_tokenize_is_case_and_normalisation_insensitive():
    assert tokenize("LAO ĐỘNG") == tokenize(unicodedata.normalize("NFD", "lao động"))


def test_tokenize_adds_bigrams_for_compound_words():
    assert tokenize("hợp đồng lao động") == [
        "hợp", "đồng", "lao", "động", "hợp_đồng", "đồng_lao", "lao_động",
    ]  # fmt: skip


def test_tokenize_keeps_document_numbers_and_numbers_whole():
    assert "45/2019/qh14" in tokenize("Bộ luật số 45/2019/QH14")
    assert "3.254" in tokenize("gồm 3.254 câu")


def test_split_sentences_handles_uppercase_vietnamese_initials():
    assert split_sentences("Câu một. Đây là câu hai. Ấn tượng!") == [
        "Câu một.",
        "Đây là câu hai.",
        "Ấn tượng!",
    ]


def test_split_sentences_does_not_split_before_lowercase():
    assert split_sentences("Theo ts. nguyễn văn a thì đúng.") == ["Theo ts. nguyễn văn a thì đúng."]
