from transformer.tokenizer import CharTokenizer


def test_round_trip():
    text = "hello world"
    tokenizer = CharTokenizer(text)
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text


def test_vocab_size_matches_unique_chars():
    text = "aabbbcccc"
    tokenizer = CharTokenizer(text)
    assert tokenizer.vocab_size == 3


def test_encode_returns_ids_in_valid_range():
    text = "the quick brown fox"
    tokenizer = CharTokenizer(text)
    ids = tokenizer.encode(text)
    assert all(0 <= idx < tokenizer.vocab_size for idx in ids)


def test_deterministic_mapping_across_instances():
    text = "same text, same vocab"
    tokenizer_a = CharTokenizer(text)
    tokenizer_b = CharTokenizer(text)
    assert tokenizer_a.char_to_id == tokenizer_b.char_to_id


def test_unknown_character_raises_key_error():
    tokenizer = CharTokenizer("abc")
    try:
        tokenizer.encode("abcd")
        raised = False
    except KeyError:
        raised = True
    assert raised
