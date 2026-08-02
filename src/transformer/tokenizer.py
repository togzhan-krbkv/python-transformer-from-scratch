"""Character-level tokenizer: converts text to integer ids and back."""


class CharTokenizer:
    """Maps characters to integer ids and back, built from a fixed vocabulary.

    The vocabulary is the set of unique characters found in the text passed
    to the constructor, sorted for a deterministic mapping across runs and
    across separate instances built from the same text.
    """

    def __init__(self, text):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.char_to_id = {ch: idx for idx, ch in enumerate(chars)}
        self.id_to_char = {idx: ch for idx, ch in enumerate(chars)}

    def encode(self, text):
        """Convert a string to a list of integer ids.

        Raises KeyError if the string contains a character outside the
        vocabulary the tokenizer was built from.
        """
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids):
        """Convert a list (or array) of integer ids back to a string."""
        return "".join(self.id_to_char[int(idx)] for idx in ids)
