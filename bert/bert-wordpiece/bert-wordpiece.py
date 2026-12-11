def wordpiece_tokenize(text: str, vocab: dict,
                       unk_token: str = "[UNK]", max_word_length: int = 100) -> list:
    """
    Returns the WordPiece tokens as a list of strings.
    """
    vocab = set(vocab)
    result = []

    for word in text.lower().split():
        pieces = []

        if len(word) <= max_word_length:
            while word:
                prefix = "##" if pieces else ""

                for i in range(len(word), 0 , -1):
                    token = prefix + word[:i]
                    if token in vocab:
                        pieces.append(token)
                        word = word[i:]
                        break

                else:
                    break
        result.extend([unk_token] if word else pieces)

    return result
                

        