import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


def greedy_caption(model, tokenizer, image_feature, max_length):
    """Generate caption with greedy decoding."""
    in_text = ['<startseq>']

    for i in range(max_length - 1):
        sequence = tokenizer.texts_to_sequences([' '.join(in_text)])[0]
        sequence = pad_sequences([sequence], maxlen=max_length, padding='post')

        yhat = model.predict([image_feature[np.newaxis, ...], sequence], verbose=0)
        yhat = yhat[0, i, :]

        word_index = np.argmax(yhat)
        word = tokenizer.index_word.get(word_index, None)
        if word is None:
            break
        if word == '<endseq>':
            break
        in_text.append(word)

    return ' '.join(in_text[1:])


def beam_search_caption(model, tokenizer, image_feature, max_length, beam_width=3):
    """Beam search stub and concept.

    For better accuracy:
      - Track top K partial captions with scores.
      - At each time step, expand each candidate by top vocab options.
      - Keep top K by cumulative log probability.
      - Finish when end token is reached or max length.
    """
    sequences = [(['<startseq>'], 0.0)]

    for _ in range(max_length - 1):
        all_candidates = []
        for seq, score in sequences:
            if seq[-1] == '<endseq>':
                all_candidates.append((seq, score))
                continue

            sequence = tokenizer.texts_to_sequences([' '.join(seq)])[0]
            sequence = pad_sequences([sequence], maxlen=max_length, padding='post')
            yhat = model.predict([image_feature[np.newaxis, ...], sequence], verbose=0)
            yhat = yhat[0, len(seq)-1, :]

            top_indices = np.argsort(yhat)[-beam_width:][::-1]
            for idx in top_indices:
                word = tokenizer.index_word.get(int(idx), None)
                if word is None:
                    continue
                candidate = (seq + [word], score - np.log(yhat[idx] + 1e-10))
                all_candidates.append(candidate)

        ordered = sorted(all_candidates, key=lambda tup: tup[1])
        sequences = ordered[:beam_width]

    return ' '.join(sequences[0][0][1:])
