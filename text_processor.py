import os
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def clean_caption(caption: str) -> str:
    caption = caption.lower().strip()
    caption = re.sub(r"[^a-z0-9 ]+", " ", caption)
    caption = re.sub(r"\s+", " ", caption).strip()
    return caption


def load_flickr8k_captions(captions_file):
    captions_by_image = {}
    with open(captions_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            image_ref, caption = line.strip().split('\t')
            image_id = os.path.basename(image_ref)
            caption = clean_caption(caption)
            caption_tagged = f"<startseq> {caption} <endseq>"
            captions_by_image.setdefault(image_id, []).append(caption_tagged)
    return captions_by_image


def build_tokenizer(captions_by_image, num_words=None):
    all_captions = [cap for caps in captions_by_image.values() for cap in caps]
    tokenizer = Tokenizer(num_words=num_words, oov_token='<unk>')
    tokenizer.fit_on_texts(all_captions)
    return tokenizer


def max_caption_length(captions_by_image):
    return max(len(caption.split()) for caps in captions_by_image.values() for caption in caps)


def captions_to_sequences(captions, tokenizer, max_length):
    seqs = tokenizer.texts_to_sequences(captions)
    return pad_sequences(seqs, maxlen=max_length, padding='post')
