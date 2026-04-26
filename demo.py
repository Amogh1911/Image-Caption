import numpy as np
from image_features import build_image_encoder, extract_image_features
from text_processor import build_tokenizer, captions_to_sequences, max_caption_length
from model_bridge_attention import build_caption_model
from inference import greedy_caption


def dummy_data_generator(features, captions_by_image, tokenizer, max_length, batch_size=4):
    image_ids = list(captions_by_image.keys())
    vocab_size = len(tokenizer.word_index) + 1

    while True:
        img_batch = np.zeros((batch_size, 49, 2048), dtype='float32')
        seq_batch = np.zeros((batch_size, max_length), dtype='int32')
        tgt_batch = np.zeros((batch_size, max_length, 1), dtype='int32')

        for i in range(batch_size):
            img_id = image_ids[i % len(image_ids)]
            img_batch[i] = np.tile(features[img_id].reshape((1, 2048)), (49, 1))
            caption = captions_by_image[img_id][0]
            seq = tokenizer.texts_to_sequences([caption])[0]

            for t in range(1, min(len(seq), max_length)):
                seq_batch[i, t-1] = seq[t-1]
                tgt_batch[i, t-1, 0] = seq[t]

        yield ([img_batch, seq_batch], tgt_batch)


if __name__ == '__main__':
    print('=== Demo pipeline smoke test ===')

    # Create dummy feature + captions
    dummy_feats = {'img1.jpg': np.random.rand(2048).astype('float32')}
    dummy_caps = {'img1.jpg': ['<startseq> a dog plays in park <endseq>']}

    tokenizer = build_tokenizer(dummy_caps)
    max_len = max_caption_length(dummy_caps)
    vocab_size = len(tokenizer.word_index) + 1

    model = build_caption_model(vocab_size=vocab_size, max_length=max_len, embedding_dim=128, units=256, merge_mode='add')
    print(model.summary())

    gen = dummy_data_generator(dummy_feats, dummy_caps, tokenizer, max_len, batch_size=2)
    x, y = next(gen)
    print('x image:', x[0].shape, 'x seq:', x[1].shape, 'y:', y.shape)

    # Quick training step
    model.fit(x, y, epochs=1, verbose=1)

    # Inference
    image_feature = np.tile(dummy_feats['img1.jpg'].reshape((1, 2048)), (49, 1))
    caption = greedy_caption(model, tokenizer, image_feature, max_len)
    print('Predicted caption:', caption)
