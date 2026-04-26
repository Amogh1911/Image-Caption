import os
import pickle
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint
from image_features import build_image_encoder, extract_image_features, load_features
from text_processor import load_flickr8k_captions, build_tokenizer, max_caption_length
from model_bridge_attention import build_caption_model


def build_caption_data(feature_map, captions_by_image, tokenizer, max_length):
    X1, X2, y = [], [], []
    for img_id, captions in captions_by_image.items():
        if img_id not in feature_map:
            continue
        img_feat = feature_map[img_id]
        # img_feat shape: (49,2048)
        for caption in captions:
            seq = tokenizer.texts_to_sequences([caption])[0]
            for i in range(1, len(seq)):
                in_seq = seq[:i]
                out_seq = seq[i]
                in_seq = np.pad(in_seq, (0, max_length - len(in_seq)), 'constant')
                X1.append(img_feat)
                X2.append(in_seq)
                y.append(out_seq)
    return np.array(X1, dtype='float32'), np.array(X2, dtype='int32'), np.expand_dims(np.array(y, dtype='int32'), -1)


def train(captions_file, images_dir, feature_pkl='flickr8k_features.pkl', batch_size=32, epochs=2, vocab_size=5000):
    if not os.path.exists(captions_file):
        raise FileNotFoundError(f'Captions file not found: {captions_file}')

    captions_by_image = load_flickr8k_captions(captions_file)
    max_len = max_caption_length(captions_by_image)
    tokenizer = build_tokenizer(captions_by_image, num_words=vocab_size)

    if not os.path.exists(feature_pkl):
        print('Extracting image features (this may take long)...')
        image_paths = [os.path.join(images_dir, name) for name in captions_by_image if os.path.exists(os.path.join(images_dir, name))]
        if not image_paths:
            raise FileNotFoundError(f'No images found in {images_dir}')
        encoder = build_image_encoder(include_top=False, pooling=None)
        extract_image_features(image_paths, encoder, feature_pkl, spatial=True)

    feature_map = load_features(feature_pkl)
    X1, X2, y = build_caption_data(feature_map, captions_by_image, tokenizer, max_len)

    model = build_caption_model(vocab_size=vocab_size, max_length=max_len, embedding_dim=256, units=512, merge_mode='add')
    checkpoint = ModelCheckpoint('caption_model.h5', save_best_only=True, monitor='loss', mode='min')

    model.fit([X1, X2], y, batch_size=batch_size, epochs=epochs, callbacks=[checkpoint], verbose=2)
    model.save('caption_model.final.h5')
    return model, tokenizer, max_len


if __name__ == '__main__':
    CAPTIONS_FILE = os.environ.get('FLICKR8K_CAPTIONS_FILE', r'C:\path\to\Flickr8k.token.txt')
    IMAGES_DIR = os.environ.get('FLICKR8K_IMAGES_DIR', r'C:\path\to\Flickr8k_images')
    FEATURE_PKL = os.environ.get('FLICKR8K_FEATURES_PKL', 'flickr8k_features.pkl')
    CHECKPOINT = os.environ.get('CAPTION_MODEL_CHECKPOINT', 'caption_model.h5')

    print(f'Using captions: {CAPTIONS_FILE}')
    print(f'Using images: {IMAGES_DIR}')
    print(f'Using features: {FEATURE_PKL}')
    print(f'Using checkpoint: {CHECKPOINT}')

    model, tokenizer, max_len = train(
        CAPTIONS_FILE,
        IMAGES_DIR,
        feature_pkl=FEATURE_PKL,
        batch_size=64,
        epochs=5,
        vocab_size=5000,
    )
    print('Training complete. Model saved to caption_model.final.h5')
