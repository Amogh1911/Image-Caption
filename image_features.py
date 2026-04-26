import os
import pickle
import numpy as np
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array


def build_image_encoder(include_top=False, pooling=None):
    """Build InceptionV3 backbone. for spatial attention use pooling=None (output 7x7x2048)."""
    base_model = InceptionV3(weights='imagenet', include_top=include_top, pooling=pooling)
    return base_model


def preprocess_image(image_path, target_size=(299, 299)):
    """Load and preprocess image for InceptionV3."""
    img = load_img(image_path, target_size=target_size)
    arr = img_to_array(img)  # (299, 299, 3)
    arr = np.expand_dims(arr, axis=0)  # (1, 299, 299, 3)
    arr = preprocess_input(arr)
    return arr


def extract_image_features(image_paths, encoder, output_pkl_path, spatial=False):
    """Extract features for each image and save as pickle.

    - if spatial: returns (49,2048) for attention.
    - else: returns (2048,) with global avg pool.
    """
    features = {}
    for path in image_paths:
        arr = preprocess_image(path)
        f = encoder.predict(arr, verbose=0)
        if spatial:
            # f.shape = (1,7,7,2048)
            f = f.reshape((7 * 7, 2048))
        else:
            # f.shape = (1,2048)
            f = f.flatten()
        image_key = os.path.basename(path)
        features[image_key] = f

    with open(output_pkl_path, 'wb') as f_handle:
        pickle.dump(features, f_handle)

    return features


def load_features(pkl_path):
    with open(pkl_path, 'rb') as f_handle:
        return pickle.load(f_handle)
