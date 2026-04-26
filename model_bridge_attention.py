import tensorflow as tf
from tensorflow.keras import layers, Model


def build_attention(hidden_size):
    """Bahdanau-style additive soft attention."""
    image_features = layers.Input(shape=(49, 2048), name='image_features')  # (None,49,2048)
    hidden_state = layers.Input(shape=(hidden_size,), name='hidden_state')  # (None,hidden)

    # Expand hidden state to (None,1,hidden)
    hidden_with_time_axis = layers.Reshape((1, hidden_size))(hidden_state)

    # alignment score: (None,49,1)
    score = layers.Activation('tanh')(
        layers.Dense(hidden_size)(image_features) + layers.Dense(hidden_size)(hidden_with_time_axis)
    )

    attention_weights = layers.Softmax(axis=1)(layers.Dense(1)(score))  # (None,49,1)

    context_vector = attention_weights * image_features  # (None,49,2048)
    context_vector = tf.reduce_sum(context_vector, axis=1)  # (None,2048)

    return Model(inputs=[image_features, hidden_state], outputs=[context_vector, attention_weights], name='Attention')


def build_caption_model(vocab_size, max_length, embedding_dim=256, units=512, merge_mode='add'):
    """Build the multimodal caption generator with visual attention and merge bridge."""
    image_input = layers.Input(shape=(49, 2048), name='image_input')  # output of CNN patches
    seq_input = layers.Input(shape=(max_length,), name='seq_input')

    # Text encoder / decoder
    embedding = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True, name='word_embedding')(seq_input)
    lstm_out, state_h, state_c = layers.LSTM(units, return_sequences=True, return_state=True, name='lstm_decoder')(embedding)

    attention_model = build_attention(units)
    context_vector, att_weights = attention_model([image_input, state_h])  # using last hidden state

    # Project vectors to same dim for merge
    context_seq = layers.RepeatVector(max_length)(context_vector)  # (None,max_length,2048)
    context_proj = layers.TimeDistributed(layers.Dense(units, activation='tanh'), name='context_project')(context_seq)  # (None,max_length,units)
    lstm_proj = layers.TimeDistributed(layers.Dense(units, activation='tanh'), name='lstm_project')(lstm_out)  # (None,max_length,units)

    if merge_mode == 'add':
        merged = layers.Add(name='merge_add')([lstm_proj, context_proj])
    else:
        merged = layers.Concatenate(name='merge_concat')([lstm_proj, context_proj])
        merged = layers.TimeDistributed(layers.Dense(units, activation='tanh'), name='merge_dense')(merged)

    outputs = layers.TimeDistributed(layers.Dense(vocab_size, activation='softmax'), name='output')(merged)

    model = Model(inputs=[image_input, seq_input], outputs=outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

    return model
