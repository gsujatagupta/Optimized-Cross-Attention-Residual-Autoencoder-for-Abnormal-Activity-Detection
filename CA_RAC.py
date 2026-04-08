import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Concatenate
from tensorflow.keras.models import Model

class CA_RAC_model:
    def __init__(self,X_train,y_train,X_test,y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    def cross_attention(self,x, y):
        # Compute attention weights
        similarity_matrix = tf.matmul(x, y, transpose_b=True)
        attention_weights_x = tf.nn.softmax(similarity_matrix, axis=2)
        attention_weights_y = tf.nn.softmax(similarity_matrix, axis=1)
        
        # Weighted sum of x and y
        attended_x = tf.matmul(attention_weights_x, y)
        attended_y = tf.matmul(attention_weights_y, x)
        
        return attended_x, attended_y
    
    def build_autoencoder(self,input_shape):
        inputs = Input(shape=input_shape)
        
        # Encoder
        conv1 = Conv1D(64, 3, activation='relu', padding='same')(inputs)
        conv2 = Conv1D(128, 3, activation='relu', padding='same')(conv1)
        
        # Decoder
        decoded = Conv1D(1, 3, activation='sigmoid', padding='same')(conv2)
        
        return Model(inputs, decoded)
    
    def build_model(self,input_shape,num_class):
        inputs_x = Input(shape=input_shape)
        inputs_y = Input(shape=input_shape)
        attended_x, attended_y = self.cross_attention(inputs_x, inputs_y)
        autoencoder = self.build_autoencoder(input_shape)
        autoencoder.compile(optimizer='adam', loss='mse')
        
        encoded_x = autoencoder(inputs_x)
        encoded_y = autoencoder(inputs_y)
    
        concatenated = Concatenate()([Flatten()(encoded_x), Flatten()(encoded_y), Flatten()(attended_x), Flatten()(attended_y)])
        dense = Dense(128, activation='relu')(concatenated)
        outputs = Dense(1, activation='softmax')(dense)
        
        model = Model(inputs=[inputs_x, inputs_y], outputs=outputs)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        return model
    

