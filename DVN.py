import tensorflow as tf
from tensorflow.keras.applications import VGG16, DenseNet121
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model

def DenseNetEnclosedVGG16(input_shape):
    # Define DenseNet121 model with ImageNet weights
    densenet_model = DenseNet121(include_top=False, weights='imagenet', input_shape=input_shape)

    # Freeze all layers in DenseNet121
    for layer in densenet_model.layers:
        layer.trainable = False

    # Get the output of the final convolutional layer of DenseNet121
    densenet_output = densenet_model.output

    # Add Global Average Pooling layer to reduce spatial dimensions
    pooling_layer = GlobalAveragePooling2D()(densenet_output)

    # Define VGG16 model with ImageNet weights
    vgg16_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)

    # Freeze all layers in VGG16
    for layer in vgg16_model.layers:
        layer.trainable = False

    # Get the output of the final convolutional layer of VGG16
    vgg16_output = vgg16_model.output

    # Add Global Average Pooling layer to reduce spatial dimensions
    vgg16_pooling_layer = GlobalAveragePooling2D()(vgg16_output)

    # Concatenate the output of DenseNet121 and VGG16
    concatenated_output = tf.keras.layers.Concatenate()([pooling_layer, vgg16_pooling_layer])

    dense_layer = Dense(512, activation='relu')(concatenated_output)

    # Add output layer with softmax 
    output_layer = Dense(64, activation='softmax')(dense_layer)

    combined_model = Model(inputs=[densenet_model.input, vgg16_model.input], outputs=output_layer)

    return combined_model



