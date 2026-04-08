import numpy as np
import ACHD
import DVN
import os
import warnings
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
import tensorflow as tf
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("paramiko").setLevel(logging.CRITICAL)


def main():
    
    """
    read test input ideo
    """
    print("\n")
    print("read input test video..\n")
    test_path = 'dataset/Anomaly-Videos-Part-1/Arrest/Arrest001_x264.mp4'
    
    video_frames = ACHD.load_video_frames(test_path)
    
    # display video
    ACHD.display_video(test_path)
    
    preprocessed_frames = ACHD.preprocess_frames(video_frames, (224, 224))
    
                  
    """
    select key frames - Absolute consecutive histogram difference
    """
    print("selecting key frames..\n")
    histogram_threshold = 100  
    keyframes = ACHD.select_keyframes(preprocessed_frames, histogram_threshold)
    
    """
    feature extraction - DenseNet enclosed VGG-16 network 
    """
    
    input_shape = keyframes[0].shape
    print("extract features..\n")
    # Extract spatial features
    densenet_vgg16_model = DVN.DenseNetEnclosedVGG16(input_shape)
    
    spatial_features = densenet_vgg16_model.predict([np.expand_dims(keyframes[0], axis=0), np.expand_dims(keyframes[0], axis=0)])
    
    # Extract temporal features 
    temporal_features = np.mean(spatial_features, axis=0)
    
    # Stack spatial and temporal features
    stacked_features = np.stack((spatial_features[0], temporal_features), axis=-1)
    
    """
    dimensionality reduction - principle component analysis 
    """
    import PCA
    print("\nreduce dimentionality of features..\n")
    reduced_feat = PCA.PCAnalysis(stacked_features)
    
    """
    Abnormality detection - An optimized cross attention based residual autoencoder
    """
    
    features = np.load('load_data/features.npy')
    labels = np.load('load_data/labels.npy')
    
    
    ###  split images values and gt ###
     
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(np.array(features),np.array(labels), test_size=0.3, random_state=42)
    
    import CA_RAC
    from tensorflow.keras.models import load_model
    print("testing..\n")
    
    model = tf.keras.models.load_model("Model/model.keras")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    clf = CA_RAC.CA_RAC_model(X_train,y_train,X_test,y_test)
    pred_vals = CA_RAC.predict_(model,X_test)
    pred_class = CA_RAC.test(model,reduced_feat,test_path)
    
    if pred_class ==1:
        print("Detection class : Abuse")
    
    if pred_class ==2:
        print("Detection class : Arrest")
    
    if pred_class ==3:
        print("Detection class : Arson")
    
    if pred_class ==4:
        print("Detection class : Assault")
    

if __name__ == "__main__":
    main()

