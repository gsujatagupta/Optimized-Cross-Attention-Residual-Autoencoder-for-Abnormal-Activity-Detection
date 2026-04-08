import os
import numpy as np



def training():

    ##  UCF-Crime Dataset  ##
    
    path_to_images = 'dataset/'
    
    features = []
    labels = []
    
    for root, dirs, files in os.walk(path_to_images, topdown = False):
        for name in files:
          if name.endswith('.mp4'):
              filename = os.path.join(root, name)
              print(filename)
              
              if 'Abuse' in filename:
                   labels.append(1)                 
              if 'Arrest' in filename:
                   labels.append(2)                   
              if 'Arson' in filename:
                   labels.append(3)
              if 'Assault' in filename:
                   labels.append(4)
       
              
              """
              select key frames - Absolute consecutive histogram difference
              """
              import ACHD
              
              video_frames = ACHD.load_video_frames(filename)
              preprocessed_frames = ACHD.preprocess_frames(video_frames, (128, 128))

              histogram_threshold = 100  
              keyframes = ACHD.select_keyframes(preprocessed_frames, histogram_threshold)


              """
              feature extraction - DenseNet enclosed VGG-16 network 
              """
              import DVN
              
              input_shape = keyframes[0].shape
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

              reduced_feat = PCA.PCAnalysis(stacked_features)
              
              features.append(reduced_feat[:,0])
              
    np.save('load_data/features.npy',features)
    np.save('load_data/labels.npy',labels)
    
    features = np.load('load_data/features.npy')
    labels = np.load('load_data/labels.npy')
    
    
    ###  split images values and gt ###
     
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(np.array(features),np.array(labels), test_size=0.2, random_state=42)

    
    """
    detecting the abnormal activity detection - optimized cross attention based residual autoencoder
    """
    import CA_RAC
    
    input_shape = X_train[0].shape 
    num_class = len(np.unique(y_train))
    clf = CA_RAC.CA_RAC_model(X_train,y_train,X_test,y_test)
    model = clf.build_model(input_shape,num_class)
    model.summary()
    
    '''
    :::   weight optimization using Circle chaotic assisted Reptile Search Optimization Algorithm ::::
    '''
    import CCAR
    
    best_solution, best_wt = CCAR.reptile_search_optimization(X_train,y_train,X_test, y_test)
    
    weights,biases = model.layers[1].get_weights(),model.layers[0].get_weights()
    optimal=weights[0]*best_wt
    
    optimal = [arr * best_wt for arr in weights]

    model.layers[1].set_weights(optimal)
    
    
    model.fit([X_train,X_train,],y_train,epochs=300,verbose=1)
    model.save("Model/model.keras")
