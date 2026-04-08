import numpy as np
from sklearn.decomposition import PCA

def PCAnalysis(features):
    
    pca = PCA(n_components=2)  
    
    pca.fit(features)
    
    reduced_features = pca.transform(features)
    
    principal_components = pca.components_ 
    explained_variance_ratio = pca.explained_variance_ratio_  

    return reduced_features