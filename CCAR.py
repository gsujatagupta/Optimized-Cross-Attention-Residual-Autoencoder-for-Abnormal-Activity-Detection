import numpy as np
import random
import CA_RAC

def chaotic_map(x, a=0.6):
    return 4 * a * x * (1 - x)

def initialize_population(population_size, dimension, search_space):
    return np.random.uniform(search_space[0], search_space[1], size=(population_size, dimension))



def reptile_search_optimization(X_train,y_train,X_val, y_val,
        population_size=30,
        dimension=10,
        iterations=100,
        LB=-5,
        UB=5):

    X = np.random.uniform(LB, UB, (population_size, dimension))

    fitness = np.array([objective_function(x) for x in X])

    best_idx = np.argmin(fitness)
    Best = X[best_idx].copy()
    best_fitness = fitness[best_idx]

    beta = 0.1
    epsilon = 1e-8


    for t in range(1, iterations + 1):
        ES = 2 * np.random.rand() * (1 - t / iterations)
        for i in range(population_size):
            R = (Best - X[i]) / (Best + epsilon)
            M = np.mean(X[i])
            P = (X[i] - M) / ((UB - LB) + epsilon)
            new_X = X[i].copy()
            for j in range(dimension):
                rand = np.random.rand()
                if t <= iterations / 2:
                    if t <= iterations / 4:
                        eta = Best[j] * P[j]
                        new_X[j] = Best[j] - beta * eta - R[j] * rand
                    else:
                        new_X[j] = Best[j] * X[i][j] * ES * rand
                else:
                    if t <= 3 * iterations / 4:
                        eta = Best[j] * P[j]
                        new_X[j] = Best[j] * P[j] * rand
                    else:
                        eta = Best[j] * P[j]
                        new_X[j] = Best[j] - eta * epsilon - R[j] * rand
            new_X = np.clip(new_X, LB, UB)
            new_fitness = objective_function(new_X)

            if new_fitness < fitness[i]:
                X[i] = new_X
                fitness[i] = new_fitness

                if new_fitness < best_fitness:
                    best_fitness = new_fitness
                    Best = new_X.copy()
    return Best, best_fitness

def objective_function(X_train,y_train,X_val, y_val):
    
    input_shape = X_train[0].shape 
    num_class = len(np.unique(y_train))
    clf = CA_RAC.CA_RAC_model(X_train,y_train,X_val, y_val)
    model = clf.build_model(input_shape,num_class)
    model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_val, y_val), verbose=0)
    _, accuracy = model.evaluate(X_val, y_val, verbose=0)
    
    return 1 - accuracy  # Minimize the error (lower is better)





