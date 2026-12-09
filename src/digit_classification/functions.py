import tensorflow as tf
from tensorflow import keras
import numpy as np
import yaml


def load_data():

    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()

    X_train = X_train / 255
    X_test = X_test / 255

    X_train_flattened = X_train.reshape(len(X_train), 28*28)
    X_test_flattened = X_test.reshape(len(X_test), 28*28)

    return X_train_flattened, y_train, X_test_flattened, y_test


def build_model(l1_units=128, l2_units=64):

    model = keras.Sequential([
        keras.layers.Dense(
            l1_units,
            activation='relu', #hidden layer 1
            input_shape=(784,) 
        ),

        keras.layers.Dense(
            l2_units,
            activation='relu' #hidden layer 2
        ),

        keras.layers.Dense(
            10, #num of classes
            activation='softmax' #output layer
        )
    ])

    model.compile(
        optimizer='sgd',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


import pickle


def train_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    epochs=10,
    batch_size=32
):
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size
    )

    with open('models/digit_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    loss, accuracy = model.evaluate(X_test, y_test)

    print(f"Testing Loss: {loss}, Testing Accuracy: {accuracy}")

    return model, loss, accuracy


if __name__ == "__main__":
    import yaml
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

    X_train, y_train, X_test, y_test = load_data()

    model = build_model(l1_units=config['model']['l1_units'], l2_units=config['model']['l2_units'])

    train_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=config['training']['epochs'],
        batch_size=config['training']['batch_size']
    )
