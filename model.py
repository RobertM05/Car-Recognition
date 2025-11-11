from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Input
from cartrain import train_dataset, validation_dataset
import tensorflow as tf

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)


base_model.trainable = False

inputs = Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
outputs = Dense(len(train_dataset.class_names), activation='softmax')(x)

model = Model(inputs, outputs)

model.summary()

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    'D:\CarRecognition\Car Brand Classification Dataset\test',
    image_size=(224, 224),
    batch_size=32,
    label_mode='categorical'
)
loss, accuracy = model.evaluate(test_dataset)
printf("Test accuracy: {:.2f}%".format(accuracy * 100))
