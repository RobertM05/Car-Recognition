import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


train_dataset = tf.keras.utils.image_dataset_from_directory(
    'D:/CarRecognition/Car Brand Classification Dataset/train',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    'D:/CarRecognition/Car Brand Classification Dataset/val',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    'D:/CarRecognition/Car Brand Classification Dataset/test',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)
print(train_dataset.class_names)
