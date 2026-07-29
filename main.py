import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os

from keras.utils import image_dataset_from_directory, load_img, img_to_array
from keras.models import Sequential
from keras import layers
from keras.callbacks import EarlyStopping
from keras.losses import BinaryCrossentropy

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.utils import class_weight


train_path = "Plants_2/train"
val_path = "Plants_2/valid"
test_path = "Plants_2/test"


healthy = 0
diseased = 0

for folder in os.listdir(train_path):
    folder_path = os.path.join(train_path, folder)

    if "healthy" in folder.lower():
        healthy += len(os.listdir(folder_path))
    else:
        diseased += len(os.listdir(folder_path))

print("=== INITIAL STATE ===")
print("Healthy:", healthy)
print("Diseased:", diseased)

plt.bar(["Healthy", "Diseased"], [healthy, diseased])
plt.title("Initial distribution")
plt.show()


img_size = (128, 128)
batch_size = 32


train_data = image_dataset_from_directory(
    train_path,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=True
)

val_data = image_dataset_from_directory(
    val_path,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

test_data = image_dataset_from_directory(
    test_path,
    image_size=img_size,
    batch_size=batch_size,
    shuffle=False
)

class_names = train_data.class_names
print("Classes:", class_names)


plt.figure(figsize=(15,10))

for i, class_name in enumerate(class_names):
    class_path = os.path.join(train_path, class_name)

    img_name = os.listdir(class_path)[0]
    img_path = os.path.join(class_path, img_name)

    img = load_img(img_path, target_size=(128,128))

    plt.subplot(4,6,i+1)
    plt.imshow(img)


    short_name = class_name.split('(')[0]
    plt.title(short_name[:15], fontsize=8)

    plt.axis("off")

plt.tight_layout()
plt.show()



def map_labels(image, label):
    class_name = tf.gather(class_names, label)
    class_name = tf.strings.lower(class_name)

    is_healthy = tf.strings.regex_full_match(class_name, ".*healthy.*")
    is_diseased = tf.logical_not(is_healthy)

    return image, tf.cast(is_diseased, tf.int32)

train_data = train_data.map(map_labels)
val_data = val_data.map(map_labels)
test_data = test_data.map(map_labels)


normalization_layer = layers.Rescaling(1./255)

train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
val_data = val_data.map(lambda x, y: (normalization_layer(x), y))
test_data = test_data.map(lambda x, y: (normalization_layer(x), y))


AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_data = val_data.cache().prefetch(buffer_size=AUTOTUNE)
test_data = test_data.cache().prefetch(buffer_size=AUTOTUNE)


y_train = []
for x, y in train_data.unbatch():
    y_train.append(y.numpy())

class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)


data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])


def cnn_model():
    model = Sequential([
        layers.Input(shape=(128,128,3)),

        data_augmentation,

        layers.Conv2D(32, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),

        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),

        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.0003),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model

cnn = cnn_model()
cnn.summary()


es = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True
)


history_cnn = cnn.fit(
    train_data,
    validation_data=val_data,
    epochs=30,
    class_weight=class_weights,
    callbacks=[es]
)


plt.figure(figsize=(12,5))


plt.subplot(1,2,1)
plt.plot(history_cnn.history['accuracy'], label='train')
plt.plot(history_cnn.history['val_accuracy'], label='validation')
plt.title('CNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


plt.subplot(1,2,2)
plt.plot(history_cnn.history['loss'], label='train')
plt.plot(history_cnn.history['val_loss'], label='validation')
plt.title('CNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()



model = cnn

y_true = []
y_pred = []

for x, y in test_data:
    preds = model.predict(x)
    preds = np.round(preds).flatten()

    y_true.extend(y.numpy())
    y_pred.extend(preds)

y_true = np.array(y_true)
y_pred = np.array(y_pred).astype(int)

print("Accuracy:", accuracy_score(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=["Healthy", "Diseased"]))


cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Diseased"]).plot()
plt.show()


correct_images = []
wrong_images = []

for images, labels in test_data:
    preds = cnn.predict(images)
    preds = np.round(preds).flatten()

    for i in range(len(images)):
        if preds[i] == labels[i]:
            correct_images.append((images[i], labels[i], preds[i]))
        else:
            wrong_images.append((images[i], labels[i], preds[i]))


plt.figure(figsize=(12,5))
plt.suptitle("Correctly classified images")

for i in range(6):
    img, true, pred = correct_images[i]

    plt.subplot(2,3,i+1)
    plt.imshow(img.numpy())

    label = "Healthy" if true == 0 else "Diseased"
    plt.title(f"T: {label} | OK", color="green")

    plt.axis("off")

plt.tight_layout()
plt.show()


plt.figure(figsize=(12,5))
plt.suptitle("Misclassified images")

for i in range(min(6, len(wrong_images))):
    img, true, pred = wrong_images[i]

    plt.subplot(2,3,i+1)
    plt.imshow(img.numpy())

    true_label = "Healthy" if true == 0 else "Diseased"
    pred_label = "Healthy" if pred == 0 else "Diseased"

    plt.title(f"T: {true_label}\nP: {pred_label}", color="red")

    plt.axis("off")

plt.tight_layout()
plt.show()


predict_path = "Plants_2/images to predict"

for file in os.listdir(predict_path):
    img_path = os.path.join(predict_path, file)

    img = load_img(img_path, target_size=(128,128))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)

    label = "Diseased" if pred[0][0] > 0.5 else "Healthy"
    print(file, "→", label)