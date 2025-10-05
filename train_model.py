import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ================================
# 1️⃣ LOAD THE LANDMARK DATA
# ================================
data = pd.read_csv("landmarks.csv")

# Separate labels (gesture names) and features (landmark coordinates)
X = data.drop("label", axis=1)  # all columns except 'label'
y = data["label"]               # only 'label' column

print("✅ Data loaded successfully")
print("Total samples:", len(X))
print("Number of gestures:", len(y.unique()))

# ================================
# 2️⃣ ENCODE LABELS (TEXT → NUMBERS)
# ================================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded)

print("Encoded gesture labels:", list(le.classes_))

# ================================
# 3️⃣ SPLIT DATA INTO TRAIN/TEST SETS
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ================================
# 4️⃣ BUILD THE NEURAL NETWORK
# ================================
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(y_categorical.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("✅ Model created successfully")

# ================================
# 5️⃣ TRAIN THE MODEL
# ================================
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# ================================
# 6️⃣ EVALUATE THE MODEL
# ================================
loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Model accuracy: {accuracy*100:.2f}%")

# ================================
# 7️⃣ SAVE THE MODEL & LABELS
# ================================
model.save("gesture_model.h5")
np.save("label_classes.npy", le.classes_)

print("🎉 Model training completed and saved as 'gesture_model.h5'")
