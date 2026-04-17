import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model('model.h5')

emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']

# Try camera index 0 (change to 1 if not working)
cap = cv2.VideoCapture(0)

# Check if camera opened
if not cap.isOpened():
    print(" Camera not opened. Try changing index to 1")
    exit()

# Load face detector
facecasc = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

while True:
    ret, frame = cap.read()

    # Safety check
    if not ret or frame is None:
        print(" Failed to capture frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = facecasc.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]

        try:
            roi = cv2.resize(roi, (48, 48))
        except:
            continue

        roi = roi / 255.0
        roi = np.reshape(roi, (1, 48, 48, 1))

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]

        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255,255,255), 2)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

    cv2.imshow("Emotion Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()