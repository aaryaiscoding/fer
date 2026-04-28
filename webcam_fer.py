from fer import FER
import cv2

# Use better face detection
detector = FER(mtcnn=True)

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # Detect emotions
    results = detector.detect_emotions(frame)

    # Loop through detected faces
    for result in results:
        x, y, w, h = result["box"]
        x, y = max(0, x), max(0, y)  # Fix negative coords

        emotions = result["emotions"]
        dominant_emotion = max(emotions, key=emotions.get)
        confidence = emotions[dominant_emotion]

        label = f"{dominant_emotion} ({confidence:.2f})"

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Put label
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Emotion Detector", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()