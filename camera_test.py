import cv2

# Open camera (0 = default webcam / Iriun)
cap = cv2.VideoCapture(1)

while True:

    ret, frame = cap.read()   # Read image

    if not ret:
        print("Camera not working")
        break

    cv2.imshow("Camera", frame)  # Show image

    if cv2.waitKey(1) == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
