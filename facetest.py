import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Configuration Setup
# Point this to the exact path of your downloaded model file
model_path = 'face_landmarker.task'

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,  # Set True if you want to track expressions/smiles
    output_facial_transformation_matrixes=False,
    num_faces=1,  # Max number of faces to track simultaneously
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5
)

# 2. Initialize the Face Landmarker
detector = vision.FaceLandmarker.create_from_options(options)

# 3. Handle Webcam Capture
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Empty camera frame ignored.")
        continue

    # Mirror the frame for a more natural selfie-view experience
    frame = cv2.flip(frame, 1)

    # MediaPipe Tasks require converting the image array to an mp.Image object
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    # 4. Perform Inference
    detection_result = detector.detect(mp_image)

    # 5. Extract and Draw Face Points
    if detection_result.face_landmarks:
        h, w, _ = frame.shape

        # Loop through each detected face mesh
        for face_landmarks in detection_result.face_landmarks:
            for landmark in face_landmarks:
                # Convert normalized coordinates (0.0 to 1.0) into actual pixel locations
                cx, cy = int(landmark.x * w), int(landmark.y * h)

                # Draw a tiny green circle at every facial point
                cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

    # Display the processed frame
    cv2.imshow('MediaPipe Tasks Face Tracking', frame)

    # Press 'q' on your keyboard to close the window safely
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

# Clean up and release system resources
cap.release()
cv2.destroyAllWindows()
