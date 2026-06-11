import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)

handDetector = vision.HandLandmarker.create_from_options(options)

base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5
)

faceDetector = vision.FaceLandmarker.create_from_options(options)

base_options = python.BaseOptions(model_asset_path='pose_landmarker_full.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

bodyDetector = vision.PoseLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    face_detection_result = faceDetector.detect(mp_image)
    hand_detection_result = handDetector.detect(mp_image)
    body_detection_result = bodyDetector.detect(mp_image)

    if hand_detection_result.hand_landmarks:
        h, w, _ = frame.shape
        for hand_landmarks in hand_detection_result.hand_landmarks:
            for landmark in hand_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    if face_detection_result.face_landmarks:
        h, w, _ = frame.shape

        for face_landmarks in face_detection_result.face_landmarks:
            for landmark in face_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)

                cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

    if body_detection_result.pose_landmarks:
        h, w, _ = frame.shape

        for pose_landmarks in body_detection_result.pose_landmarks:
            for landmark in pose_landmarks:
                cx, cy = int(landmark.x * w), int(landmark.y * h)

                cv2.circle(frame, (cx, cy), 7, (0, 255, 0), -1)

    cv2.imshow('Modern MediaPipe Tasks', frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()