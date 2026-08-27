import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands #hand initialization
mp_drawing = mp.solutions.drawing_utils #drawing initialization
mp_style = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0) #camera initialization
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')) #use MJPEG (less USB bandwidth, needed for usbip passthrough)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
with mp_hands.Hands(
    max_num_hands=2,#initialize max number of hands
    min_detection_confidence=0.5
) as hands:
    while cap.isOpened():
        ok, frame = cap.read() #read the frame
        if not ok:
            print("Ignoring empty camera frame.")
            continue
        actual_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #convert the frame to RGB from BGR
        results = hands.process(actual_frame) #process the frame to detect hands

        if results.multi_hand_landmarks: #if hands are detected
            for hands_lm in results.multi_hand_landmarks: #iteriere durch die erkannten Händen auf der Kamera
                mp_drawing.draw_landmarks(
                    actual_frame, #draw the landmarks
                    hands_lm, #draw the landmarks of the detected hand
                    mp_hands.HAND_CONNECTIONS, #draw the connections between the landmarks
                    mp_style.get_default_hand_landmarks_style(), #draw the landmarks with default style
                    mp_style.get_default_hand_connections_style() #draw the connections with default style
                )
        cv2.imshow('Hand Tracking', cv2.cvtColor(actual_frame, cv2.COLOR_RGB2BGR)) #show the frame with the detected hands
        if cv2.waitKey(1) & 0xFF == ord("q"): #if the user presses the ESC key, exit the loop
            break

cap.release() #release the camera
cv2.destroyAllWindows() #destroy all windows    


