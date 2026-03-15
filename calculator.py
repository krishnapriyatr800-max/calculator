import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

number_list = []
result = 0

def count_fingers(hand_landmarks, hand_label):
    finger_tips = [8, 12, 16, 20]
    thumb_tip = 4

    fingers = []

    # ----- Thumb Detection (Fixed) 
    if hand_label == "Right":
        if hand_landmarks.landmark[thumb_tip].x < hand_landmarks.landmark[thumb_tip - 1].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:  # Left Hand
        if hand_landmarks.landmark[thumb_tip].x > hand_landmarks.landmark[thumb_tip - 1].x:
            fingers.append(1)
        else:
            fingers.append(0)

    # ----- Other Fingers -----
    for tip in finger_tips:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1), fingers

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            hand_label = results.multi_handedness[0].classification[0].label
            total_fingers, finger_status = count_fingers(handLms, hand_label)

            # Show detected number
            cv2.putText(img, f'Number: {total_fingers}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 👍 Thumbs up = Add numbers
            if finger_status == [1, 0, 0, 0, 0]:
                if len(number_list) >= 2:
                    result = sum(number_list)
                number_list = []

            # ✊ Fist = Clear
            if total_fingers == 0:
                number_list = []
                result = 0

            # Store numbers (avoid continuous adding)
            if total_fingers > 0 and total_fingers <= 5:
                if len(number_list) < 2:
                    number_list.append(total_fingers)
                    cv2.waitKey(500)

    cv2.putText(img, f'Result: {result}', (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Gesture Calculator", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()