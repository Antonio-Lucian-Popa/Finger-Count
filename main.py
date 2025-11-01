import cv2
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Configurare MediaPipe Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# Indicii importante în modelul Mediapipe:
# 0: wrist
# Thumb: 1,2,3,4 (tip = 4)
# Index: 5,6,7,8 (tip = 8)
# Middle: 9,10,11,12 (tip = 12)
# Ring: 13,14,15,16 (tip = 16)
# Pinky: 17,18,19,20 (tip = 20)

cap = cv2.VideoCapture(0)
prev_time = 0

def fingers_up(hand_landmarks, hand_label):
    """
    Returneaza o lista de 5 valori booleene pentru fiecare deget (Thumb -> Pinky),
    True daca degetul este ridicat.
    hand_label e 'Left' sau 'Right' (din clasificarea MediaPipe).
    Folosim coordonate normalizate (0..1).
    """
    lm = hand_landmarks.landmark

    fingers = []

    # THUMB: comparăm coordonata x a vârfului (4) cu cea a landmark-ului 3 (ips)
    # pentru a decide dacă e ridicat. Semnul condiției depinde de mâna detectată.
    thumb_tip_x = lm[4].x
    thumb_ip_x = lm[3].x
    if hand_label == "Right":
        fingers.append(thumb_tip_x < thumb_ip_x)  # pentru mâna dreaptă: degetul mare "în stânga" e ridicat
    else:
        fingers.append(thumb_tip_x > thumb_ip_x)  # pentru mâna stângă: invers

    # PENTRU celelalte 4 degete: if tip.y < pip.y -> deget ridicat (y crește în jos în imagine)
    tips_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    for tip, pip in zip(tips_ids, pip_ids):
        fingers.append(lm[tip].y < lm[pip].y)

    return fingers

while True:
    ret, frame = cap.read()
    if not ret:
        print("Nu am putut porni camera.")
        break

    # Oglindim imaginea ca să fie ca un mirror (optional)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convertim BGR -> RGB pentru MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    count = 0
    if results.multi_hand_landmarks:
        # folosim prima mana detectata
        hand_landmarks = results.multi_hand_landmarks[0]

        # identificare hand label (Left/Right) dacă este disponibil
        hand_label = "Unknown"
        if results.multi_handedness:
            try:
                hand_label = results.multi_handedness[0].classification[0].label
            except Exception:
                hand_label = "Unknown"

        # calculam care degete sunt ridicate
        up_list = fingers_up(hand_landmarks, hand_label)
        count = sum(up_list)

        # desenam landmark-urile
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # desenez puncte si index-uri pentru debugging (opțional)
        for idx, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
            # cv2.putText(frame, str(idx), (cx+4, cy+4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)

        # afisam ce degete sunt sus in consola (pentru debugging)
        # ordine: Thumb, Index, Middle, Ring, Pinky
        # print(up_list)

    # Afisare numar pe ecran
    cv2.rectangle(frame, (0,0), (170,60), (0,0,0), -1)  # fundal semi opac (simplu)
    cv2.putText(frame, f"Degete: {count}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)

    # Print in consola (update la fiecare frame)
    print(f"Degete ridicate: {count}", end="\r")

    # fps display (optional)
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (w-110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.imshow("Finger Counter", frame)

    # apasa 'q' pentru iesire
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
