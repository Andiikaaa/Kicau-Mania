import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
import os

# ================= AUDIO =================
pygame.mixer.init()
try:
    pygame.mixer.music.load("kicau_mania.mp3")
except:
    print("MP3 tidak ditemukan!")

# ================= MEDIAPIPE TASK =================
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

# FIX PATH MODEL
model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

detector = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Kamera tidak bisa dibuka!")
    exit()

# Set resolusi (penting biar tidak glitch)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ================= VIDEO =================
cat_video = cv2.VideoCapture("cat_dance.mp4")

if not cat_video.isOpened():
    print("❌ Video kucing tidak ditemukan!")

show_second_window = False
is_playing = False

WIN_W, WIN_H = 600, 450

print("--- MODE KICAU MANIA (API BARU) AKTIF ---")

frame_timestamp = 0

# ================= MAIN LOOP =================
while True:
    success, frame = cap.read()

    if not success or frame is None:
        print("⚠️ Frame kamera gagal, retry...")
        continue

    # Normalisasi frame biar tidak rusak
    frame = cv2.convertScaleAbs(frame)

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (WIN_W, WIN_H))

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    result = detector.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 1

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            x_pos = hand_landmarks[8].x

            # KIRI → ON
            if x_pos < 0.3 and not show_second_window:
                show_second_window = True
                if not is_playing:
                    pygame.mixer.music.play(-1)
                    is_playing = True

            # KANAN → OFF
            if x_pos > 0.7 and show_second_window:
                show_second_window = False
                pygame.mixer.music.stop()
                is_playing = False

            # gambar titik tangan
            for lm in hand_landmarks:
                cx = int(lm.x * WIN_W)
                cy = int(lm.y * WIN_H)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    cv2.imshow("Face Cam", frame)
    cv2.moveWindow("Face Cam", 50, 100)

    # ================= VIDEO KUCING =================
    if show_second_window:
        ret_cat, cat_frame = cat_video.read()

        if not ret_cat:
            cat_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_cat, cat_frame = cat_video.read()

        if cat_frame is not None:
            cat_frame = cv2.resize(cat_frame, (WIN_W, WIN_H))
            cv2.imshow("Kucing Joget", cat_frame)
            cv2.moveWindow("Kucing Joget", 50 + WIN_W + 10, 100)
    else:
        try:
            cv2.destroyWindow("Kucing Joget")
        except:
            pass

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================= CLEANUP =================
cap.release()
cat_video.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()