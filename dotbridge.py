"""
DotBridge X - demo: camera -> OCR -> text -> speech

Keys (click the camera window first):
  SPACE = capture page, run OCR, show text, read it aloud
  R     = repeat last text
  S     = stop speaking
  Q     = quit

Install:
  pip install opencv-python pytesseract pyttsx3
  (also install the Tesseract program itself on your PC)
"""
import sys
import threading
import cv2
import pytesseract
import pyttsx3

# ---- SETTINGS -------------------------------------------------------------
# Iriun Webcam shows up as a normal camera number.
# 0 = laptop camera, 1 = Iriun (change to 0 if you see the laptop camera).
CAMERA_SOURCE = 1

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

SPEECH_RATE = 150
# ---------------------------------------------------------------------------

last_text = ""
speak_lock = threading.Lock()
stop_flag = threading.Event()


def speak(text):
    """Speak in a background thread so the camera preview does not freeze."""
    def run():
        with speak_lock:
            stop_flag.clear()
            engine = pyttsx3.init()
            engine.setProperty("rate", SPEECH_RATE)
            # speak sentence by sentence so S (stop) works
            for line in text.split("\n"):
                if stop_flag.is_set():
                    break
                if line.strip():
                    engine.say(line)
                    engine.runAndWait()
            engine.stop()
    threading.Thread(target=run, daemon=True).start()


def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def clean(text):
    lines = [" ".join(l.split()) for l in text.splitlines()]
    return "\n".join(l for l in lines if l)


def main():
    global last_text
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera could not be opened. Check CAMERA_SOURCE / Iriun app.")
        sys.exit(1)

    print("Ready. SPACE = read page | R = repeat | S = stop | Q = quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame from camera.")
            break

        view = frame.copy()
        cv2.putText(view, "SPACE: read | R: repeat | S: stop | Q: quit",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("DotBridge X", view)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            print("\nCapturing...")
            cv2.imwrite("capture.jpg", frame)
            text = clean(pytesseract.image_to_string(preprocess(frame)))
            if not text:
                print("No text found. Adjust light/angle and try again.")
                speak("No text found")
                continue
            last_text = text
            print("----- TEXT -----")
            print(text)
            print("----------------")
            speak(text)

        elif key == ord("r") and last_text:
            speak(last_text)

        elif key == ord("s"):
            stop_flag.set()

        elif key == ord("q"):
            stop_flag.set()
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()