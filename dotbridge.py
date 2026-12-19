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
import re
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
OCR_LANG = "eng"
USE_ROI = True   # True = after SPACE, drag a box around the text before OCR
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
            for sent in re.split(r"(?<=[.!?])\s+", text):
                if stop_flag.is_set():
                    break
                if sent.strip():
                    engine.say(sent)
                    engine.runAndWait()
            engine.stop()
    threading.Thread(target=run, daemon=True).start()


def variants(frame):
    """Make several cleaned-up versions of the image; best one is chosen later."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # upscale: Tesseract works best when letters are ~30+ px tall
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)

    plain = gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return {"plain": plain, "clahe": clahe, "adaptive": adaptive, "otsu": otsu}


def best_ocr(frame):
    """Run OCR on every variant and keep the one with the highest confidence."""
    best_text, best_score, best_name = "", -1, ""
    for name, img in variants(frame).items():
        for psm in (6, 3):  # 6 = single block of text, 3 = auto layout
            cfg = f"--oem 3 --psm {psm}"
            data = pytesseract.image_to_data(
                img, lang=OCR_LANG, config=cfg,
                output_type=pytesseract.Output.DICT)
            words = [(w, float(c)) for w, c in zip(data["text"], data["conf"])
                     if w.strip() and float(c) > 0]
            if not words:
                continue
            score = sum(c for _, c in words) / len(words) * min(len(words), 50) ** 0.5
            if score > best_score:
                best_score, best_name = score, f"{name}/psm{psm}"
                best_text = pytesseract.image_to_string(img, lang=OCR_LANG, config=cfg)
    print(f"[best method: {best_name}]")
    return best_text


def clean(text):
    """Turn OCR output into smooth, speakable text (one flowing paragraph)."""
    lines = [" ".join(l.split()) for l in text.splitlines()]
    # drop junk lines that are mostly symbols
    good = []
    for l in lines:
        if not l:
            continue
        letters = sum(ch.isalpha() for ch in l)
        if letters / max(len(l), 1) >= 0.7:
            good.append(l)
    t = " ".join(good)                          # join broken lines
    t = re.sub(r"(\w)- (\w)", r"\1\2", t)       # fix hyphen line breaks
    t = re.sub(r"[‘’“”]", "'", t)
    t = re.sub(r"[*|_~^<>{}\[\]\\/=#@]", " ", t)  # symbols TTS reads badly
    t = re.sub(r"(?<=[a-z])([.,;:])(?=[A-Za-z])", r"\1 ", t)  # "edition.takes"
    t = re.sub(r"\s+-\s+", ", ", t)             # lone dashes
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main():
    global last_text
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera could not be opened. Check CAMERA_SOURCE / Iriun app.")
        sys.exit(1)

    # ask the camera for full HD + autofocus (more pixels = better OCR)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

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
            if USE_ROI:
                # drag a box around ONLY the text, press ENTER. ESC = use full image
                x, y, w, h = cv2.selectROI("Select text area", frame, False)
                cv2.destroyWindow("Select text area")
                if w > 0 and h > 0:
                    frame = frame[int(y):int(y + h), int(x):int(x + w)]
            cv2.imwrite("capture.jpg", frame)
            text = clean(best_ocr(frame))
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