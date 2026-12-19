import cv2
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    print(i, "OK" if cap.isOpened() else "no")
    cap.release()