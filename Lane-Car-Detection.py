from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict, deque
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
BASE = os.path.dirname(__file__)
model = YOLO("yolov8l.pt")
kamera = cv2.VideoCapture(os.path.join(BASE,'video2.mp4'))
font = cv2.FONT_HERSHEY_SIMPLEX

# Şerit bölgeleri
regions = [
    # np.array([(304, 112), (279, 110), (20,  405), (153, 408)]).reshape((-1,1,2)), video1 için
    # np.array([(342, 115), (313, 115), (179, 408), (306, 411)]).reshape((-1,1,2)), video1 için
    # np.array([(350, 107), (384, 103), (487, 422), (336, 424)]).reshape((-1,1,2)), video1 için
    # np.array([(401, 102), (428, 103), (727, 425), (593, 427)]).reshape((-1,1,2)), video1 için
    # np.array([(431,  94), (444,  91), (764, 327), (758, 418)]).reshape((-1,1,2)), video1 için
    # np.array([(471,  96), (494,  88), (765, 231), (763, 304)]).reshape((-1,1,2)), video1 için
    np.array([(220, 3), (319, 3), (211, 333), (4, 324)]).reshape((-1,1,2)),                 #video2 için
    np.array([(328, 4), (403, 4), (464, 344), (244, 340)]).reshape((-1,1,2)),               #video2 için
    np.array([(409, 4), (490, 3), (636, 227), (636, 352), (485, 357)]).reshape((-1,1,2)),   #video2 için
]
NUM_REGIONS = len(regions)

# Sinyal tespiti
HISTORY_LEN       = 15  # Son kaç frame bakılacak
ORANGE_MIN_PX     = 3   # Sinyal açıkken görülmesi gereken min turuncu piksel
BLINK_TRANSITIONS = 1   # Kaç kez açık↔kapalı geçişi olursa yanıp sönüyor deriz

orange_history = defaultdict(lambda: deque(maxlen=HISTORY_LEN))

# HSV'de turuncu/amber aralığı (sinyal lambası rengi)
LOWER_ORANGE = np.array([ 8,  80,  80])   # daha geniş ton + düşük doygunluk/parlaklık
UPPER_ORANGE = np.array([35, 255, 255])   # sarımsı ambere kadar

# Araç takibi: {ids: son_bölge_indeksi}
son_bolge = {}

# Kilitlenmiş karar: {ids: True=VERDI, False=VERMEDI}
karar = {}
# Kararın verildiği frame: {ids: frame_no}
karar_frame = {}
frame_no = 0
ETIKET_SURE = 90  # Karar etiketi ekranda kaç frame kalsın (~3 sn @ 30fps)


def count_orange_pixels(frame, x1, y1, x2, y2):
    roi = frame[max(0,y1):y2, max(0,x1):x2]
    if roi.size == 0:
        return 0
    hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)
    return int(np.sum(mask > 0))


def is_blinking(history):
    if len(history) < HISTORY_LEN // 4:
        return False
    arr = np.array(history)
    if arr.max() < ORANGE_MIN_PX:
        return False
    # Sabit turuncu (araç gövdesi) → geçiş yok; sinyal → geçiş var
    threshold   = (arr.max() + arr.min()) / 2.0
    binary      = (arr > threshold).astype(int)
    transitions = int(np.sum(np.abs(np.diff(binary))))
    return transitions >= BLINK_TRANSITIONS


while True:
    ret, frame = kamera.read()
    if not ret:
        break
    frame_no += 1

    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model.track(rgb_img, persist=True, verbose=False)
    labels  = results[0].names

    for i in range(len(results[0].boxes)):
        if results[0].boxes.id is None:
            continue

        x1, y1, x2, y2 = results[0].boxes.xyxy[i]
        score = results[0].boxes.conf[i]
        cls   = results[0].boxes.cls[i]
        ids   = results[0].boxes.id[i]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        score, cls, ids = float(score), int(cls), int(ids)

        if score < 0.1:
            continue
        if labels[cls] not in ('car', 'truck', 'motorcycle', 'bicycle'):
            continue

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        orange_history[ids].append(count_orange_pixels(frame, x1, y1, x2, y2))
        sinyal_var = is_blinking(orange_history[ids])

        # Bölge kontrolü ve şerit değişimi
        lane_changed = False
        for idx, region in enumerate(regions):
            if cv2.pointPolygonTest(region, (cx, cy), False) > 0:
                if ids in son_bolge and son_bolge[ids] != idx:
                    lane_changed = True
                son_bolge[ids] = idx
                break

        # Görselleştirme
        if lane_changed and ids not in karar:
            karar[ids] = sinyal_var
            karar_frame[ids] = frame_no

        etiket_aktif = ids in karar and (frame_no - karar_frame[ids]) <= ETIKET_SURE

        if etiket_aktif:
            if karar[ids]:
                color = (0, 255, 0)
                label = f"ID:{ids} Sinyal VERDI"
            else:
                color = (0, 0, 255)
                label = f"ID:{ids} Sinyal VERMEDI"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 8), font, 0.55, color, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)

    # cv2.polylines(frame, [regions[0]], True, (255,0,0), 2)
    # cv2.polylines(frame, [regions[1]], True, (0,0,255), 2)
    # cv2.polylines(frame, [regions[2]], True, (0,255,0), 2)

    cv2.imshow("frame", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

kamera.release()
cv2.destroyAllWindows()
