import os, cv2, time, base64, threading, queue
from ultralytics import YOLO
from openai import OpenAI

# ============ CONFIG ============
CAM_IP        = "192.168.8.115"        # <--- your C310 IP
CAM_USER      = "crabtrack"           # <--- camera account (NOT your TP-Link cloud login)
CAM_PASS      = "capstone2"
USE_SUBSTREAM = True                   # True-> /stream2 (lower latency), False-> /stream1
YOLO_WEIGHTS  = "yolo11n.pt"          # or yolo11s.pt for better accuracy
SAMPLE_FPS    = 2                      # frames/sec to send to OpenAI
OPENAI_MODEL  = "o4-mini"              # or "gpt-4o-mini"
PROMPT        = "Return concise JSON: notable objects, risks, unusual behavior."
DRAW_CONF     = 0.35
# =================================

rtsp_path = "stream2" if USE_SUBSTREAM else "stream1"
RTSP_URL  = f"rtsp://{CAM_USER}:{CAM_PASS}@{CAM_IP}:554/{rtsp_path}"

# OpenCV capture with FFmpeg backend; prefer TCP for stability (Wi-Fi often cleaner with TCP)
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
if not cap.isOpened():
    raise RuntimeError("Cannot open RTSP stream. Check IP/creds/RTSP enabled in app.")

# Small buffer reduces latency on RTSP sources
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

model  = YOLO(YOLO_WEIGHTS)

send_q = queue.Queue(maxsize=8)
last_sent = 0.0

def encode_jpeg_b64(frame_bgr, quality=80):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(buf).decode("utf-8") if ok else None

def openai_worker():
    while True:
        item = send_q.get()
        if item is None:
            break
        frame = item
        b64 = encode_jpeg_b64(frame, 80)
        if not b64:
            continue
        try:
            resp = client.responses.create(
                model=OPENAI_MODEL,
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": PROMPT},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"}
                    ]
                }],
                max_output_tokens=256,
            )
            print("[OpenAI]", resp.output_text.strip())
        except Exception as e:
            print("[OpenAI ERROR]", e)

t = threading.Thread(target=openai_worker, daemon=True)
t.start()

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed; reconnecting...")
            time.sleep(0.5)
            continue

        # YOLO detection
        res = model.predict(source=frame, imgsz=640, verbose=False)[0]
        if res.boxes is not None:
            for b in res.boxes:
                conf = float(b.conf[0])
                if conf < DRAW_CONF: 
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                cls = int(b.cls[0])
                label = f"{res.names[cls]} {conf:.2f}"
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, max(10, y1-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Sample frames for OpenAI
        now = time.time()
        if now - last_sent >= 1.0 / max(SAMPLE_FPS, 1):
            last_sent = now
            # downscale before sending
            h, w = frame.shape[:2]
            scale = 640 / max(h, w)
            small = cv2.resize(frame, (int(w*scale), int(h*scale)))
            if not send_q.full():
                send_q.put(small)

        cv2.imshow("C310 • YOLO11 + OpenAI", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    send_q.put(None)
