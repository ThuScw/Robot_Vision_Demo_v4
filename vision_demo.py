import cv2
import numpy as np
import math
import os
import time
import pickle
from collections import deque
from ultralytics import YOLO

# 尝试导入onnxruntime
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("[WARN] onnxruntime未安装，请运行: pip install onnxruntime")

# ========== 配置区 ==========
PERFORMANCE_MODE = 'balanced'

OWNER_FACE_DB = "owner_face_db_v4.pkl"
OWNER_NAME = "owner"
CAPTURE_COUNT = 15

YOLO_MODEL = "yolov8n.pt"
CONF_THRESHOLD = 0.5

# 摄像头FOV参数
FOV_H = 70.0
FOV_V = 52.5

# 性能模式参数
if PERFORMANCE_MODE == 'high':
    FRAME_WIDTH, FRAME_HEIGHT = 640, 480
    YOLO_EVERY_N_FRAMES = 1
    FACE_EVERY_N_FRAMES = 1
elif PERFORMANCE_MODE == 'balanced':
    FRAME_WIDTH, FRAME_HEIGHT = 640, 480
    YOLO_EVERY_N_FRAMES = 2
    FACE_EVERY_N_FRAMES = 1
else:
    FRAME_WIDTH, FRAME_HEIGHT = 480, 360
    YOLO_EVERY_N_FRAMES = 3
    FACE_EVERY_N_FRAMES = 2

# 状态枚举
STATE_IDLE = 0
STATE_ENROLLING = 1
STATE_RECOGNIZING = 2
STATE_COLLECTING_REID = 3
STATE_FOLLOWING = 4

# ReID参数
REID_COLLECT_FRAMES = 20
REID_MATCH_THRESHOLD = 0.6

# 人脸识别阈值（余弦相似度）
FACE_MATCH_THRESHOLD = 0.55

# ========== 深度学习人脸识别模块 ==========
class DeepFaceRecognizer:
    """
    基于InsightFace MobileFaceNet的深度学习人脸识别器
    人脸检测: OpenCV Haar级联 (稳定可靠)
    人脸识别: MobileFaceNet ONNX (高精度)
    """
    def __init__(self, model_path='buffalo_sc/w600k_mbf.onnx'):
        self.model_path = model_path
        self.recognizer = None
        self.owner_embedding = None
        self.is_trained = False
        self.input_size = (112, 112)

        # 加载Haar级联检测器 (稳定可靠，无需额外模型)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.face_cascade.empty():
            raise RuntimeError("Haar级联加载失败")

        # 加载深度学习识别模型
        self._load_recognizer()

    def _load_recognizer(self):
        """加载ONNX识别模型"""
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime未安装")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型未找到: {self.model_path}")

        self.recognizer = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        print("[INFO] 深度学习人脸识别模型加载成功")

    def detect_faces(self, frame):
        """使用Haar级联检测人脸 - 稳定可靠"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
            maxSize=(400, 400)
        )

        results = []
        for (x, y, w, h) in faces:
            # 扩大检测框，包含更多面部信息
            margin = int(0.2 * w)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(frame.shape[1], x + w + margin)
            y2 = min(frame.shape[0], y + h + margin)
            results.append((x1, y1, x2, y2, 0.9))

        return results

    def _preprocess_face(self, face_img):
        """预处理人脸图像用于识别"""
        face_img = cv2.resize(face_img, self.input_size)
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face_img = face_img.astype(np.float32) / 255.0
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        face_img = (face_img - mean) / std
        face_img = face_img.transpose(2, 0, 1)
        face_img = np.expand_dims(face_img, axis=0)
        return face_img

    def get_embedding(self, face_img):
        """获取人脸嵌入向量"""
        preprocessed = self._preprocess_face(face_img)
        input_name = self.recognizer.get_inputs()[0].name
        outputs = self.recognizer.run(None, {input_name: preprocessed})
        embedding = outputs[0].flatten()
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def add_training_sample(self, frame, face_bbox):
        """添加训练样本"""
        x1, y1, x2, y2 = face_bbox
        face_img = frame[y1:y2, x1:x2]
        if face_img.size == 0:
            return None

        embedding = self.get_embedding(face_img)
        return embedding

    def train(self, embeddings):
        """训练模型"""
        if len(embeddings) < 5:
            return False

        self.owner_embedding = np.median(np.array(embeddings), axis=0)
        norm = np.linalg.norm(self.owner_embedding)
        if norm > 0:
            self.owner_embedding = self.owner_embedding / norm
        self.is_trained = True
        return True

    def predict(self, frame, face_bbox):
        """预测人脸"""
        if not self.is_trained or self.owner_embedding is None:
            return False, 0.0

        x1, y1, x2, y2 = face_bbox
        face_img = frame[y1:y2, x1:x2]
        if face_img.size == 0:
            return False, 0.0

        embedding = self.get_embedding(face_img)
        similarity = np.dot(self.owner_embedding, embedding)
        is_owner = similarity > FACE_MATCH_THRESHOLD

        return is_owner, float(similarity)

    def save(self, db_path):
        """保存模型"""
        with open(db_path, 'wb') as f:
            pickle.dump({
                'embedding': self.owner_embedding,
                'name': OWNER_NAME
            }, f)

    def load(self, db_path):
        """加载模型"""
        with open(db_path, 'rb') as f:
            db = pickle.load(f)
        self.owner_embedding = db['embedding']
        self.is_trained = True
        return True

    def reset(self):
        """重置"""
        self.owner_embedding = None
        self.is_trained = False

# ========== 轻量级ReID模块 ==========
class LightweightReID:
    def __init__(self):
        self.owner_features = None
        self.feature_history = []
        self.max_history = 10

    def _extract_color_hist(self, crop):
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256])
        cv2.normalize(h_hist, h_hist, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(s_hist, s_hist, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(v_hist, v_hist, 0, 1, cv2.NORM_MINMAX)
        return np.concatenate([h_hist.flatten(), s_hist.flatten(), v_hist.flatten()])

    def _extract_shape_feat(self, bbox, frame_w, frame_h):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        aspect = w / max(h, 1)
        area_ratio = (w * h) / (frame_w * frame_h)
        rel_x = (x1 + x2) / (2 * frame_w)
        rel_y = (y1 + y2) / (2 * frame_h)
        return np.array([aspect, area_ratio, rel_x, rel_y], dtype=np.float32)

    def extract_features(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        upper_h = int((y2 - y1) * 0.5)
        upper_crop = crop[0:upper_h, :]
        color_feat = self._extract_color_hist(upper_crop)
        shape_feat = self._extract_shape_feat(bbox, w, h)

        if color_feat is None:
            return None

        features = np.concatenate([color_feat, shape_feat])
        return features

    def add_sample(self, frame, bbox):
        feat = self.extract_features(frame, bbox)
        if feat is not None:
            self.feature_history.append(feat)
            if len(self.feature_history) > self.max_history:
                self.feature_history.pop(0)
            return True
        return False

    def finalize_owner(self):
        if len(self.feature_history) < 5:
            return False
        self.owner_features = np.median(np.array(self.feature_history), axis=0)
        norm = np.linalg.norm(self.owner_features)
        if norm > 1e-5:
            self.owner_features /= norm
        print(f"[REID] Owner feature template generated ({len(self.feature_history)} samples)")
        return True

    def match(self, frame, bbox):
        if self.owner_features is None:
            return 0.0
        feat = self.extract_features(frame, bbox)
        if feat is None:
            return 0.0
        norm = np.linalg.norm(feat)
        if norm > 1e-5:
            feat /= norm
        similarity = np.dot(self.owner_features, feat)
        return float(similarity)

    def reset(self):
        self.owner_features = None
        self.feature_history = []

# ========== 全局变量 ==========
current_state = STATE_IDLE
owner_enrolled = False

face_recognizer = None

reid = LightweightReID()
reid_collect_counter = 0

frame_counter = 0
yolo_results_cache = []

last_face_bbox = None
follow_target_tid = None
lost_time = None

yaw_history = deque(maxlen=5)
pitch_history = deque(maxlen=5)
dist_history = deque(maxlen=5)

# ========== 初始化 ==========
os.environ["YOLO_SETTINGS"] = "False"

print("=" * 60)
print("Robot Vision Demo v4")
print(f"Mode: {PERFORMANCE_MODE}")
print("=" * 60)

print("[INFO] Loading YOLOv8-nano...")
try:
    yolo_model = YOLO(YOLO_MODEL)
    print("[INFO] YOLO loaded")
except Exception as e:
    print(f"[ERROR] YOLO failed: {e}")
    exit(1)

print("[INFO] Loading face recognition model...")
try:
    face_recognizer = DeepFaceRecognizer()
except Exception as e:
    print(f"[ERROR] Face recognition failed: {e}")
    exit(1)

if os.path.exists(OWNER_FACE_DB):
    print("[INFO] Loading owner face data...")
    try:
        face_recognizer.load(OWNER_FACE_DB)
        owner_enrolled = True
        print("[INFO] Owner data loaded")
        print("[INFO] Auto-starting recognition...")
        current_state = STATE_RECOGNIZING  # 自动进入识别状态
    except Exception as e:
        print(f"[WARN] Load failed: {e}")
        print("[INFO] Please enroll owner face (press E)")
else:
    print("[INFO] No owner data found. Please enroll (press E)")

print("[INFO] Opening camera...")
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("[ERROR] Camera failed")
    exit()

cv2.namedWindow("Robot Vision", cv2.WINDOW_GUI_NORMAL)
cv2.resizeWindow("Robot Vision", FRAME_WIDTH, FRAME_HEIGHT)

# ========== YOLO人体检测 ==========
def detect_persons(frame):
    results = yolo_model.track(frame, persist=True, verbose=False, classes=[0])
    persons = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            tid = int(box.id) if box.id is not None else -1
            conf = float(box.conf)
            if conf < CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                persons.append((x1, y1, x2, y2, conf, tid))
    return persons

# ========== 方位计算 ==========
def calculate_direction(bbox, frame_w, frame_h):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    focal_px_h = (frame_w / 2.0) / math.tan(math.radians(FOV_H / 2.0))
    yaw = math.degrees(math.atan2(cx - frame_w / 2.0, focal_px_h))

    focal_px_v = (frame_h / 2.0) / math.tan(math.radians(FOV_V / 2.0))
    pitch = math.degrees(math.atan2(cy - frame_h / 2.0, focal_px_v))

    box_height = y2 - y1
    dist_proxy = min(1.0, box_height / (frame_h * 0.8))

    return cx, cy, yaw, pitch, dist_proxy

# ========== 绘制UI (英文，避免乱码) ==========
def draw_ui(display, state, img_h, img_w):
    state_names = {
        STATE_IDLE: "IDLE",
        STATE_ENROLLING: "ENROLLING",
        STATE_RECOGNIZING: "RECOGNIZING",
        STATE_COLLECTING_REID: "COLLECTING",
        STATE_FOLLOWING: "FOLLOWING"
    }
    name = state_names.get(state, "UNKNOWN")

    cv2.rectangle(display, (0, 0), (img_w, 30), (0, 0, 0), -1)
    cv2.putText(display, f"State: {name}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

    cv2.rectangle(display, (0, img_h - 25), (img_w, img_h), (0, 0, 0), -1)
    cv2.putText(display, "[E]Enroll [S]Start [Q]Quit", (10, img_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return display

# ========== 主循环 ==========
print("\nControls:")
print("  [E] Enroll owner face")
print("  [S] Start recognition & follow")
print("  [Q] Quit")
print("=" * 60)

enroll_count = 0
enroll_embeddings = []
enroll_last_time = 0
fps_start = time.time()
fps_counter = 0
fps = 0

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        img_h, img_w = frame.shape[:2]
        display = frame.copy()
        current_time = time.time()
        frame_counter += 1

        fps_counter += 1
        if current_time - fps_start >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_start = current_time

        # ========== 状态：空闲（自动进入识别） ==========
        if current_state == STATE_IDLE:
            if owner_enrolled:
                # 有主人数据，自动进入识别状态
                current_state = STATE_RECOGNIZING
                print("[AUTO] Owner data exists, starting recognition...")
            else:
                # 无数据，显示等待录入
                cv2.putText(display, "Press [E] to enroll owner", (img_w//2 - 150, img_h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        # ========== 状态：录入面部 ==========
        elif current_state == STATE_ENROLLING:
            faces = face_recognizer.detect_faces(frame)

            if faces:
                # 选择最大的人脸
                faces = sorted(faces, key=lambda f: (f[2]-f[0])*(f[3]-f[1]), reverse=True)
                x1, y1, x2, y2, conf = faces[0]

                # 绘制人脸框
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(display, f"Face {enroll_count}/{CAPTURE_COUNT}", (x1, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

                # 采集样本
                if enroll_count < CAPTURE_COUNT:
                    if current_time - enroll_last_time >= 0.2:  # 每200ms采集一次
                        emb = face_recognizer.add_training_sample(frame, (x1, y1, x2, y2))
                        if emb is not None:
                            enroll_embeddings.append(emb)
                            enroll_count += 1
                            enroll_last_time = current_time
                            print(f"[ENROLL] Sample {enroll_count}/{CAPTURE_COUNT}")
                else:
                    # 训练
                    print("[ENROLL] Training...")
                    if face_recognizer.train(enroll_embeddings):
                        face_recognizer.save(OWNER_FACE_DB)
                        owner_enrolled = True
                        current_state = STATE_RECOGNIZING  # 录入完成后自动进入识别
                        enroll_count = 0
                        enroll_embeddings = []
                        print("[ENROLL] Done! Auto-starting recognition...")
                    else:
                        print("[ENROLL] Failed, retry")
                        face_recognizer.reset()
                        enroll_count = 0
                        enroll_embeddings = []
            else:
                # 未检测到人脸，显示提示
                cv2.putText(display, "No face detected", (img_w//2 - 100, img_h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(display, "Please face the camera", (img_w//2 - 130, img_h//2 + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)

        # ========== 状态：识别面部（待机/检测循环） ==========
        elif current_state == STATE_RECOGNIZING:
            owner_face_found = False

            if frame_counter % FACE_EVERY_N_FRAMES == 0:
                faces = face_recognizer.detect_faces(frame)

                for (x1, y1, x2, y2, conf) in faces:
                    is_owner, similarity = face_recognizer.predict(frame, (x1, y1, x2, y2))

                    if is_owner:
                        color = (0, 255, 0)
                        text = f"Owner {similarity:.2f}"
                    else:
                        color = (128, 128, 128)
                        text = f"Unknown {similarity:.2f}"

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display, text, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if is_owner:
                        owner_face_found = True
                        last_face_bbox = (x1, y1, x2, y2)

            if owner_face_found:
                print("[RECOG] Owner verified! Collecting ReID...")
                current_state = STATE_COLLECTING_REID
                reid.reset()
                reid_collect_counter = 0
            else:
                # 待机状态：显示等待信息
                if not faces:
                    cv2.putText(display, "Waiting for owner...", (img_w//2 - 120, img_h//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                # 继续循环检测（无需按键）

        # ========== 状态：采集ReID特征 ==========
        elif current_state == STATE_COLLECTING_REID:
            persons = detect_persons(frame) if frame_counter % YOLO_EVERY_N_FRAMES == 0 else yolo_results_cache
            yolo_results_cache = persons

            if persons and last_face_bbox is not None:
                face_cx = (last_face_bbox[0] + last_face_bbox[2]) // 2
                face_cy = (last_face_bbox[1] + last_face_bbox[3]) // 2

                best_tid = None
                best_dist = float('inf')
                best_bbox = None
                for (x1, y1, x2, y2, conf, tid) in persons:
                    p_cx = (x1 + x2) // 2
                    p_cy = (y1 + y2) // 2
                    dist = math.hypot(p_cx - face_cx, p_cy - face_cy)
                    if dist < best_dist:
                        best_dist = dist
                        best_tid = tid
                        best_bbox = (x1, y1, x2, y2)

                if best_tid is not None and best_dist < 200:
                    follow_target_tid = best_tid
                    x1, y1, x2, y2 = best_bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(display, f"Collecting {reid_collect_counter}/{REID_COLLECT_FRAMES}",
                               (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                    if reid.add_sample(frame, best_bbox):
                        reid_collect_counter += 1
                        print(f"[REID] Sample {reid_collect_counter}/{REID_COLLECT_FRAMES}")

                    if reid_collect_counter >= REID_COLLECT_FRAMES:
                        if reid.finalize_owner():
                            current_state = STATE_FOLLOWING
                            yaw_history.clear()
                            pitch_history.clear()
                            dist_history.clear()
                            print("[REID] Done! Entering follow mode")
                        else:
                            print("[REID] Failed, retry")
                            reid_collect_counter = 0
                            reid.reset()
                else:
                    cv2.putText(display, "Searching body...", (img_w//2 - 100, img_h//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            else:
                cv2.putText(display, "No person detected", (img_w//2 - 100, img_h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # ========== 状态：跟随模式 ==========
        elif current_state == STATE_FOLLOWING:
            owner_found = False
            best_bbox = None

            # 1. 人脸检测
            if frame_counter % FACE_EVERY_N_FRAMES == 0:
                faces = face_recognizer.detect_faces(frame)
                for (x1, y1, x2, y2, conf) in faces:
                    is_owner, similarity = face_recognizer.predict(frame, (x1, y1, x2, y2))

                    if is_owner:
                        color = (0, 255, 0)
                        text = f"Owner {similarity:.2f}"
                    else:
                        color = (128, 128, 128)
                        text = f"Unknown {similarity:.2f}"

                    cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display, text, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                    if is_owner:
                        owner_found = True
                        best_bbox = (x1, y1, x2, y2)
                        last_face_bbox = (x1, y1, x2, y2)
                        lost_time = None

            # 2. ReID重识别
            if not owner_found:
                if frame_counter % YOLO_EVERY_N_FRAMES == 0:
                    persons = detect_persons(frame)
                    yolo_results_cache = persons
                else:
                    persons = yolo_results_cache

                if persons:
                    best_tid = None
                    best_score = -1.0
                    best_bbox = None

                    for (x1, y1, x2, y2, conf, tid) in persons:
                        score = reid.match(frame, (x1, y1, x2, y2))
                        if tid == follow_target_tid:
                            score += 0.2
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                            best_bbox = (x1, y1, x2, y2)

                    if best_score >= REID_MATCH_THRESHOLD:
                        owner_found = True
                        follow_target_tid = best_tid
                        x1, y1, x2, y2 = best_bbox
                        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(display, f"Owner ReID {best_score:.2f}", (x1, y1-8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        lost_time = None

            # 3. 方位输出
            if owner_found and best_bbox:
                cx, cy, yaw, pitch, dist_proxy = calculate_direction(best_bbox, img_w, img_h)

                yaw_history.append(yaw)
                pitch_history.append(pitch)
                dist_history.append(dist_proxy)
                smooth_yaw = np.mean(yaw_history)
                smooth_pitch = np.mean(pitch_history)
                smooth_dist = np.mean(dist_history)

                center_x = img_w // 2
                cv2.line(display, (center_x, int(cy)), (int(cx), int(cy)), (255, 0, 0), 2)
                cv2.circle(display, (int(cx), int(cy)), 5, (0, 0, 255), -1)

                if frame_counter % 5 == 0:
                    print(f"[FOLLOW] Yaw={smooth_yaw:+7.2f} | Pitch={smooth_pitch:+7.2f} | Dist={smooth_dist:.3f} | FPS={fps}")
            else:
                if lost_time is None:
                    lost_time = current_time
                    print("[FOLLOW] Lost target, searching...")
                elif current_time - lost_time > 5.0:
                    print("[FOLLOW] Lost >5s, return to recognize")
                    current_state = STATE_RECOGNIZING
                    follow_target_tid = None
                    lost_time = None

        # 绘制FPS和UI
        cv2.putText(display, f"FPS:{fps}", (img_w - 80, img_h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        display = draw_ui(display, current_state, img_h, img_w)
        cv2.imshow("Robot Vision", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("[INFO] Quit")
            break

        elif key == ord('e'):
            if current_state != STATE_ENROLLING:
                print("[INFO] Start enrolling...")
                current_state = STATE_ENROLLING
                enroll_count = 0
                enroll_embeddings = []
                face_recognizer.reset()
                owner_enrolled = False
                reid.reset()
                if os.path.exists(OWNER_FACE_DB):
                    os.remove(OWNER_FACE_DB)

        elif key == ord('s'):
            if not owner_enrolled:
                print("[WARN] Please enroll first (press E)")
            elif current_state not in [STATE_RECOGNIZING, STATE_COLLECTING_REID, STATE_FOLLOWING]:
                print("[INFO] Start recognition...")
                current_state = STATE_RECOGNIZING
                follow_target_tid = None
                yaw_history.clear()
                pitch_history.clear()
                dist_history.clear()
                lost_time = None

except KeyboardInterrupt:
    print("\n[INFO] Interrupted")
except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Released")
