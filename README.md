# Robot Vision Demo v4

基于深度学习的机器人视觉识别与跟随系统——融合人脸识别与行人重识别 (ReID)，让机器人能**认出你是谁**并**跟随你走**。

## 项目意义

在服务机器人、家庭陪伴机器人、物流跟随机器人等场景中，机器需要具备两项核心视觉能力：

1. **身份认证** — 认准"主人"是谁，不跟错人
2. **持续跟随** — 即使人脸看不清（转身、侧脸、低光照），依然能锁定目标

本项目将**人脸识别**与**行人重识别**串联成一个完整的状态机管线：先用高精度人脸识别锁定身份，再切换到基于外观特征的 ReID 持续追踪目标，并实时输出目标相对于摄像头的**空间方位角 (yaw/pitch/distance)**，可直接对接机器人运动控制。

## 核心技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| 人脸检测 | OpenCV Haar Cascade | 轻量级人脸检测，无需 GPU |
| 人脸识别 | MobileFaceNet (ONNX) | 提取 512 维人脸嵌入，余弦相似度匹配 |
| 人体检测 | YOLOv8-nano + BoT-SORT | 检测画面中的行人并进行多目标跟踪 |
| 行人重识别 | HSV 直方图 + 形体特征 | 通过上身着装颜色、体型比例等特征识别目标 |
| 推理引擎 | ONNX Runtime | 运行 MobileFaceNet 推理 |
| 底层框架 | OpenCV / NumPy / PyTorch | 图像采集、处理、YOLO 后端运行 |

## 工作流程（五状态机）

```
摄像头帧
  │
  ├─ 人脸检测 (Haar Cascade)
  │   └─ 人脸识别 (MobileFaceNet) ──→ 确认是主人？
  │       ├─ 否 → 继续扫描
  │       └─ 是 → 进入 ReID 采集模式
  │
  ├─ 行人检测 (YOLOv8-nano)
  │   └─ ReID 匹配 (HSV+体型) ──→ 找到目标？
  │       ├─ 是 → 跟随模式，输出 yaw/pitch/distance
  │       └─ 否，超过 5s → 退回人脸识别
  │
  └─ 方向计算 (FOV 几何) → 方位角输出

状态: IDLE → ENROLLING → RECOGNIZING → COLLECTING_REID → FOLLOWING
```

## 快速开始

### 环境要求

- Python 3.8+
- 摄像头（USB/内置均可）

### 安装

```bash
# 1. 安装基础依赖
pip install -r requirements.txt

# 2. 安装 ONNX 推理引擎（用于人脸识别）
pip install onnxruntime
```

> `requirements.txt` 已包含：`opencv-contrib-python`、`numpy`、`ultralytics`、`torch`、`torchvision`。

### 首次使用

```bash
python vision_demo.py
```

启动后默认进入**闲置状态**。操作流程如下：

| 步骤 | 按键 | 说明 |
|------|------|------|
| 1. 录入人脸 | 按 `E` | 摄像头会连续采集 15 帧人脸样本，请正对镜头 |
| 2. 开始识别 | 按 `S` | 系统持续扫描画面，寻找已录入的"主人"人脸 |
| 3. 自动跟随 | 自动 | 人脸验证通过后，自动采集 20 帧 ReID 样本，随后进入跟随模式 |
| 4. 退出程序 | 按 `Q` | 关闭窗口并释放摄像头 |

**下次启动**时，系统会自动加载已保存的人脸数据，直接进入识别状态，无需重复操作。

## 按键说明

| 按键 | 功能 |
|------|------|
| `E` | 录入 / 重新录入人脸（会覆盖已有数据） |
| `S` | 启动识别与跟随模式 |
| `Q` | 退出程序 |

## 配置参数

编辑 `vision_demo.py` 顶部配置区即可调整参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `PERFORMANCE_MODE` | `balanced` | 性能模式：`high` / `balanced` / `low` |
| `FACE_MATCH_THRESHOLD` | 0.55 | 人脸匹配余弦相似度阈值（0~1，越大越严格） |
| `REID_MATCH_THRESHOLD` | 0.60 | ReID 匹配相似度阈值 |
| `CAPTURE_COUNT` | 15 | 录入阶段采集的人脸帧数 |
| `REID_COLLECT_FRAMES` | 20 | ReID 采集的外观帧数 |
| `FOV_H` / `FOV_V` | 70.0 / 52.5 | 摄像头水平/垂直视场角（度） |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | 640 / 480 | 摄像头分辨率 |

## 项目结构

```
├── vision_demo.py              # 主程序（711 行，单文件）
├── requirements.txt            # Python 依赖
├── yolov8n.pt                  # YOLOv8-nano 权重（6.3 MB）
├── owner_face_db_v4.pkl        # 保存的人脸嵌入（运行时自动生成）
└── buffalo_sc/
    ├── w600k_mbf.onnx          # MobileFaceNet 人脸识别模型（13 MB）
    └── det_500m.onnx           # SCRFD 人脸检测模型（未使用，预留）
```

## 输出说明

进入**跟随模式** (FOLLOWING) 后，系统每 5 帧输出一次目标空间信息：

- **yaw** — 水平偏转角，正值表示目标在右侧
- **pitch** — 垂直俯仰角，正值表示目标在上方
- **dist** — 归一化距离代理值（基于目标框高度占画面比例）

这些数据可直接映射为机器人云台舵机角度或底盘转向指令。
