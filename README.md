# 鲲鹏架构异构视觉跟踪小车（openEuler + STM32）

基于 **OrangePi Kunpeng Pro（鲲鹏香橙派开发板 / openEuler）** 与 **STM32F103C8** 的异构视觉目标跟踪小车：上位机基于 Python + OpenCV + YOLOv8s 完成摄像头采集、目标识别与坐标偏差计算，通过 UART 串口发送带帧头/帧尾校验的自定义二进制报文；下位机以 C 语言实现串口协议解析、差速转向控制与近距停车。

---

## 系统架构

```text
[USB 摄像头 (640x480)]
        │
        ▼ (V4L2 采集线程：LatestFrameReader 锁同步更新最新帧)
[上位机：OrangePi Kunpeng Pro (openEuler)]
  - YOLOv8s 目标检测 (host_process.py)
  - 水平偏移 error 与目标框面积 size 计算 + 死区过滤 (dead_zone = 50)
  - 组帧发送 (host_send.py, 9B 小端定长报文)
        │
        ▼ UART (115200 bps, 8N1)
[下位机：STM32F103C8]
  - USART1 中断接收并校验 0xB3 ... 0x5B 报文 (Serial.c)
  - 接近阈值停车判定 (Vision_Size > 85000) + 差速转向控制 (main.c)
  - TIM4 四路 PWM 输出驱动左右电机 (robot.c / PWM.c)
```

---

## 核心模块与实现

### 1. 上位机视觉处理与线程解耦（`CPU_host/`）

- **多线程采集与推理分离**（`CPU_host/host code/host_process.py`）：
  - 封装 `LatestFrameReader` 类，后台守护线程持续从 `cv2.VideoCapture(..., cv2.CAP_V4L2)` 读取 640×480 视频帧，并通过 `threading.Lock` 仅保留最新帧，避免推理耗时导致摄像头帧堆积或阻塞采集。
  - 主循环读取最新帧后调用 `YOLOv8s`（默认检测类别 `classes=[67]`，置信度阈值 `conf=0.15`）进行推理。
- **目标偏差计算与死区抑制**：
  - 仅当画面中检测到单个目标时计算目标中心水平偏差 `error = object_center_x - frame_center_x`（负数偏左，正数偏右）以及检测框像素面积 `size`（用于距离估算）。
  - 当 `|error| <= 50`（`dead_zone`）时输出 `pid_error = 0`，抑制小幅抖动；未检测到目标或检测到多目标时下发停机状态帧（`0x00`）。
- **串口与资源管理**：
  - 打开串口时固定 `RTS=False, DTR=True`，避免串口控制线触发单片机复位或进入 Bootloader；退出时在 `finally` 块中停止采集线程、释放摄像头并关闭串口。
- **辅助脚本**：
  - `CPU_host/export_onnx.py`：将 `yolov8s.pt` 导出为静态尺寸（640×640，opset 13）ONNX 模型。
  - `CPU_host/get_item_code.py`：输出 YOLO 模型类别索引映射表。

### 2. UART 自定义串口通信协议

上位机（`CPU_host/host code/host_send.py`）与下位机（`stm32/Hardware/Serial.c`）约定 **9 字节定长小端二进制报文**，波特率 `115200`（8N1）：

```python
struct.pack('<BBhIB', 0xB3, mode, x_offset, size, 0x5B)
```

| 字节偏移 | 字段 | 类型 | 长度 | 说明 |
|---|---|---|---|---|
| 0 | 帧头 | `uint8` | 1 B | 固定 `0xB3` |
| 1 | `mode` | `uint8` | 1 B | `0x01`：已识别单目标；`0x00`：无目标或多目标（停机） |
| 2–3 | `x_offset` | `int16` | 2 B | 死区处理后的水平中心偏差，限幅 `[-320, 320]`（小端） |
| 4–7 | `size` | `uint32` | 4 B | 检测框像素面积，限幅 `[0, 307200]`（小端） |
| 8 | 帧尾 | `uint8` | 1 B | 固定 `0x5B` |

下位机在 `USART1_IRQHandler` 中通过状态机识别帧头 `0xB3`，收满 9 字节后校验帧尾是否为 `0x5B`，校验通过后按小端序解包 `Vision_Mode`、`Vision_Error` 与 `Vision_Size`。

### 3. 下位机运动控制（`stm32/`）

- **主控与外设**：基于 `STM32F103C8`（Keil MDK / EIDE 工程），包含 USART1（`PA9`/`PA10`）、TIM4 四路 PWM（`PB6`–`PB9`，占空比 `0–100`）、按键启停切换（`PA15`）及状态 LED（`PA1`/`PA2`）。
- **控制逻辑**（`stm32/User/main.c`）：
  - 主循环周期约 `10 ms`，按键可切换待机（`Run_Mode = 0`）与视觉跟随（`Run_Mode = 1`）。
  - 处于视觉跟随且 `Vision_Mode == 1` 时，若 `Vision_Size > 85000`（标定对应车头距目标约 30–35 cm）则自动停车；否则按位置式差速控制公式计算转向分量并调用 `makerobo_SetPWM(Base_Speed + turn_val, Base_Speed - turn_val)` 驱动左右轮差速转向（当前参数 `Base_Speed = 100`，`Kp = 0.25f`，`Kd = 0.0f`）。

### 4. 距离标定工具（根目录）

- `cal_avr_size.py`：从控制台输出日志中提取 `size=` 字段并计算均值，用于不同距离下的目标面积采样。
- `draw_dist_chart.py`：基于 `matplotlib` 绘制 30–90 cm 车距与 YOLO 检测框面积的标定关系折线图，为下位机停车阈值提供依据。

---

## 目录结构

```text
.
├── CPU_host/
│   ├── host code/
│   │   ├── host_process.py        # 上位机主程序（多线程采集 + YOLOv8s 推理 + 偏差计算）
│   │   └── host_send.py           # UART 9 字节报文打包与发送
│   ├── export_onnx.py             # YOLOv8s 导出 ONNX 脚本
│   ├── get_item_code.py           # 查询 YOLO 类别 ID 映射
│   └── 串口发送大小对应表.png       # struct 格式化类型参考表
├── stm32/
│   ├── User/main.c                # STM32 主控循环（模式切换、近距停车与差速转向）
│   ├── Hardware/
│   │   ├── Serial.c / Serial.h    # USART1 初始化与 9 字节帧状态机解包
│   │   ├── robot.c / robot.h      # 差速 PWM 封装（makerobo_SetPWM）
│   │   ├── PWM.c / PWM.h          # TIM4 四通道 PWM 初始化
│   │   ├── Key.c / Key.h          # 按键输入检测
│   │   └── LED.c / LED.h          # 状态指示灯控制
│   └── Project.uvprojx            # Keil MDK 工程文件
├── cal_avr_size.py                # 目标框面积均值统计脚本
├── draw_dist_chart.py             # 距离-面积标定曲线绘制脚本
└── OrangePi_KunPeng_Pro_用户手册_v0.4.pdf
```

---

## 快速运行

### 上位机（openEuler / Linux）

1. 安装 Python 依赖：`opencv-python`、`pyserial`、`ultralytics`（运行 `draw_dist_chart.py` 需额外安装 `matplotlib`）。
2. 模型权重文件受 `.gitignore` 忽略，需自行准备 `yolov8s.pt` 并放置于 `CPU_host/yolov8s.pt`。
3. 根据实际硬件修改 `CPU_host/host code/host_process.py` 中的摄像头与串口设备路径（`CAMERA_DEVICE_PATH`、`SERIAL_DEVICE_PATH`）及目标类别 `classes`。
4. 启动视觉识别与串口下发：

```bash
cd "CPU_host/host code"
python3 host_process.py
```

### 下位机（STM32F103C8）

1. 使用 Keil MDK 打开 `stm32/Project.uvprojx`（或使用 VS Code + EIDE）编译工程。
2. 将固件烧录至 STM32F103C8，连接 UART（`PA9`/`PA10`）与上位机串口模块，上电后默认处于视觉跟随模式，可通过 `PA15` 按键切换待机与跟随状态。
