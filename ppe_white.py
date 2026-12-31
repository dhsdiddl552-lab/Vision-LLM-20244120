import os
import sys
import cv2 as cv
import numpy as np
import subprocess
import tempfile
import base64
import json
import time
import wave
import re

from pathlib import Path
from datetime import datetime


ROOT = Path.home() / "Vision-LLM-20244120"
SRC = ROOT / "src"
OUT = SRC / "output" / "outfit_demo"

OUT.mkdir(parents=True, exist_ok=True)

CFG = OUT / "white_red.json"

ENGINE = SRC / "models/YOLO/yolo11n_int8.engine"

GEMMA = SRC / "models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
PROJ = SRC / "models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"

WHISPER = ROOT / "whisper.cpp/build-cpu/bin/whisper-cli"
BASE = ROOT / "whisper.cpp/models/ggml-base.bin"

PIPER = ROOT / ".piper_venv/bin/python"
VOICE = SRC / "models/Piper/ko_KR-kss-medium.onnx"

MIC_DEVICE = os.getenv("MIC_DEVICE", "plughw:Audio,0")
SPEAKER = os.getenv("PPE_SPEAKER", "plughw:UACDemoV10,0")

APP = [sys.executable, str(Path(__file__).resolve())]

LIMIT = [0.22, 0.32]

STABLE_TIME = 2.0
WARNING_INTERVAL = 10.0

PIPELINE = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)

MESSAGES = {
    "CHECK HELMET":
        "작업자님, 안전모를 착용해 주세요.",

    "CHECK VEST":
        "작업자님, 안전조끼를 착용해 주세요.",

    "CHECK HELMET VEST":
        "작업자님, 안전모와 안전조끼를 모두 착용해 주세요.",

    "PASS":
        "모의 검사에서 안전모와 안전조끼 색상이 모두 확인되었습니다."
}


def text_to_speech(text):

    print("음성 출력:", text, flush=True)

    with tempfile.TemporaryDirectory() as tmp:

        wav = Path(tmp) / "response.wav"

        subprocess.run(
            [
                PIPER,
                "-m", "piper",
                "-m", VOICE,
                "-f", wav,
                "--", text
            ],
            check=True,
            timeout=60
        )

        subprocess.run(
            [
                "aplay",
                "-D", SPEAKER,
                wav
            ],
            check=True,
            timeout=60
        )


def normalize_audio(wav):

    with wave.open(str(wav), "rb") as f:

        data = f.readframes(f.getnframes())

    x = np.frombuffer(data, dtype="<i2").astype(np.float32)

    if len(x) < 8000:
        return False

    x -= np.median(x)

    peak = np.max(np.abs(x))

    print(f"마이크 입력 최대 음량: {peak / 327.68:.1f}%")

    frames = x[:len(x) // 480 * 480].reshape(-1, 480)

    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    threshold = max(
        30.0,
        float(np.percentile(rms, 15)) * 2.3
    )

    active = np.flatnonzero(rms > threshold)

    if len(active) < 10:
        print("음성이 너무 작거나 감지되지 않았습니다.")
        return False

    start = max(0, active[0] * 480 - 5600)
    end = (active[-1] + 1) * 480 + 7200

    x = x[start:end]

    gain = min(
        16.0,
        21000 / max(float(np.percentile(np.abs(x), 99.9)), 1)
    )

    x = np.clip(
        x * gain,
        -32000,
        32000
    ).astype("<i2")

    with wave.open(str(wav), "wb") as f:

        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(x.tobytes())

    return True


def speech_to_text():

    with tempfile.TemporaryDirectory() as tmp:

        wav = Path(tmp) / "input.wav"

        for attempt in range(2):

            print("마이크 준비 중...", flush=True)

            for n in [2, 1]:
                print(n, flush=True)
                time.sleep(1)

            print("지금 말씀하세요. 7초간 녹음합니다.", flush=True)

            subprocess.run(
                [
                    "arecord",
                    "-D", MIC_DEVICE,
                    "-f", "S16_LE",
                    "-r", "16000",
                    "-c", "1",
                    "-d", "7",
                    "-V", "mono",
                    wav
                ],
                check=True,
                timeout=12
            )

            if not normalize_audio(wav):
                continue

            print("Whisper 음성 인식 중...", flush=True)

            result = subprocess.run(
                [
                    WHISPER,
                    "-m", BASE,
                    "-f", wav,
                    "-l", "ko",
                    "--no-timestamps"
                ],
                text=True,
                capture_output=True,
                timeout=75
            )

            if result.returncode != 0:
                raise RuntimeError(result.stderr[-500:])

            text = result.stdout.strip()

            if (
                re.search("[가-힣a-zA-Z0-9]", text)
                and not re.fullmatch(r"\[.*?\]|\(.*?\)", text)
            ):
                print("인식 결과:", text)
                return text

            print("다시 말씀해 주세요.")

    return ""


def get_region(box, fraction):

    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    return (
        int(x1 + w * fraction[0]),
        int(y1 + h * fraction[1]),
        int(x1 + w * fraction[2]),
        int(y1 + h * fraction[3])
    )


def color_ratio(hsv, rect, sample, index):

    x1, y1, x2, y2 = rect

    part = hsv[y1:y2, x1:x2].astype(np.int16)

    if part.size == 0:
        return 0.0

    h, s, v = sample

    hue, sat, bright = cv.split(part)

    kernel = np.ones((3, 3), np.uint8)

    if index == 0:

        # 흰색 안전모 검출
        white_mask = (
            (sat <= min(78, max(40, s + 24)))
            & (bright >= max(100, v - 55))
        )

        # 머리카락 검출을 위한 중앙 영역 설정
        height, width = bright.shape

        center = bright[
            int(height * 0.15):int(height * 0.85),
            int(width * 0.20):int(width * 0.80)
        ]

        if center.size == 0:
            return 0.0

        # 검은색 머리카락 검출
        black_mask = (center <= 110).astype(np.uint8)

        black_mask = cv.morphologyEx(
            black_mask,
            cv.MORPH_OPEN,
            kernel
        )

        black_ratio = float(black_mask.mean())

        # 검은색이 25% 이상이면 안전모 미착용 처리
        if black_ratio >= 0.10:
            return 0.0

        mask = white_mask

    else:

        # 기존 빨간색 안전조끼 검출
        delta = np.abs(hue - h)

        mask = (
            (np.minimum(delta, 180 - delta) <= 12)
            & (sat >= max(60, s - 100))
            & (bright >= max(35, v - 110))
        )

    mask = cv.morphologyEx(
        mask.astype(np.uint8),
        cv.MORPH_OPEN,
        kernel
    )

    mask = cv.morphologyEx(
        mask,
        cv.MORPH_CLOSE,
        kernel
    )

    return float(mask.mean())

def calibrate(frame, index):

    name = "White Helmet" if index == 0 else "Red Vest"

    print(name, "색상 부분을 드래그하고 Enter")

    x, y, w, h = cv.selectROI(
        "Sample",
        frame,
        False,
        False
    )

    cv.destroyWindow("Sample")

    if w < 5 or h < 5:
        return None

    roi = frame[y:y+h, x:x+w]

    hsv = cv.cvtColor(
        roi,
        cv.COLOR_BGR2HSV
    ).reshape(-1, 3)

    hue = int(
        np.bincount(hsv[:, 0], minlength=180).argmax()
    )

    sat = int(np.median(hsv[:, 1]))
    val = int(np.median(hsv[:, 2]))

    if index == 0:

        if sat > 75 or val < 100:
            print("흰색 모자 부분을 다시 선택하세요.")
            return None

    else:

        if sat < 60 or not (hue <= 15 or hue >= 165):
            print("빨간 니트 부분을 다시 선택하세요.")
            return None

    print("색상 등록 완료:", hue, sat, val)

    return [hue, sat, val]


def inspect(values, samples):

    if None in samples:
        return "CALIBRATE H + R"

    helmet = values[0] >= LIMIT[0]
    vest = values[1] >= LIMIT[1]

    if helmet and vest:
        return "PASS"

    if not helmet and not vest:
        return "CHECK HELMET VEST"

    if not helmet:
        return "CHECK HELMET"

    return "CHECK VEST"


def describe(folder):

    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler

    question = (folder / "question.txt").read_text()

    state = (folder / "status.json").read_text()

    image_data = base64.b64encode(
        (folder / "scene.jpg").read_bytes()
    ).decode("utf-8")

    handler = Gemma4ChatHandler(
        clip_model_path=str(PROJ)
    )

    llm = Llama(
        model_path=str(GEMMA),
        chat_handler=handler,
        n_gpu_layers=-1,
        n_ctx=2048,
        n_batch=32,
        n_ubatch=32,
        verbose=False
    )

    prompt = f"""
당신은 산업현장 안전관리 보조 AI입니다.

이 시스템은 교육용 모의 작업장입니다.

흰색 모자는 안전모로 간주합니다.
빨간색 니트는 안전조끼로 간주합니다.

검사 결과:
{state}

PASS는 두 장비의 색상이 모두 확인된 상태입니다.
CHECK HELMET은 안전모 재확인이 필요합니다.
CHECK VEST는 안전조끼 재확인이 필요합니다.
CHECK HELMET VEST는 두 장비 모두 재확인이 필요합니다.

사진과 검사 결과를 함께 참고하여 답변하세요.
사진과 검사 결과가 다르면 재검사를 안내하세요.
실제 보호구 인증이나 작업 안전을 보장하지 마세요.

사용자 질문:
{question}

한국어 두 문장 이내로 간결하게 답하세요.
"""

    result = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + image_data
                        }
                    }
                ]
            }
        ],
        max_tokens=120,
        temperature=0.2
    )

    answer = result["choices"][0]["message"]["content"]

    (folder / "reply.txt").write_text(
        answer or "확인이 어렵습니다."
    )


def live(folder):

    from ultralytics import YOLO

    model = YOLO(
        str(ENGINE),
        task="detect"
    )

    if CFG.exists():
        samples = json.loads(CFG.read_text())
    else:
        samples = [None, None]

    cap = cv.VideoCapture(
        PIPELINE,
        cv.CAP_GSTREAMER
    )

    if not cap.isOpened():
        raise RuntimeError("카메라 연결 실패")

    previous = None
    since = time.monotonic()

    last_warning = -100

    warned = False
    logged = False

    voice_process = None

    fps = 0
    prev_time = time.perf_counter()

    window = "EDGE AI - PPE INSPECTION"

    cv.namedWindow(window, cv.WINDOW_NORMAL)
    cv.resizeWindow(window, 1100, 700)

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                raise RuntimeError("카메라 프레임 읽기 실패")

            results = model.predict(
                source=frame,
                classes=[0],
                conf=0.45,
                iou=0.5,
                verbose=False
            )

            boxes = results[0].boxes.xyxy.cpu().numpy()

            view = frame.copy()

            values = []

            state = "STANDBY"

            if len(boxes) > 1:

                state = "ONE PERSON ONLY"

            elif len(boxes) == 1:

                box = boxes[0].astype(int)

                x1, y1, x2, y2 = box

                cv.rectangle(
                    view,
                    (x1, y1),
                    (x2, y2),
                    (255, 180, 0),
                    2
                )

                if y2 - y1 < 220 or y1 < 6:

                    state = "SHOW HEAD AND WAIST"

                else:

                    regions = [
                        get_region(
                            box,
                            (0.26, 0.00, 0.74, 0.145)
                        ),

                        get_region(
                            box,
                            (0.25, 0.32, 0.75, 0.65)
                        )
                    ]

                    blur = cv.GaussianBlur(
                        frame,
                        (5, 5),
                        0
                    )

                    hsv = cv.cvtColor(
                        blur,
                        cv.COLOR_BGR2HSV
                    )

                    for i, rect in enumerate(regions):

                        if samples[i] is not None:

                            value = color_ratio(
                                hsv,
                                rect,
                                samples[i],
                                i
                            )

                        else:

                            value = 0

                        values.append(value)

                        if value >= LIMIT[i]:
                            color = (0, 255, 0)
                        else:
                            color = (0, 0, 255)

                        cv.rectangle(
                            view,
                            rect[:2],
                            rect[2:],
                            color,
                            2
                        )

                        name = "HELMET" if i == 0 else "VEST"

                        cv.putText(
                            view,
                            f"{name}: {value:.0%}",
                            (rect[0], rect[1] + 22),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )

                    state = inspect(values, samples)

            now = time.monotonic()

            if previous != state:

                previous = state
                since = now

                warned = False
                logged = False

            stable = (
                now - since >= STABLE_TIME
                and state in MESSAGES
            )

            if stable and not logged:

                event = {
                    "time": datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "simulation": True,
                    "state": state,
                    "helmet_ratio": round(values[0], 3),
                    "vest_ratio": round(values[1], 3)
                }

                with open(
                    OUT / "events.jsonl",
                    "a",
                    encoding="utf-8"
                ) as file:

                    file.write(
                        json.dumps(event, ensure_ascii=False)
                        + "\n"
                    )

                print("검사 결과:", state)

                logged = True

            if (
                stable
                and state.startswith("CHECK")
                and not warned
                and now - last_warning >= WARNING_INTERVAL
                and (
                    voice_process is None
                    or voice_process.poll() is not None
                )
            ):

                voice_process = subprocess.Popen(
                    APP + ["say", MESSAGES[state]]
                )

                warned = True
                last_warning = now

            current_time = time.perf_counter()

            current_fps = 1 / max(
                current_time - prev_time,
                0.0001
            )

            prev_time = current_time

            fps = (
                current_fps
                if fps == 0
                else 0.9 * fps + 0.1 * current_fps
            )

            if stable and state == "PASS":

                status_color = (0, 255, 0)

            elif stable:

                status_color = (0, 0, 255)

            else:

                status_color = (0, 220, 255)

            display = state

            if state in MESSAGES and not stable:
                display = "INSPECTING..."

            view = cv.copyMakeBorder(
                view,
                65,
                50,
                0,
                0,
                cv.BORDER_CONSTANT,
                value=(30, 25, 20)
            )

            cv.putText(
                view,
                "EDGE AI | PPE INSPECTION DEMO",
                (15, 40),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv.putText(
                view,
                display,
                (550, 42),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2
            )

            cv.putText(
                view,
                f"FPS: {fps:.1f}",
                (1110, 42),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv.putText(
                view,
                "H: Helmet | R: Vest | G: AI Analysis | V: Voice | C: Reset | Q: Exit",
                (15, view.shape[0] - 17),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv.imshow(window, view)

            key = cv.waitKey(1) & 0xFF

            if 65 <= key <= 90:
                key += 32

            if key == ord("q"):
                break

            if key in (ord("h"), ord("r")):

                index = 0 if key == ord("h") else 1

                sample = calibrate(frame, index)

                if sample is not None:

                    samples[index] = sample

                    CFG.write_text(
                        json.dumps(samples)
                    )

                    previous = None

            if key == ord("c"):

                samples = [None, None]

                CFG.unlink(missing_ok=True)

                previous = None

                print("색상 설정 초기화 완료")

            if key in (ord("g"), ord("v")):

                if not stable:

                    print("검사 상태를 2초간 유지하세요.")
                    continue

                if not cv.imwrite(
                    str(folder / "scene.jpg"),
                    frame
                ):
                    print("이미지 저장 실패")
                    continue

                status = {
                    "state": state,
                    "helmet_ratio": round(values[0], 3),
                    "vest_ratio": round(values[1], 3)
                }

                (folder / "status.json").write_text(
                    json.dumps(status)
                )

                mode = "voice" if key == ord("v") else "image"

                (folder / "mode").write_text(mode)

                break

    finally:

        cap.release()
        cv.destroyAllWindows()

        if voice_process is not None:
            voice_process.wait()


def run_demo():

    while True:

        with tempfile.TemporaryDirectory() as tmp:

            folder = Path(tmp)

            print("카메라 시작", flush=True)
            print("H 안전모 | R 안전조끼 | G 이미지 분석")
            print("V 음성 질문 | C 초기화 | Q 종료")

            subprocess.run(
                APP + ["camera", tmp],
                check=True
            )

            if not (folder / "mode").exists():
                return

            mode = (folder / "mode").read_text()

            state = json.loads(
                (folder / "status.json").read_text()
            )["state"]

            question = "안전장비 착용 상태를 알려 주세요."

            if mode == "voice":

                try:

                    question = speech_to_text()

                    if not question:

                        print("음성 인식 실패")
                        continue

                except Exception as error:

                    print("마이크 오류:", error)
                    continue

            print("질문:", question)
            print("Gemma 4 이미지 분석 중...", flush=True)

            (folder / "question.txt").write_text(question)

            try:

                subprocess.run(
                    APP + ["describe", tmp],
                    check=True,
                    timeout=180
                )

                answer = (
                    folder / "reply.txt"
                ).read_text().strip()

            except Exception as error:

                print("Gemma 실행 실패:", error)

                answer = MESSAGES[state]

            print("AI 답변:", answer, flush=True)

            try:

                text_to_speech(answer)

            except Exception as error:

                print("스피커 오류:", error)


def check():

    files = {
        "YOLO INT8": ENGINE,
        "Gemma 4": GEMMA,
        "Gemma mmproj": PROJ,
        "Whisper": WHISPER,
        "Whisper Model": BASE,
        "Piper Python": PIPER,
        "Piper Model": VOICE,
        "Piper Config": Path(str(VOICE) + ".json")
    }

    for name, path in files.items():

        if path.is_file():

            print("[OK]", name)

        else:

            print("[FAIL]", name, path)

    print("마이크:", MIC_DEVICE)
    print("스피커:", SPEAKER)


if __name__ == "__main__":

    command = sys.argv[1] if len(sys.argv) > 1 else "run"

    try:

        if command == "--check":

            check()

        elif command == "--audio":

            text = speech_to_text()

            print("음성 인식 결과:", text)

            text_to_speech(
                text or "음성을 인식하지 못했습니다."
            )

        elif command == "say":

            text_to_speech(sys.argv[2])

        elif command == "camera":

            live(Path(sys.argv[2]))

        elif command == "describe":

            describe(Path(sys.argv[2]))

        else:

            run_demo()

    except KeyboardInterrupt:

        print("프로그램 종료")