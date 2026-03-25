"""
Прототип детекции уборки столиков по видео.
Используем YOLOv8n для обнаружения людей + конечный автомат для отслеживания состояния стола.
Запуск: python main.py --video video1.mp4
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# --- Настройки ---

CONFIDENCE_THRESHOLD = 0.35       # порог уверенности YOLO
PERSON_CLASS_ID = 0               # id класса "person" в COCO
INTERSECTION_RATIO_THRESHOLD = 0.15  # мин. доля пересечения bbox с ROI
DEBOUNCE_FRAMES = 20              # защита от мерцания (кол-во кадров)

# цвета BGR
COLOR_EMPTY = (0, 200, 0)       # GREEN
COLOR_OCCUPIED = (0, 0, 220)    # RED
COLOR_TEXT_BG = (30, 30, 30)    # GRAY
COLOR_WHITE = (255, 255, 255)   # WHITE


class TableState(Enum):
    """Два состояния стола."""
    EMPTY = "Empty"             # Свободен
    OCCUPIED = "Occupied"       # Занят


@dataclass
class TableStateMachine:
    """Конечный автомат — следит за тем, занят стол или пуст."""

    state: TableState = TableState.EMPTY
    frames_without_person: int = 0
    frames_with_person: int = 0
    event_log: List[Dict] = field(default_factory=list)

    def update(self, person_detected: bool, frame_number: int, fps: float) -> Optional[str]:
        """Обновляет состояние на основе текущего кадра и возвращает событие (или None)."""
        timestamp = frame_number / fps
        event = None

        if person_detected:
            self.frames_without_person = 0
            self.frames_with_person += 1

            # переход пусто -> занято
            if self.state == TableState.EMPTY and self.frames_with_person >= DEBOUNCE_FRAMES // 2:
                self.state = TableState.OCCUPIED
                event = "подход к столу"
                self._log_event(event, frame_number, timestamp)
                print(f" кадр {frame_number:>6d} | {timestamp:>7.1f}с | {event}")
        else:
            self.frames_with_person = 0
            self.frames_without_person += 1

            # переход занято -> пусто
            if self.state == TableState.OCCUPIED and self.frames_without_person >= DEBOUNCE_FRAMES:
                self.state = TableState.EMPTY
                event = "стол освободился"
                self._log_event(event, frame_number, timestamp)
                print(f" кадр {frame_number:>6d} | {timestamp:>7.1f}с | {event}")

        return event

    def _log_event(self, event: str, frame_number: int, timestamp: float):
        """Записывает событие в лог."""
        self.event_log.append({
            "frame": frame_number,
            "timestamp_sec": round(timestamp, 2),
            "event": event,
            "state_after": self.state.value
        })


def parse_arguments() -> argparse.Namespace:
    """Парсинг аргументов CLI."""
    parser = argparse.ArgumentParser(
        description="система детекции уборки столиков по видео",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="пример: python main.py --video video1.mp4"
    )
    parser.add_argument("--video", type=str, required=True,
                        help="путь к входному видеофайлу (например, video1.mp4)")
    parser.add_argument("--output", type=str, default="output.mp4",
                        help="путь к выходному видеофайлу (по умолчанию: output.mp4)")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD,
                        help=f"порог уверенности YOLO (по умолчанию: {CONFIDENCE_THRESHOLD})")
    return parser.parse_args()


def select_table_roi(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """Показывает первый кадр, пользователь мышкой выделяет столик. Возвращает (x, y, w, h)."""
    print("\n" + "=" * 60)
    print("  выделение зоны столика")
    print("=" * 60)
    print("  Инструкция:")
    print("    1. Зажмите ЛКМ и выделите область столика")
    print("    2. Нажмите ENTER или SPACE для подтверждения")
    print("    3. Нажмите 'C' для выхода из программы")
    print("=" * 60 + "\n")

    roi = cv2.selectROI("Select Table (ENTER - confirm, C - Quit)",
                        frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()

    x, y, w, h = roi
    if w == 0 or h == 0:
        print("выделите область стола.")
        sys.exit(1)

    print(f"  ROI столика: x={x}, y={y}, ширина={w}, высота={h}")
    return (x, y, w, h)


def calculate_intersection_ratio(box, roi) -> float:
    """Считает, какая доля bbox человека пересекается с ROI стола."""
    bx1, by1, bx2, by2 = box
    rx1, ry1 = roi[0], roi[1]
    rx2, ry2 = roi[0] + roi[2], roi[1] + roi[3]

    # находим область пересечения
    ix1 = max(bx1, rx1)
    iy1 = max(by1, ry1)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)

    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0

    intersection_area = (ix2 - ix1) * (iy2 - iy1)
    box_area = (bx2 - bx1) * (by2 - by1)

    return intersection_area / box_area if box_area > 0 else 0.0


def detect_persons_in_roi(model, frame, roi, confidence) -> Tuple[bool, list]:
    """Прогоняет YOLO, фильтрует только людей и проверяет пересечение с ROI."""
    results = model(frame, conf=confidence, verbose=False)

    person_in_roi = False
    overlapping_boxes = []

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for i in range(len(boxes)):
            # берём только людей
            if int(boxes.cls[i].item()) != PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
            box = (x1, y1, x2, y2)

            # проверяем попадает ли человек в зону стола
            if calculate_intersection_ratio(box, roi) >= INTERSECTION_RATIO_THRESHOLD:
                person_in_roi = True
                overlapping_boxes.append(box)

    return person_in_roi, overlapping_boxes


def draw_visualization(frame, roi, state, person_boxes, frame_number, fps):
    """Рисует на кадре рамку стола, bbox людей и инфо-панель."""
    output = frame.copy()
    rx, ry, rw, rh = roi
    timestamp = frame_number / fps

    color = COLOR_OCCUPIED if state == TableState.OCCUPIED else COLOR_EMPTY

    overlay = output.copy()
    cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), color, -1)
    cv2.addWeighted(overlay, 0.15, output, 0.85, 0, output)

    cv2.rectangle(output, (rx, ry), (rx + rw, ry + rh), color, 3)

    # подпись со статусом над столом
    status_text = f"Table: {state.value}"
    text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    text_x, text_y = rx, ry - 10

    cv2.rectangle(output,
                  (text_x - 5, text_y - text_size[1] - 10),
                  (text_x + text_size[0] + 10, text_y + 5),
                  COLOR_TEXT_BG, -1)
    cv2.putText(output, status_text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # рисуем рамки вокруг людей в зоне
    for (bx1, by1, bx2, by2) in person_boxes:
        cv2.rectangle(output, (bx1, by1), (bx2, by2), (255, 200, 0), 2)
        cv2.putText(output, "Person", (bx1, by1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

    # инфо-панель в углу
    info_lines = [
        f"frame: {frame_number}",
        f"time: {timestamp:.1f}s",
        f"status: {state.value}",
    ]
    for i, line in enumerate(info_lines):
        y_pos = 30 + i * 28
        cv2.rectangle(output, (10, y_pos - 20), (250, y_pos + 8), COLOR_TEXT_BG, -1)
        cv2.putText(output, line, (15, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)

    return output


def compute_analytics(event_log: List[Dict], fps: float) -> pd.DataFrame:
    """Собирает DataFrame из лога событий и считает среднее время простоя стола."""
    if not event_log:
        print("\n нет событий.")
        return pd.DataFrame()

    df = pd.DataFrame(event_log)

    print("\n" + "=" * 70)
    print("  журнал событий")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)

    # считаем промежутки стол освободился -> кто-то подошёл
    gaps = []
    last_empty_time = None

    for _, row in df.iterrows():
        if row["event"] == "стол освободился":
            last_empty_time = row["timestamp_sec"]
        elif row["event"] == "подход к столу" and last_empty_time is not None:
            gaps.append(row["timestamp_sec"] - last_empty_time)
            last_empty_time = None

    print("\n" + "=" * 70)
    print("  аналитика")
    print("=" * 70)

    if gaps:
        avg_gap = sum(gaps) / len(gaps)
        print(f"  количество циклов (освобождение → подход): {len(gaps)}")
        print(f"  среднее время между уходом и подходом:     {avg_gap:.1f} сек")
        print(f"  минимальное время:                         {min(gaps):.1f} сек")
        print(f"  максимальное время:                        {max(gaps):.1f} сек")
        print(f"  все интервалы (сек): {[round(g, 1) for g in gaps]}")
    else:
        print("  недостаточно данных для расчёта среднего времени задержки.")
        print("  требуется хотя бы один полный цикл: освобождение → подход.")

    print("=" * 70)
    return df


def process_video(video_path: str, output_path: str, confidence: float):
    """Главный пайплайн: открываем видео -> выбираем стол -> покадрово обрабатываем -> сохраняем."""

    print(f"\n открытие видео: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"не удалось открыть видео: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"  разрешение:   {width}x{height}")
    print(f"  FPS:          {fps:.1f}")
    print(f"  всего кадров: {total_frames}")
    print(f"  длительность: {duration:.1f} сек")

    # читаем первый кадр и даём пользователю выбрать зону стола
    ret, first_frame = cap.read()
    if not ret:
        print("не удалось прочитать первый кадр")
        sys.exit(1)

    roi = select_table_roi(first_frame)

    print("\n загрузка модели YOLOv8n...")
    model = YOLO("yolov8n.pt")
    print("модель загружена.")

    # настройка записи результата
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"не удалось создать файл: {output_path}")
        sys.exit(1)

    print(f"\n результат сохранён в: {output_path}")

    state_machine = TableStateMachine()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("\n началась покадровая обработка...")
    print("-" * 60)

    frame_number = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # детектим людей и проверяем, есть ли кто в зоне стола
            person_detected, person_boxes = detect_persons_in_roi(model, frame, roi, confidence)

            # обновляем автомат состояний
            state_machine.update(person_detected, frame_number, fps)

            # рисуем визуализацию и пишем кадр
            vis_frame = draw_visualization(frame, roi, state_machine.state,
                                           person_boxes, frame_number, fps)
            writer.write(vis_frame)

            preview = cv2.resize(vis_frame, (width // 2, height // 2)) if width > 1280 else vis_frame
            cv2.imshow("Dodopizza Table Monitor | Q - quit", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n пользователь нажал 'Q'")
                break

            # выводим прогресс каждые 100 кадров
            frame_number += 1
            if frame_number % 100 == 0:
                elapsed = time.time() - start_time
                progress = (frame_number / total_frames) * 100
                speed = frame_number / elapsed if elapsed > 0 else 0
                print(
                    f"  прогресс: {progress:5.1f}% | "
                    f"кадр {frame_number}/{total_frames} | "
                    f"скорость: {speed:.1f} FPS | "
                    f"статус: {state_machine.state.value}"
                )

    except KeyboardInterrupt:
        print("\n обработка остановлена (Ctrl+C)")

    # освобождаем ресурсы
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    elapsed_total = time.time() - start_time
    print(f"\n обработано {frame_number} кадров за {elapsed_total:.1f} сек")
    print(f" результат сохранён: {output_path}")

    # выводим аналитику
    df = compute_analytics(state_machine.event_log, fps)

    # сохраняем лог в csv файл
    if not df.empty:
        csv_path = output_path.replace(".mp4", "_events.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"журнал событий: {csv_path}")


if __name__ == "__main__":
    args = parse_arguments()
    process_video(
        video_path=args.video,
        output_path=args.output,
        confidence=args.confidence
    )
