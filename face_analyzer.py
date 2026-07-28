"""
Face Analyzer — детектор лиц, эмоций и блюр.
Использует MediaPipe (бесплатно, локально).
"""

import os
import cv2
import logging
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass, asdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FaceAnalyzer")

mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh


@dataclass
class FaceInfo:
    """Информация об одном лице"""
    time_sec: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    emotion: str = "neutral"  # happy/sad/surprised/angry/neutral
    emotion_score: float = 0.0
    is_blurred: bool = False


@dataclass
class FaceReport:
    """Полный отчёт о лицах в видео"""
    total_faces_found: int
    faces_by_time: List[FaceInfo]
    dominant_emotion: str
    privacy_risk: bool  # если много лиц — предупреждаем
    blurred_output_path: Optional[str] = None


class FaceAnalyzer:
    """
    Анализирует лица в видео: находит, определяет эмоции, блюрит.
    """

    def __init__(self):
        self.face_detection = mp_face_detection.FaceDetection(
            model_selection=1,  # 1 = full range (для видео)
            min_detection_confidence=0.5
        )
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,
            min_detection_confidence=0.5
        )
        logger.info("MediaPipe Face Detection загружен")

    def analyze_video(self, video_path: str, sample_every: float = 0.5) -> FaceReport:
        """
        Анализирует видео на наличие лиц и эмоций.

        Args:
            video_path: путь к видео
            sample_every: проверять кадр каждые N секунд

        Returns:
            FaceReport с информацией о лицах
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        logger.info(f"Анализирую лица: {duration:.0f}с, {fps:.0f} fps")

        faces_found = []
        frame_interval = int(fps * sample_every)  # каждый N-й кадр
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Анализируем не каждый кадр (для скорости)
            if frame_count % frame_interval != 0:
                frame_count += 1
                continue

            time_sec = frame_count / fps

            # Конвертируем BGR → RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Детектируем лица
            results = self.face_detection.process(rgb_frame)

            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    h, w, _ = frame.shape

                    # Абсолютные координаты
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)

                    # Определяем эмоцию (упрощённо — через расстояние между точками)
                    emotion, emotion_score = self._detect_emotion(rgb_frame, (x, y, bw, bh))

                    faces_found.append(FaceInfo(
                        time_sec=round(time_sec, 2),
                        bbox=(x, y, bw, bh),
                        confidence=round(detection.score[0], 3),
                        emotion=emotion,
                        emotion_score=round(emotion_score, 3)
                    ))

            frame_count += 1

        cap.release()

        # Статистика
        total_faces = len(faces_found)
        emotions = [f.emotion for f in faces_found]
        dominant_emotion = max(set(emotions), key=emotions.count) if emotions else "neutral"
        privacy_risk = total_faces > 5  # много лиц → нужно предупредить

        logger.info(f"Найдено лиц: {total_faces}, доминирующая эмоция: {dominant_emotion}")

        return FaceReport(
            total_faces_found=total_faces,
            faces_by_time=faces_found,
            dominant_emotion=dominant_emotion,
            privacy_risk=privacy_risk
        )

    def _detect_emotion(self, rgb_frame, bbox) -> Tuple[str, float]:
        """
        Упрощённый детектор эмоций по landmarks лица.
        Сравнивает расстояния между ключевыми точками.
        """
        x, y, w, h = bbox

        # Обрезаем область лица
        face_roi = rgb_frame[max(0, y):y + h, max(0, x):x + w]

        if face_roi.size == 0:
            return "neutral", 0.0

        # Используем Face Mesh для точных точек
        results = self.face_mesh.process(face_roi)

        if not results.multi_face_landmarks:
            return "neutral", 0.5

        landmarks = results.multi_face_landmarks[0]

        # Ключевые точки:
        # 13 — верхняя губа, 14 — нижняя губа (рот)
        # 159, 386 — уголки губ
        # 33, 133 — уголки глаз

        h_roi, w_roi = face_roi.shape[:2]

        # Получаем координаты рта
        upper_lip = np.array([landmarks.landmark[13].x * w_roi,
                              landmarks.landmark[13].y * h_roi])
        lower_lip = np.array([landmarks.landmark[14].x * w_roi,
                              landmarks.landmark[14].y * h_roi])
        left_corner = np.array([landmarks.landmark[61].x * w_roi,
                                landmarks.landmark[61].y * h_roi])
        right_corner = np.array([landmarks.landmark[291].x * w_roi,
                                 landmarks.landmark[291].y * h_roi])

        # Расстояния
        mouth_open = np.linalg.norm(upper_lip - lower_lip)
        mouth_wide = np.linalg.norm(left_corner - right_corner)
        smile_ratio = mouth_open / max(mouth_wide, 0.01)

        # Эвристика эмоций
        if smile_ratio > 0.5:
            return "happy", min(smile_ratio, 1.0)
        elif smile_ratio < 0.1:
            return "sad", 0.7
        elif mouth_open > 0.4 * mouth_wide:
            return "surprised", 0.8
        else:
            return "neutral", 0.6

    def blur_faces(self, video_path: str, output_path: str) -> str:
        """
        Блюрит все лица в видео. Создаёт новый файл.

        Args:
            video_path: исходное видео
            output_path: куда сохранить

        Returns:
            Путь к заблюренному видео
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        logger.info(f"Блюрю лица: {video_path} → {output_path}")
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb_frame)

            if results.detections:
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * width)
                    y = int(bbox.ymin * height)
                    w = int(bbox.width * width)
                    h = int(bbox.height * height)

                    # Блюрим область лица
                    face_roi = frame[y:y + h, x:x + w]
                    if face_roi.size > 0:
                        blurred = cv2.GaussianBlur(face_roi, (99, 99), 30)
                        frame[y:y + h, x:x + w] = blurred

            out.write(frame)
            frame_count += 1

            if frame_count % 100 == 0:
                logger.info(f"  Обработано кадров: {frame_count}")

        cap.release()
        out.release()

        logger.info(f"✅ Заблюрено лиц, сохранено: {output_path}")
        return output_path

    def get_faces_at_time(self, report: FaceReport, time_sec: float) -> List[FaceInfo]:
        """Возвращает лица в конкретный момент времени."""
        tolerance = 0.5  # секунд
        return [f for f in report.faces_by_time
                if abs(f.time_sec - time_sec) < tolerance]


# ---------- ТЕСТ ----------

if __name__ == "__main__":
    test_video = "test_video.mp4"

    if os.path.exists(test_video):
        analyzer = FaceAnalyzer()

        # 1. Анализ лиц
        print("👤 АНАЛИЗ ЛИЦ...")
        report = analyzer.analyze_video(test_video, sample_every=0.5)

        print(f"\nНайдено лиц: {report.total_faces_found}")
        print(f"Доминирующая эмоция: {report.dominant_emotion}")
        print(f"Риск приватности: {'⚠️ Да' if report.privacy_risk else '✅ Нет'}")

        if report.faces_by_time:
            print(f"\nПримеры лиц:")
            for face in report.faces_by_time[:5]:
                print(
                    f"  {face.time_sec:.1f}с | {face.emotion} ({face.emotion_score:.0%}) | уверенность: {face.confidence:.0%}")

        # 2. Блюр лиц (создаёт отдельный файл)
        print(f"\n🕶 БЛЮР ЛИЦ...")
        blurred_path = "test_video_blurred.mp4"
        analyzer.blur_faces(test_video, blurred_path)

        print(f"\n✅ Оригинал: {test_video}")
        print(f"✅ С блюром: {blurred_path}")
    else:
        print(f"Файл {test_video} не найден.")