"""
UNIVERSAL VIDEO ANALYZER — адаптируется под ЛЮБОЕ видео.
Честный покадровый анализ, авто-типизация, детектор событий, сценарии.
"""

import os
import json
import logging
import subprocess
import tempfile
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, asdict
from collections import Counter
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UniversalAnalyzer")

# ---------- ТИПЫ ВИДЕО И ИХ ПРИЗНАКИ ----------

VIDEO_TYPES = {
    "sport_goal": {
        "keywords": ["goal", "football", "soccer", "score", "stadium", "гол", "мяч"],
        "objects": ["ball", "sports ball", "person playing sports"],
        "actions": ["playing", "running", "jumping", "celebrating"],
        "typical_duration": (5, 60),
        "energy": "high"
    },
    "event_cake": {
        "keywords": ["cake", "birthday", "candle", "celebration", "торт", "свечи"],
        "objects": ["cake", "candle", "food", "gift"],
        "actions": ["eating", "celebrating", "laughing", "blowing"],
        "typical_duration": (10, 120),
        "energy": "medium"
    },
    "pet_moment": {
        "keywords": ["dog", "cat", "pet", "animal", "trick", "кот", "собака"],
        "objects": ["dog", "cat", "animal"],
        "actions": ["running", "jumping", "playing", "eating"],
        "typical_duration": (3, 30),
        "energy": "medium"
    },
    "conversation": {
        "keywords": ["talking", "speaking", "interview", "говорят"],
        "objects": ["person", "microphone"],
        "actions": ["talking", "speaking", "sitting"],
        "typical_duration": (10, 300),
        "energy": "low"
    },
    "dance_music": {
        "keywords": ["dance", "music", "party", "concert", "танец"],
        "objects": ["person", "musical instrument"],
        "actions": ["dancing", "jumping", "moving"],
        "typical_duration": (10, 60),
        "energy": "high"
    },
    "travel_view": {
        "keywords": ["nature", "city", "landscape", "beach", "mountain"],
        "objects": ["tree", "building", "water", "mountain", "sky"],
        "actions": ["standing", "walking"],
        "typical_duration": (5, 60),
        "energy": "low"
    },
    "gaming_clip": {
        "keywords": ["game", "screen", "kill", "win", "игра"],
        "objects": ["tv", "monitor", "laptop"],
        "actions": ["sitting", "watching"],
        "typical_duration": (5, 60),
        "energy": "medium"
    },
    "random_life": {
        "keywords": [],
        "objects": [],
        "actions": [],
        "typical_duration": (1, 300),
        "energy": "medium"
    }
}


# ---------- МОДЕЛИ ДАННЫХ ----------

@dataclass
class FrameAnalysis:
    """Анализ одного кадра/секунды"""
    time_sec: float

    # Движение
    motion_level: float = 0.0  # 0..1

    # Звук
    volume_level: float = 0.0  # 0..1
    has_speech: bool = False
    speech_text: str = ""
    speech_lang: str = ""

    # Визуал
    objects_detected: List[str] = None
    scene_type: str = ""  # kitchen/outdoor/stadium...
    action_type: str = ""  # standing/running/eating...

    # Лица
    faces_count: int = 0
    emotions: List[str] = None

    # Итоговая оценка
    interest_score: float = 0.0  # 0..1 насколько интересный момент
    is_boring: bool = True

    def __post_init__(self):
        if self.objects_detected is None:
            self.objects_detected = []
        if self.emotions is None:
            self.emotions = []


@dataclass
class VideoEvent:
    """Найденное событие в видео"""
    start_sec: float
    peak_sec: float
    end_sec: float
    event_type: str  # goal/cake_throw/laugh_peak/talking/dance_move
    description: str
    importance: float  # 0..1
    involved_objects: List[str]
    involved_actions: List[str]


@dataclass
class VideoStructure:
    """Структура видео"""
    intro_end: float  # где заканчивается вступление
    buildup_start: float
    climax_start: float
    climax_end: float
    outro_start: float
    has_clear_structure: bool


@dataclass
class UniversalReport:
    """Полный универсальный отчёт"""
    video_path: str
    duration: float

    # Тип видео
    video_type: str  # sport_goal/event_cake/pet_moment/...
    type_confidence: float  # насколько уверены в типе

    # Покадровый анализ
    frames: List[FrameAnalysis]

    # Структура
    structure: Optional[VideoStructure]

    # События
    events: List[VideoEvent]

    # Общее
    transcript: str
    language: str
    dominant_emotion: str
    faces_total: int
    has_privacy_risk: bool

    # Сценарии
    suggested_scenarios: List[Dict[str, Any]]


# ---------- УНИВЕРСАЛЬНЫЙ АНАЛИЗАТОР ----------

class UniversalAnalyzer:
    """
    Анализирует ЛЮБОЕ видео и адаптируется под его содержимое.
    """

    def __init__(self):
        self.scene_detector = None
        self.face_analyzer = None
        self.content_extractor = None

    def analyze(self, video_path: str) -> UniversalReport:
        """Полный анализ любого видео."""
        logger.info(f"🔬 УНИВЕРСАЛЬНЫЙ АНАЛИЗ: {video_path}")

        # 0. Длительность
        duration = self._get_duration(video_path)
        logger.info(f"⏱ Длительность: {duration:.0f}с")

        # 1. Покадровый анализ (каждую секунду)
        logger.info("📹 Покадровый анализ...")
        frames = self._analyze_every_second(video_path, duration)

        # 2. Звук и речь
        logger.info("🎤 Анализ звука...")
        frames = self._add_audio_analysis(video_path, frames, duration)

        # 3. Определяем тип видео
        logger.info("🏷 Определяю тип видео...")
        video_type, type_confidence = self._detect_video_type(frames, duration)
        logger.info(f"Тип: {video_type} (уверенность: {type_confidence:.0%})")

        # 4. Находим структуру
        structure = self._find_structure(frames, video_type)

        # 5. Находим события
        events = self._detect_events(frames, video_type)

        # 6. Общая информация
        transcript = " ".join([f.speech_text for f in frames if f.speech_text])
        language = self._detect_language(frames)
        dominant_emotion = self._dominant_emotion(frames)
        faces_total = sum(1 for f in frames if f.faces_count > 0)

        # 7. Генерируем сценарии
        scenarios = self._generate_scenarios(frames, events, video_type, duration)

        report = UniversalReport(
            video_path=video_path,
            duration=duration,
            video_type=video_type,
            type_confidence=type_confidence,
            frames=frames,
            structure=structure,
            events=events,
            transcript=transcript,
            language=language,
            dominant_emotion=dominant_emotion,
            faces_total=faces_total,
            has_privacy_risk=faces_total > 3,
            suggested_scenarios=scenarios
        )

        logger.info(f"✅ Анализ завершён: {len(events)} событий, {len(scenarios)} сценариев")
        return report

    def _get_duration(self, video_path: str) -> float:
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return float(json.loads(result.stdout)["format"]["duration"])

    def _analyze_every_second(self, video_path: str, duration: float) -> List[FrameAnalysis]:
        """Анализирует каждый кадр видео."""
        from scene_detector import SmartSceneDetector
        if self.scene_detector is None:
            self.scene_detector = SmartSceneDetector()

        # Извлекаем кадры каждую секунду
        frames_data = self.scene_detector.analyze(
            video_path=video_path,
            user_query_criteria=["person", "animal", "food", "sports", "nature",
                                 "indoor", "outdoor", "action", "celebration"],
            frame_interval=1.0,
            min_relevance=0.0
        )

        # Анализ движения (через разницу кадров)
        motion_data = self._calculate_motion(video_path, duration)

        # Анализ лиц
        from face_analyzer import FaceAnalyzer
        if self.face_analyzer is None:
            self.face_analyzer = FaceAnalyzer()
        face_report = self.face_analyzer.analyze_video(video_path, sample_every=0.5)

        frames = []
        all_scenes = frames_data.get("all_scenes", [])

        for t in range(int(duration)):
            frame = FrameAnalysis(time_sec=float(t))

            # Сцена
            for scene in all_scenes:
                if scene["start_sec"] <= t <= scene["end_sec"]:
                    frame.objects_detected = scene.get("objects", [])
                    frame.action_type = scene.get("actions", [""])[0] if scene.get("actions") else ""
                    frame.scene_type = self._guess_scene_type(scene)
                    break

            # Движение
            frame.motion_level = motion_data.get(t, 0.0)

            # Лица
            faces_now = self.face_analyzer.get_faces_at_time(face_report, t)
            frame.faces_count = len(faces_now)
            frame.emotions = list(set(f.emotion for f in faces_now))

            # Базовая интересность
            frame.interest_score = self._calculate_interest(frame)
            frame.is_boring = frame.interest_score < 0.2

            frames.append(frame)

        return frames

    def _calculate_motion(self, video_path: str, duration: float) -> Dict[int, float]:
        """Считает уровень движения по секундам."""
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)

        motion_by_second = {}
        prev_frame = None

        for sec in range(int(duration)):
            frame_num = int(sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()

            if not ret:
                motion_by_second[sec] = 0.0
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray)
                motion = np.mean(diff) / 255.0
                motion_by_second[sec] = round(min(motion * 3, 1.0), 3)
            else:
                motion_by_second[sec] = 0.0

            prev_frame = gray

        cap.release()
        return motion_by_second

    def _add_audio_analysis(self, video_path: str, frames: List[FrameAnalysis], duration: float) -> List[FrameAnalysis]:
        """Добавляет анализ звука."""
        from content_extractor import ContentExtractor
        if self.content_extractor is None:
            self.content_extractor = ContentExtractor(whisper_model="tiny")

        try:
            content_report = self.content_extractor.transcribe(video_path)

            for frame in frames:
                t = frame.time_sec
                for seg in content_report.speech_segments:
                    if seg.start <= t <= seg.end:
                        frame.has_speech = True
                        frame.speech_text = seg.text
                        frame.speech_lang = content_report.language
                        break
        except Exception as e:
            logger.warning(f"Анализ речи не удался: {e}")

        return frames

    def _guess_scene_type(self, scene: dict) -> str:
        """Угадывает тип сцены."""
        objects = " ".join(scene.get("objects", [])).lower()
        actions = " ".join(scene.get("actions", [])).lower()

        if "kitchen" in objects or "food" in objects: return "kitchen"
        if "stadium" in objects or "field" in objects: return "stadium"
        if "beach" in objects or "water" in objects: return "outdoor"
        if "room" in objects or "indoor" in objects: return "indoor"
        if "street" in objects or "car" in objects: return "street"
        return "general"

    def _calculate_interest(self, frame: FrameAnalysis) -> float:
        """Считает интересность кадра."""
        score = 0.0

        # Движение — это интересно
        score += frame.motion_level * 0.3

        # Речь — интересно
        if frame.has_speech:
            score += 0.2

        # Лица и эмоции
        if frame.faces_count > 0:
            score += 0.15
        if any(e in ["happy", "surprised"] for e in frame.emotions):
            score += 0.2

        # Объекты
        interesting_objects = ["cake", "ball", "animal", "dog", "cat", "gift"]
        if any(obj in " ".join(frame.objects_detected).lower() for obj in interesting_objects):
            score += 0.15

        return min(score, 1.0)

    def _detect_video_type(self, frames: List[FrameAnalysis], duration: float) -> tuple:
        """Определяет тип видео."""
        scores = {}

        all_objects = []
        all_actions = []
        for f in frames:
            all_objects.extend(f.objects_detected)
            all_actions.append(f.action_type)

        all_text = " ".join([o.lower() for o in all_objects] + [a.lower() for a in all_actions if a])

        for vtype, config in VIDEO_TYPES.items():
            score = 0.0

            # Проверяем ключевые слова
            for kw in config["keywords"]:
                if kw in all_text:
                    score += 0.15

            # Проверяем объекты
            for obj in config["objects"]:
                if obj in all_text:
                    score += 0.2

            # Проверяем действия
            for act in config["actions"]:
                if act in all_actions:
                    score += 0.15

            # Проверяем длительность
            min_dur, max_dur = config["typical_duration"]
            if min_dur <= duration <= max_dur:
                score += 0.1

            scores[vtype] = min(score, 1.0)

        # Выбираем лучший тип
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type]

        # Если уверенность низкая — random_life
        if confidence < 0.2:
            return "random_life", 0.5

        return best_type, confidence

    def _find_structure(self, frames: List[FrameAnalysis], video_type: str) -> Optional[VideoStructure]:
        """Находит структуру видео."""
        if len(frames) < 5:
            return None

        # Ищем пик интереса
        peak_idx = max(range(len(frames)), key=lambda i: frames[i].interest_score)

        # Интро — первые 20% до первого всплеска
        intro_end = len(frames) * 0.2
        for i in range(len(frames)):
            if frames[i].interest_score > 0.3:
                intro_end = i
                break

        # Аутро — последние 15% после последнего всплеска
        outro_start = len(frames) * 0.85
        for i in range(len(frames) - 1, -1, -1):
            if frames[i].interest_score > 0.3:
                outro_start = i + 1
                break

        return VideoStructure(
            intro_end=intro_end,
            buildup_start=intro_end,
            climax_start=peak_idx - 1,
            climax_end=peak_idx + 1,
            outro_start=outro_start,
            has_clear_structure=(peak_idx > intro_end and outro_start > peak_idx)
        )

    def _detect_events(self, frames: List[FrameAnalysis], video_type: str) -> List[VideoEvent]:
        """Находит ключевые события."""
        events = []

        # Ищем пики интереса
        peaks = []
        for i in range(1, len(frames) - 1):
            if (frames[i].interest_score > 0.4 and
                    frames[i].interest_score > frames[i - 1].interest_score and
                    frames[i].interest_score > frames[i + 1].interest_score):
                peaks.append(i)

        for peak in peaks:
            # Расширяем событие влево и вправо
            start = peak
            while start > 0 and frames[start - 1].interest_score > 0.15:
                start -= 1

            end = peak
            while end < len(frames) - 1 and frames[end + 1].interest_score > 0.15:
                end += 1

            # Определяем тип события
            event_type = self._classify_event(frames[peak], video_type)

            # Описание
            description = self._describe_event(frames, start, peak, end)

            events.append(VideoEvent(
                start_sec=float(start),
                peak_sec=float(peak),
                end_sec=float(end),
                event_type=event_type,
                description=description,
                importance=frames[peak].interest_score,
                involved_objects=frames[peak].objects_detected,
                involved_actions=[frames[peak].action_type] if frames[peak].action_type else []
            ))

        # Убираем пересекающиеся
        filtered = []
        for event in sorted(events, key=lambda e: e.importance, reverse=True):
            overlaps = False
            for f in filtered:
                if not (event.end_sec < f.start_sec or event.start_sec > f.end_sec):
                    overlaps = True
                    break
            if not overlaps:
                filtered.append(event)

        return sorted(filtered, key=lambda e: e.start_sec)[:10]

    def _classify_event(self, frame: FrameAnalysis, video_type: str) -> str:
        """Классифицирует тип события."""
        if video_type == "sport_goal":
            if frame.motion_level > 0.5 and frame.faces_count > 0:
                return "goal_celebration"
            return "game_moment"

        if video_type == "event_cake":
            if "cake" in " ".join(frame.objects_detected).lower():
                if frame.motion_level > 0.4:
                    return "cake_throw"
                return "cake_moment"
            if frame.faces_count > 0 and "happy" in frame.emotions:
                return "reaction_moment"

        if video_type == "pet_moment":
            if frame.motion_level > 0.5:
                return "pet_action"
            return "pet_cute"

        if frame.has_speech and frame.faces_count > 0:
            return "speech_moment"

        if frame.motion_level > 0.6:
            return "action_peak"

        if "happy" in frame.emotions:
            return "happy_moment"

        return "interesting_moment"

    def _describe_event(self, frames, start, peak, end) -> str:
        """Описывает событие словами."""
        f = frames[peak]
        parts = []

        if f.action_type:
            parts.append(f.action_type)
        if f.objects_detected:
            parts.append(f"с {', '.join(f.objects_detected[:2])}")
        if f.has_speech:
            parts.append(f"говорят: '{f.speech_text[:50]}'")
        if f.emotions:
            parts.append(f"эмоции: {', '.join(f.emotions)}")

        return ". ".join(parts) if parts else "активный момент"

    def _detect_language(self, frames: List[FrameAnalysis]) -> str:
        for f in frames:
            if f.speech_lang:
                return f.speech_lang
        return "unknown"

    def _dominant_emotion(self, frames: List[FrameAnalysis]) -> str:
        all_emotions = []
        for f in frames:
            all_emotions.extend(f.emotions)
        if all_emotions:
            return Counter(all_emotions).most_common(1)[0][0]
        return "neutral"

    def _generate_scenarios(self, frames, events, video_type, duration) -> List[Dict]:
        """Генерирует сценарии монтажа."""
        scenarios = []

        # Сценарий 1: Обрезать скучное
        interesting_frames = [f for f in frames if not f.is_boring]
        if interesting_frames:
            first = interesting_frames[0].time_sec
            last = interesting_frames[-1].time_sec
            scenarios.append({
                "title": "✂️ Обрезать скучное",
                "description": f"Убрать пустые моменты, оставить {first:.0f}-{last:.0f}с",
                "type": "trim_boring",
                "duration": last - first,
                "keep_from": first,
                "keep_to": last
            })

        # Сценарий 2: Лучшие моменты
        if events:
            best = sorted(events, key=lambda e: e.importance, reverse=True)[:3]
            best = sorted(best, key=lambda e: e.start_sec)
            total_dur = sum(e.end_sec - e.start_sec for e in best)
            scenarios.append({
                "title": "⭐ Лучшие моменты",
                "description": f"Топ-{len(best)} событий, общая длительность {total_dur:.0f}с",
                "type": "highlights",
                "duration": total_dur,
                "events": [{"start": e.start_sec, "end": e.end_sec, "desc": e.description} for e in best]
            })

        # Сценарий 3: Зависит от типа
        if video_type == "event_cake":
            cake_events = [e for e in events if "cake" in e.event_type]
            if cake_events:
                scenarios.append({
                    "title": "🎂 Только торт!",
                    "description": "Момент с тортом и реакция",
                    "type": "cake_only",
                    "duration": cake_events[0].end_sec - cake_events[0].start_sec + 3,
                    "events": [{"start": cake_events[0].start_sec, "end": cake_events[0].end_sec + 2}]
                })

        if video_type == "sport_goal":
            goal_events = [e for e in events if "goal" in e.event_type]
            if goal_events:
                scenarios.append({
                    "title": "⚽ Нарезка голов",
                    "description": f"{len(goal_events)} голов с эмоциями",
                    "type": "goal_reel",
                    "duration": sum(e.end_sec - e.start_sec for e in goal_events) + len(goal_events) * 2,
                    "events": [{"start": e.start_sec - 1, "end": e.end_sec + 1, "desc": e.description} for e in
                               goal_events]
                })

        if video_type == "conversation":
            scenarios.append({
                "title": "💬 С субтитрами",
                "description": "Весь разговор с автосубтитрами",
                "type": "subtitled",
                "duration": duration,
                "keep_all": True,
                "add_subtitles": True
            })

        # Сценарий 4: Полное видео с улучшениями
        scenarios.append({
            "title": "🎬 Всё видео с обработкой",
            "description": "Оставить всё, добавить цветокоррекцию и стабилизацию",
            "type": "full_enhanced",
            "duration": duration,
            "keep_all": True,
            "enhance": True
        })

        return scenarios

    def to_dict(self, report: UniversalReport) -> dict:
        """Сериализует отчёт."""
        return {
            "video": report.video_path,
            "duration": report.duration,
            "video_type": report.video_type,
            "type_confidence": report.type_confidence,
            "language": report.language,
            "transcript": report.transcript[:300],
            "dominant_emotion": report.dominant_emotion,
            "faces_total": report.faces_total,
            "privacy_risk": True if report.has_privacy_risk else False,
            "events_count": len(report.events),
            "events": [
                {
                    "start": e.start_sec,
                    "peak": e.peak_sec,
                    "end": e.end_sec,
                    "type": e.event_type,
                    "description": e.description,
                    "importance": round(e.importance, 2)
                }
                for e in report.events
            ],
            "structure": {
                "intro_end": report.structure.intro_end if report.structure else 0,
                "climax": report.structure.climax_start if report.structure else 0,
                "outro_start": report.structure.outro_start if report.structure else 0
            } if report.structure else None,
            "interest_timeline": [
                {"time": f.time_sec, "score": round(f.interest_score, 2), "boring": True if f.is_boring else False}
                for f in report.frames[::2]  # каждый второй для компактности
            ],
            "scenarios": report.suggested_scenarios
        }


# ---------- ТЕСТ ----------

if __name__ == "__main__":
    test_video = "test_video.mp4"

    if os.path.exists(test_video):
        print("🔬 УНИВЕРСАЛЬНЫЙ АНАЛИЗ ВИДЕО")
        print("=" * 60)

        analyzer = UniversalAnalyzer()
        report = analyzer.analyze(test_video)

        print(f"\n📹 Тип видео: {report.video_type}")
        print(f"🎯 Уверенность: {report.type_confidence:.0%}")
        print(f"⏱ Длительность: {report.duration:.0f}с")
        print(f"🗣 Язык: {report.language}")
        print(f"👤 Лиц: {report.faces_total}")

        print(f"\n📊 СТРУКТУРА:")
        if report.structure and report.structure.has_clear_structure:
            print(f"  Интро: 0-{report.structure.intro_end:.0f}с")
            print(f"  Кульминация: {report.structure.climax_start:.0f}-{report.structure.climax_end:.0f}с")
            print(f"  Аутро: {report.structure.outro_start:.0f}-{report.duration:.0f}с")
        else:
            print(f"  Короткое видео, структура не выражена")

        print(f"\n📈 ИНТЕРЕСНОСТЬ ПО СЕКУНДАМ:")
        for f in report.frames:
            bar = "█" * int(f.interest_score * 20)
            status = "😴" if f.is_boring else "🔥"
            print(f"  {f.time_sec:4.0f}с {status} {bar} {f.interest_score:.0%}")

        print(f"\n🎯 СОБЫТИЯ ({len(report.events)}):")
        for i, e in enumerate(report.events, 1):
            print(f"  {i}. [{e.start_sec:.0f}-{e.end_sec:.0f}с] {e.event_type}")
            print(f"     {e.description}")
            print(f"     Важность: {e.importance:.0%}")

        print(f"\n📝 ТРАНСКРИПТ:")
        print(f"  {report.transcript[:200]}...")

        print(f"\n🎬 ПРЕДЛАГАЕМЫЕ СЦЕНАРИИ ({len(report.suggested_scenarios)}):")
        for i, s in enumerate(report.suggested_scenarios, 1):
            print(f"\n  {i}. {s['title']}")
            print(f"     {s['description']}")
            print(f"     Тип: {s['type']}, Длительность: {s.get('duration', '?')}с")

        # Сохраняем
        with open("universal_report.json", "w", encoding="utf-8") as f:
            json.dump(analyzer.to_dict(report), f, indent=2, ensure_ascii=False)
        print(f"\n✅ Сохранено в universal_report.json")

    else:
        print(f"Файл {test_video} не найден.")