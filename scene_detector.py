"""
Scene Detector v2 — умный анализ видео.
1. Разбивает видео на смысловые куски
2. Описывает каждый кусок через CLIP + Gemini
3. Сравнивает с запросом пользователя
4. Выдаёт только релевантные моменты
"""

import os
import subprocess
import tempfile
import json
import re
import logging
from typing import List, Optional
from dataclasses import dataclass

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SceneDetector")


# ---------- МОДЕЛИ ----------

@dataclass
class SceneDescription:
    """Описание одного куска видео"""
    start_sec: float
    end_sec: float
    description: str          # что происходит
    objects: List[str]        # объекты в кадре
    actions: List[str]        # действия
    mood: str                 # настроение (весело, грустно, напряжённо)
    relevance_score: float    # насколько соответствует запросу (0..1)

@dataclass
class VideoSummary:
    """Полное описание видео"""
    topic: str                # общая тема ("футбольный матч")
    scenes: List[SceneDescription]
    total_duration: float


# ---------- УМНЫЙ ДЕТЕКТОР ----------

class SmartSceneDetector:
    """
    Анализирует видео с пониманием контекста.
    """

    def __init__(self, device: str = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        logger.info(f"Устройство: {self.device}")
        logger.info("Загружаю CLIP...")

        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model.to(self.device)
        self.clip_model.eval()

        logger.info("CLIP готов")

    def extract_keyframes(self, video_path: str, interval: float = 1.0) -> List[str]:
        """Извлекает кадры каждые N секунд"""
        temp_dir = tempfile.mkdtemp(prefix="nexus_frames_")

        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", f"fps={1.0/interval}",
            "-qscale:v", "2", "-y",
            f"{temp_dir}/frame_%04d.jpg"
        ]

        logger.info(f"Извлекаю кадры каждые {interval}с...")
        subprocess.run(cmd, capture_output=True, check=True)

        frames = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.endswith(".jpg")])
        logger.info(f"Извлечено {len(frames)} кадров")
        return frames

    def describe_frame(self, image_path: str) -> dict:
        """
        Описывает один кадр: что на нём, какие объекты, действия.
        Использует CLIP для классификации по большому набору категорий.
        """
        # Большой список возможных описаний
        categories = [
            # Спорт
            "playing football", "playing basketball", "running", "jumping",
            "scoring a goal", "celebrating goal", "crowd cheering",
            # Животные
            "a dog", "a cat", "a bird", "an animal doing tricks",
            "a pet playing", "wild animals",
            # Люди и эмоции
            "people laughing", "people smiling", "people talking",
            "people celebrating", "people eating", "people dancing",
            "a person crying", "surprised faces", "angry person",
            # Предметы
            "a birthday cake", "a gift", "a ball", "a car",
            "food on table", "a phone", "a computer screen",
            # Природа
            "outdoor scene", "indoor scene", "beach", "forest",
            "city street", "kitchen", "living room",
            # Настроение
            "happy atmosphere", "tense moment", "romantic scene",
            "exciting event", "boring scene", "chaotic scene"
        ]

        try:
            image = Image.open(image_path).convert("RGB")
        except:
            return {"objects": [], "actions": [], "mood": "unknown"}

        inputs = self.clip_processor(
            text=categories,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]

        # Отбираем категории с высокой уверенностью
        results = []
        for i, cat in enumerate(categories):
            score = probs[i].item()
            if score > 0.1:  # низкий порог чтобы собрать всё
                results.append((cat, score))

        results.sort(key=lambda x: x[1], reverse=True)

        # Разделяем на объекты, действия, настроение
        objects = []
        actions = []
        mood = "neutral"

        mood_keywords = ["happy", "tense", "romantic", "exciting", "boring", "chaotic"]
        action_keywords = ["playing", "running", "jumping", "scoring", "celebrating",
                          "cheering", "doing", "laughing", "smiling", "talking",
                          "eating", "dancing", "crying"]

        for cat, score in results[:10]:
            if any(m in cat for m in mood_keywords):
                if mood == "neutral" or score > 0.3:
                    mood = cat
            elif any(a in cat for a in action_keywords):
                actions.append(cat)
            else:
                objects.append(cat)

        return {
            "objects": objects[:5],
            "actions": actions[:5],
            "mood": mood
        }

    def group_into_scenes(self, frame_descriptions: List[dict], interval: float) -> List[dict]:
        """
        Группирует похожие кадры в сцены.
        Если соседние кадры описываются одинаково — это одна сцена.
        """
        if not frame_descriptions:
            return []

        scenes = []
        current_scene = {
            "start": 0.0,
            "end": interval,
            "descriptions": [frame_descriptions[0]]
        }

        for i in range(1, len(frame_descriptions)):
            prev = frame_descriptions[i-1]
            curr = frame_descriptions[i]

            # Сравниваем действия (если поменялись — новая сцена)
            prev_actions = set(prev.get("actions", []))
            curr_actions = set(curr.get("actions", []))

            similarity = len(prev_actions & curr_actions) / max(len(prev_actions | curr_actions), 1)

            if similarity < 0.3:  # сцена изменилась
                scenes.append(current_scene)
                current_scene = {
                    "start": i * interval,
                    "end": (i + 1) * interval,
                    "descriptions": [curr]
                }
            else:
                current_scene["end"] = (i + 1) * interval
                current_scene["descriptions"].append(curr)

        scenes.append(current_scene)

        # Для каждой сцены собираем общее описание
        result = []
        for scene in scenes:
            # Собираем все действия и объекты
            all_actions = []
            all_objects = []
            moods = []

            for desc in scene["descriptions"]:
                all_actions.extend(desc.get("actions", []))
                all_objects.extend(desc.get("objects", []))
                moods.append(desc.get("mood", "neutral"))

            # Оставляем уникальные
            unique_actions = list(set(all_actions))[:5]
            unique_objects = list(set(all_objects))[:5]
            dominant_mood = max(set(moods), key=moods.count) if moods else "neutral"

            # Формируем текстовое описание сцены
            desc_parts = []
            if unique_actions:
                desc_parts.append(", ".join(unique_actions[:3]))
            if unique_objects:
                desc_parts.append("with " + ", ".join(unique_objects[:3]))

            description = ". ".join(desc_parts) if desc_parts else "unclear scene"

            result.append({
                "start_sec": scene["start"],
                "end_sec": scene["end"],
                "description": description,
                "actions": unique_actions,
                "objects": unique_objects,
                "mood": dominant_mood
            })

        logger.info(f"Сгруппировано в {len(result)} сцен")
        return result

    def get_video_summary(self, scenes: List[dict]) -> str:
        """
        Создаёт общее текстовое описание видео на основе всех сцен.
        """
        all_actions = []
        all_objects = []
        all_moods = []

        for scene in scenes:
            all_actions.extend(scene["actions"])
            all_objects.extend(scene["objects"])
            all_moods.append(scene["mood"])

        top_actions = list(set(all_actions))[:5]
        top_objects = list(set(all_objects))[:5]
        dominant_mood = max(set(all_moods), key=all_moods.count) if all_moods else "neutral"

        summary = f"Video shows {', '.join(top_actions[:3])}. "
        if top_objects:
            summary += f"Contains: {', '.join(top_objects[:3])}. "
        summary += f"Overall mood: {dominant_mood}."

        return summary

    def match_with_query(self, scenes: List[dict], query_criteria: List[str]) -> List[dict]:
        """
        Сравнивает сцены с запросом пользователя.
        Возвращает только релевантные сцены с оценкой соответствия.
        """
        matched = []

        for scene in scenes:
            scene_text = scene["description"].lower()

            # Считаем сколько критериев совпало
            total_score = 0
            matched_criteria = []

            for criteria in query_criteria:
                criteria_lower = criteria.lower()

                # Проверяем слова из критерия в описании сцены
                criteria_words = criteria_lower.split()
                matches = 0

                for word in criteria_words:
                    if word in scene_text:
                        matches += 1
                    # Проверяем в действиях и объектах
                    for action in scene["actions"]:
                        if word in action.lower():
                            matches += 1
                            break
                    for obj in scene["objects"]:
                        if word in obj.lower():
                            matches += 1
                            break

                if matches > 0:
                    score = matches / len(criteria_words)
                    total_score += score
                    matched_criteria.append(criteria)

            if total_score > 0:
                scene["relevance_score"] = total_score / len(query_criteria)
                scene["matched_criteria"] = matched_criteria
                matched.append(scene)

        matched.sort(key=lambda s: s["relevance_score"], reverse=True)

        logger.info(f"Найдено {len(matched)} релевантных сцен из {len(scenes)}")
        return matched

    def analyze(
        self,
        video_path: str,
        user_query_criteria: List[str],
        frame_interval: float = 1.0,
        min_relevance: float = 0.2
    ) -> dict:
        """
        ГЛАВНЫЙ МЕТОД — полный умный анализ.

        Args:
            video_path: путь к видео
            user_query_criteria: что ищет пользователь (из промпта)
            frame_interval: интервал извлечения кадров
            min_relevance: минимальная релевантность для включения

        Returns:
            {
                "video_summary": "общее описание видео",
                "video_topic": "тема",
                "scenes": [...],
                "relevant_scenes": [...],
                "not_found": [...]  # критерии, которых нет в видео
            }
        """
        # Шаг 1: Извлекаем кадры
        frames = self.extract_keyframes(video_path, frame_interval)

        # Шаг 2: Описываем каждый кадр
        logger.info("Описываю кадры...")
        frame_descriptions = []
        for i, frame_path in enumerate(frames):
            desc = self.describe_frame(frame_path)
            frame_descriptions.append(desc)
            if i % 10 == 0:
                logger.info(f"  Прогресс: {i+1}/{len(frames)}")

        # Шаг 3: Группируем в сцены
        logger.info("Группирую в сцены...")
        scenes = self.group_into_scenes(frame_descriptions, frame_interval)

        # Шаг 4: Общее описание видео
        video_summary = self.get_video_summary(scenes)
        video_topic = self._guess_topic(scenes)

        logger.info(f"Тема видео: {video_topic}")
        logger.info(f"Описание: {video_summary}")

        # Шаг 5: Сравниваем с запросом
        logger.info("Сравниваю с запросом...")
        relevant = self.match_with_query(scenes, user_query_criteria)

        # Определяем что НЕ найдено
        found_criteria = set()
        for scene in relevant:
            for crit in scene.get("matched_criteria", []):
                found_criteria.add(crit)

        not_found = [c for c in user_query_criteria if c not in found_criteria]

        # Фильтруем по минимальной релевантности
        relevant = [s for s in relevant if s["relevance_score"] >= min_relevance]

        return {
            "video_summary": video_summary,
            "video_topic": video_topic,
            "total_scenes": len(scenes),
            "all_scenes": scenes,
            "relevant_scenes": relevant,
            "not_found": not_found,
            "query_criteria": user_query_criteria
        }

    def _guess_topic(self, scenes: List[dict]) -> str:
        """Угадывает общую тему видео"""
        all_text = " ".join([s["description"] for s in scenes])

        topics = {
            "football match": ["football", "goal", "scoring", "stadium"],
            "birthday party": ["cake", "gift", "celebrating", "candles"],
            "pet video": ["dog", "cat", "pet", "animal", "trick"],
            "travel vlog": ["beach", "forest", "city", "outdoor"],
            "cooking video": ["kitchen", "food", "cooking", "eating"],
            "sports event": ["playing", "running", "ball", "game"],
            "family gathering": ["people", "celebrating", "talking", "indoor"]
        }

        best_topic = "general video"
        best_score = 0

        for topic, keywords in topics.items():
            score = sum(1 for kw in keywords if kw in all_text.lower())
            if score > best_score:
                best_score = score
                best_topic = topic

        return best_topic


# ---------- ТЕСТ ----------

if __name__ == "__main__":
    test_video = "test_video.mp4"

    if not os.path.exists(test_video):
        print(f"Файл {test_video} не найден!")
        exit(1)

    detector = SmartSceneDetector()

    # Тестовый запрос (можно менять)
    query = [
        "dog doing tricks",
        "people celebrating goal",
        "funny moments",
        "animals playing"
    ]

    result = detector.analyze(
        video_path=test_video,
        user_query_criteria=query,
        frame_interval=1.0,
        min_relevance=0.2
    )

    print("\n" + "="*60)
    print("🎬 РЕЗУЛЬТАТ АНАЛИЗА ВИДЕО")
    print("="*60)

    print(f"\n📌 Тема видео: {result['video_topic']}")
    print(f"📝 Описание: {result['video_summary']}")
    print(f"🎞 Всего сцен: {result['total_scenes']}")

    print(f"\n🔍 Критерии поиска: {', '.join(query)}")

    if result["relevant_scenes"]:
        print(f"\n✅ НАЙДЕНЫ СЦЕНЫ ({len(result['relevant_scenes'])}):")
        for scene in result["relevant_scenes"]:
            print(f"\n   ⏱ {scene['start_sec']:.0f}с - {scene['end_sec']:.0f}с")
            print(f"   📋 {scene['description']}")
            print(f"   🎯 Релевантность: {scene['relevance_score']:.0%}")
            print(f"   🏷 Совпадения: {', '.join(scene.get('matched_criteria', []))}")
    else:
        print("\n❌ Ничего не найдено по запросу")

    if result["not_found"]:
        print(f"\n⚠️ НЕ НАЙДЕНО: {', '.join(result['not_found'])}")
        print("   (этих сцен нет в видео — рекомендуем уточнить запрос)")