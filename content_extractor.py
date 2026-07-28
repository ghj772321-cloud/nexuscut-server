"""
Content Extractor — извлекает речь (Whisper) и текст с экрана (OCR).
"""

import os
import json
import logging
import subprocess
import tempfile
from typing import List, Optional
from dataclasses import dataclass, asdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ContentExtractor")


@dataclass
class SpeechSegment:
    """Сегмент речи"""
    start: float
    end: float
    text: str
    language: str = "unknown"


@dataclass
class OnScreenText:
    """Текст на экране"""
    time_sec: float
    text: str
    confidence: float = 0.0
    position: str = "unknown"  # top/center/bottom


@dataclass
class ContentReport:
    """Полный отчёт о контенте"""
    speech_segments: List[SpeechSegment]
    full_transcript: str
    language: str
    onscreen_texts: List[OnScreenText]
    has_subtitles: bool  # вшитые субтитры


class ContentExtractor:
    """
    Извлекает речь и текст из видео.
    """

    def __init__(self, whisper_model: str = "tiny"):
        """
        Args:
            whisper_model: tiny/base/small/medium/large
                          tiny — быстро, large — точно
        """
        self.whisper_model = whisper_model
        self.whisper = None

    def _load_whisper(self):
        """Ленивая загрузка Whisper."""
        if self.whisper is None:
            logger.info(f"Загружаю faster-whisper ({self.whisper_model})...")
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel(
                self.whisper_model,
                device="cpu",
                compute_type="int8"
            )
            logger.info("Whisper готов")

    def extract_audio(self, video_path: str) -> str:
        """Извлекает аудиодорожку в WAV."""
        temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_audio.close()

        cmd = [
            "ffmpeg", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1",
            "-y", temp_audio.name
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return temp_audio.name

    def transcribe(self, video_path: str, language: str = None) -> ContentReport:
        """
        Распознаёт речь из видео.

        Args:
            video_path: путь к видео
            language: 'ru', 'de', 'en', None (авто)
        """
        self._load_whisper()

        audio_path = self.extract_audio(video_path)
        logger.info(f"Распознаю речь (язык: {language or 'авто'})...")

        segments_raw, info = self.whisper.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            word_timestamps=True
        )

        detected_lang = info.language
        logger.info(f"Определён язык: {detected_lang}")

        segments = []
        full_text_parts = []

        for seg in segments_raw:
            segments.append(SpeechSegment(
                start=round(seg.start, 2),
                end=round(seg.end, 2),
                text=seg.text.strip(),
                language=detected_lang
            ))
            full_text_parts.append(seg.text.strip())

        os.unlink(audio_path)

        full_transcript = " ".join(full_text_parts)
        logger.info(f"Распознано: {len(segments)} сегментов")
        logger.info(f"Текст: {full_transcript[:200]}...")

        # Проверяем вшитые субтитры
        has_subs = self._check_embedded_subtitles(video_path)

        return ContentReport(
            speech_segments=segments,
            full_transcript=full_transcript,
            language=detected_lang,
            onscreen_texts=[],  # OCR потом
            has_subtitles=has_subs
        )

    def _check_embedded_subtitles(self, video_path: str) -> bool:
        """Проверяет, есть ли вшитые субтитры."""
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_streams", video_path]
        result = subprocess.run(cmd, capture_output=True, text=True)

        try:
            data = json.loads(result.stdout)
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "subtitle":
                    logger.info("Найдены вшитые субтитры!")
                    return True
        except:
            pass

        return False

    def extract_subtitles(self, video_path: str) -> List[OnScreenText]:
        """Извлекает вшитые субтитры."""
        subs = []

        # Пробуем извлечь через ffmpeg
        temp_srt = tempfile.NamedTemporaryFile(suffix=".srt", delete=False)
        temp_srt.close()

        cmd = [
            "ffmpeg", "-i", video_path,
            "-map", "0:s:0",  # первый поток субтитров
            "-y", temp_srt.name
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode == 0 and os.path.getsize(temp_srt.name) > 0:
            # Парсим SRT
            with open(temp_srt.name, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            # Простой парсер SRT
            import re
            blocks = re.split(r'\n\n+', content.strip())

            for block in blocks:
                lines = block.strip().split('\n')
                if len(lines) >= 3:
                    time_match = re.match(r'(\d+:\d+:\d+[.,]\d+)\s*-->\s*(\d+:\d+:\d+[.,]\d+)', lines[1])
                    if time_match:
                        start_str = time_match.group(1).replace(',', '.')
                        text = ' '.join(lines[2:])

                        # Конвертируем HH:MM:SS.ms → секунды
                        parts = start_str.split(':')
                        time_sec = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])

                        subs.append(OnScreenText(
                            time_sec=round(time_sec, 2),
                            text=text,
                            confidence=1.0,
                            position="bottom"
                        ))

            logger.info(f"Извлечено субтитров: {len(subs)}")

        os.unlink(temp_srt.name)
        return subs

    def get_speech_at_time(self, report: ContentReport, time_sec: float) -> Optional[str]:
        """Возвращает речь в конкретный момент."""
        for seg in report.speech_segments:
            if seg.start <= time_sec <= seg.end:
                return seg.text
        return None

    def find_keywords(self, report: ContentReport, keywords: List[str]) -> List[SpeechSegment]:
        """Находит сегменты с ключевыми словами."""
        found = []
        for seg in report.speech_segments:
            text_lower = seg.text.lower()
            if any(kw.lower() in text_lower for kw in keywords):
                found.append(seg)
        return found

    def to_dict(self, report: ContentReport) -> dict:
        return {
            "language": report.language,
            "full_transcript": report.full_transcript,
            "segments_count": len(report.speech_segments),
            "segments": [asdict(s) for s in report.speech_segments[:10]],
            "has_subtitles": report.has_subtitles,
            "onscreen_text_count": len(report.onscreen_texts)
        }


# ---------- ТЕСТ ----------

if __name__ == "__main__":
    test_video = "test_video.mp4"

    if os.path.exists(test_video):
        extractor = ContentExtractor(whisper_model="tiny")

        # Распознаём речь
        print("🗣 РАСПОЗНАВАНИЕ РЕЧИ...")
        report = extractor.transcribe(test_video, language=None)

        print(f"\nЯзык: {report.language}")
        print(f"Сегментов: {len(report.speech_segments)}")
        print(f"Субтитры вшиты: {'Да' if report.has_subtitles else 'Нет'}")

        if report.speech_segments:
            print(f"\nТРАНСКРИПТ:")
            for seg in report.speech_segments[:10]:
                print(f"  [{seg.start:.1f}-{seg.end:.1f}с] {seg.text}")

        # Извлекаем субтитры если есть
        if report.has_subtitles:
            print(f"\n📝 ВШИТЫЕ СУБТИТРЫ:")
            subs = extractor.extract_subtitles(test_video)
            for sub in subs[:10]:
                print(f"  [{sub.time_sec:.1f}с] {sub.text}")
    else:
        print(f"Файл {test_video} не найден.")