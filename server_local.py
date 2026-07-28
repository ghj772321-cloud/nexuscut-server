"""
NexusCut API Server — ЛОКАЛЬНАЯ ВЕРСИЯ (полный анализ).
"""

import os
import json
import uuid
import logging
from pathlib import Path
from datetime import datetime



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NexusCut")



from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
PROJECTS_FILE = Path("projects.json")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

projects = {}
if PROJECTS_FILE.exists():
    with open(PROJECTS_FILE) as f:
        projects = json.load(f)

def save_projects():
    with open(PROJECTS_FILE, "w") as f:
        json.dump(projects, f, ensure_ascii=False, indent=2)


@app.route("/")
def home():
    return jsonify({"status": "ok", "service": "NexusCut AI (local)"})


@app.route("/upload", methods=["POST", "OPTIONS"])
def upload_video():
    if request.method == "OPTIONS":
        return jsonify({})

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file"}), 400

    project_id = str(uuid.uuid4())[:8]
    ext = file.filename.split(".")[-1] if "." in file.filename else "mp4"
    filename = f"{project_id}.{ext}"
    filepath = UPLOAD_DIR / filename
    file.save(str(filepath))

    projects[project_id] = {
        "id": project_id,
        "filename": file.filename,
        "filepath": str(filepath),
        "status": "uploaded",
        "created": datetime.now().isoformat(),
        "analysis": None,
    }
    save_projects()

    return jsonify({"project_id": project_id, "filename": file.filename})


@app.route("/analyze/<project_id>", methods=["POST", "OPTIONS"])
def analyze_video(project_id):
    if request.method == "OPTIONS":
        return jsonify({})

    if project_id not in projects:
        return jsonify({"error": "Not found"}), 404

    project = projects[project_id]
    prompt = request.form.get("prompt", "")
    project["status"] = "analyzing"
    project["prompt"] = prompt
    save_projects()

    video_path = project["filepath"]

    # Проверяем тип файла
    is_image = video_path.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp', '.heic'))

    try:
        if is_image:
            # Анализ фото (упрощённый)
            analysis_data = {
                "video_type": "image",
                "type_name": "📷 Фото",
                "duration": 5.0,  # фото показывается 5 секунд
                "language": "unknown",
                "transcript": "",
                "dominant_emotion": "neutral",
                "faces_total": 0,
                "privacy_risk": False,
                "events": [
                    {"start": 0, "end": 5, "peak": 2.5, "type": "photo", "description": "Фотография", "importance": 1.0}
                ],
                "scenarios": [
                    {"title": "🎞 Слайд-шоу", "description": "Сделать слайд-шоу из фото", "type": "slideshow", "duration": 5},
                    {"title": "🖼 С текстом", "description": "Добавить подпись к фото", "type": "captioned", "duration": 5},
                ],
                "structure": None,
            }
        else:
            from universal_analyzer import UniversalAnalyzer

            logger.info(f"Запускаю полный анализ: {video_path}")
            analyzer = UniversalAnalyzer()
            report = analyzer.analyze(video_path)

            type_names = {
                "sport_goal": "⚽ Спорт/Голы",
                "event_cake": "🎂 Праздник/Торт",
                "pet_moment": "🐱 Животные",
                "conversation": "💬 Разговор",
                "dance_music": "💃 Танцы/Музыка",
                "travel_view": "🏞 Природа/Путешествие",
                "gaming_clip": "🎮 Игры",
                "random_life": "🎬 Обычное видео",
            }

            analysis_data = {
                "video_type": report.video_type,
                "type_name": type_names.get(report.video_type, report.video_type),
                "type_confidence": round(report.type_confidence, 2),
                "duration": report.duration,
                "language": report.language,
                "transcript": report.transcript[:500],
                "dominant_emotion": report.dominant_emotion,
                "faces_total": report.faces_total,
                "privacy_risk": report.has_privacy_risk,
                "events": [
                    {
                        "start": round(e.start_sec, 1),
                        "end": round(e.end_sec, 1),
                        "peak": round(e.peak_sec, 1),
                        "type": e.event_type,
                        "description": e.description,
                        "importance": round(e.importance, 2),
                    }
                    for e in report.events
                ],
                "scenarios": [
                    {
                        "title": s.get("title", ""),
                        "description": s.get("description", ""),
                        "type": s.get("type", ""),
                        "duration": s.get("duration", 0),
                    }
                    for s in report.suggested_scenarios
                ],
                "structure": {
                    "intro_end": report.structure.intro_end if report.structure else 0,
                    "climax": report.structure.climax_start if report.structure else 0,
                    "outro_start": report.structure.outro_start if report.structure else 0,
                } if report.structure else None,
            }

        project["analysis"] = analysis_data
        project["status"] = "analyzed"
        save_projects()

        logger.info(f"✅ Анализ завершён: {analysis_data.get('video_type')}")
        return jsonify({"status": "done", "analysis": analysis_data})

    except Exception as e:
        logger.error(f"Ошибка анализа: {e}")
        import traceback
        logger.error(traceback.format_exc())
        project["status"] = "error"
        save_projects()
        return jsonify({"error": str(e)[:300]}), 500


@app.route("/projects", methods=["GET", "OPTIONS"])
def get_projects():
    if request.method == "OPTIONS":
        return jsonify({})

    result = []
    for pid, p in projects.items():
        result.append({
            "id": pid,
            "filename": p["filename"],
            "status": p["status"],
            "created": p["created"],
            "analysis": p.get("analysis"),
        })
    return jsonify({"projects": sorted(result, key=lambda x: x["created"], reverse=True)})


@app.route("/projects/<project_id>", methods=["DELETE", "OPTIONS"])
def delete_project(project_id):
    if request.method == "OPTIONS":
        return jsonify({})

    if project_id in projects:
        p = projects[project_id]
        if os.path.exists(p["filepath"]):
            os.remove(p["filepath"])
        del projects[project_id]
        save_projects()
        return jsonify({"status": "deleted"})
    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)