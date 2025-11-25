from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import yt_dlp
import subprocess
import uuid
import os
import shutil
import re
import math
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="YouTube Audio Downloader API", version="2.0")

# Add CORS middleware for Kotlin/Android apps
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your Android app's domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = "downloads"
MAX_FILE_AGE_HOURS = 2  # Auto-cleanup files older than 2 hours
os.makedirs(OUTPUT_DIR, exist_ok=True)


class DownloadRequest(BaseModel):
    url: str


class DownloadResponse(BaseModel):
    status: str
    job_id: str
    message: str


def sanitize_filename(name: str):
    """Remove invalid filename characters and limit length"""
    name = re.sub(r'[<>:"/\\|?*]', '_', name.strip())
    return name[:150]


async def run_subprocess_async(cmd: list, desc: str = "command"):
    """Run subprocess asynchronously without blocking the event loop"""
    logger.info(f"Running: {desc}")
    
    # Run subprocess in thread pool to avoid blocking
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE
    )
    
    stdout, stderr = await process.communicate()
    
    if process.returncode != 0:
        logger.error(f"{desc} failed: {stderr.decode()[-500:]}")
        raise Exception(f"{desc} failed")
    
    return stdout, stderr


def get_image_size(image_path):
    """Return (width, height) of image using ffprobe"""
    try:
        proc = subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', image_path
        ], capture_output=True, text=True, timeout=10)
        out = proc.stdout.strip()
        if not out:
            return None
        parts = out.split('x')
        if len(parts) != 2:
            return None
        return int(parts[0]), int(parts[1])
    except Exception as e:
        logger.warning(f"Failed to get image size: {e}")
        return None


async def crop_center_thumbnail(orig_thumb, temp_dir):
    """Crop thumbnail to 720x720 from center"""
    if not orig_thumb or not os.path.exists(orig_thumb):
        return None

    cropped = os.path.join(temp_dir, "cover_720x720.jpg")
    size = get_image_size(orig_thumb)
    
    if not size:
        vf = "crop=720:720:(iw-720)/2:(ih-720)/2"
    else:
        w, h = size
        if w < 720 or h < 720:
            scale_factor = 720 / min(w, h)
            new_w = max(720, int(math.ceil(w * scale_factor)))
            new_h = max(720, int(math.ceil(h * scale_factor)))
            vf = f"scale={new_w}:{new_h},crop=720:720:({new_w}-720)/2:({new_h}-720)/2"
        else:
            vf = "crop=720:720:(iw-720)/2:(ih-720)/2"

    cmd = ['ffmpeg', '-y', '-i', orig_thumb, '-vf', vf, '-q:v', '2', cropped]

    try:
        await run_subprocess_async(cmd, "Crop thumbnail")
        if os.path.exists(cropped):
            logger.info(f"Cropped thumbnail to 720x720")
            return cropped
    except Exception as e:
        logger.warning(f"Crop failed: {e}")
    
    return None


async def download_audio_async(url: str, job_id: str) -> str:
    """Download YouTube audio asynchronously"""
    
    temp_dir = os.path.join(OUTPUT_DIR, f"temp_{job_id}")
    os.makedirs(temp_dir, exist_ok=True)

    try:
        logger.info(f"[{job_id}] Starting download for: {url}")
        
        # Step 1: Extract metadata (blocking operation, run in thread pool)
        loop = asyncio.get_event_loop()
        info = await loop.run_in_executor(
            None,
            lambda: yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}).extract_info(url, download=False)
        )
        
        title = info.get("title", "Unknown")
        uploader = info.get("uploader", "Unknown")
        album = info.get("album") or "YouTube Audio"

        logger.info(f"[{job_id}] Title: {title}")
        
        base = sanitize_filename(f"{uploader} - {title}")
        
        # Step 2: Download audio + thumbnail (blocking, run in thread pool)
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": os.path.join(temp_dir, "%(title)s.%(ext)s"),
            "writethumbnail": True,
            "quiet": False
        }
        
        await loop.run_in_executor(
            None,
            lambda: yt_dlp.YoutubeDL(ydl_opts).download([url])
        )

        # Step 3: Find downloaded files
        audio_file = None
        thumb_file = None
        
        for file in Path(temp_dir).iterdir():
            if file.suffix in ['.webm', '.m4a', '.opus', '.mp3']:
                audio_file = str(file)
            elif file.suffix in ['.webp', '.jpg', '.png']:
                thumb_file = str(file)

        if not audio_file:
            raise Exception("No audio file downloaded")

        # Step 4: Crop thumbnail
        cover_file = None
        if thumb_file:
            cover_file = await crop_center_thumbnail(thumb_file, temp_dir)

        # Step 5: Convert to M4A
        final_path = os.path.join(OUTPUT_DIR, f"{base}_{job_id[:8]}.m4a")
        
        cmd = ["ffmpeg", "-y", "-i", audio_file]

        if cover_file and os.path.exists(cover_file):
            logger.info(f"[{job_id}] Embedding cover art")
            cmd += [
                "-i", cover_file,
                "-map", "0:a", "-map", "1",
                "-c:v", "mjpeg",
                "-disposition:v", "attached_pic"
            ]
        else:
            cmd += ["-map", "0:a"]

        cmd += [
            "-c:a", "aac", "-b:a", "192k",
            "-metadata", f"title={title}",
            "-metadata", f"artist={uploader}",
            "-metadata", f"album={album}",
            "-map_metadata", "-1",
            final_path
        ]

        await run_subprocess_async(cmd, "FFmpeg conversion")

        if not os.path.exists(final_path) or os.path.getsize(final_path) < 1024:
            raise Exception("Output file invalid")

        file_size = os.path.getsize(final_path) / (1024*1024)
        logger.info(f"[{job_id}] SUCCESS! {final_path} ({file_size:.2f} MB)")

        return final_path

    except Exception as e:
        logger.error(f"[{job_id}] Failed: {str(e)}")
        raise

    finally:
        # Cleanup temp folder
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as e:
                logger.warning(f"Cleanup failed: {e}")


async def cleanup_old_files():
    """Remove files older than MAX_FILE_AGE_HOURS"""
    try:
        cutoff = datetime.now() - timedelta(hours=MAX_FILE_AGE_HOURS)
        count = 0
        
        for file in Path(OUTPUT_DIR).glob("*.m4a"):
            if datetime.fromtimestamp(file.stat().st_mtime) < cutoff:
                file.unlink()
                count += 1
                logger.info(f"Deleted old file: {file.name}")
        
        if count > 0:
            logger.info(f"Cleaned up {count} old files")
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")


@app.on_event("startup")
async def startup_event():
    """Run cleanup on startup"""
    await cleanup_old_files()


@app.get("/")
async def root():
    return {
        "message": "YouTube Audio Downloader API - Production Ready",
        "version": "2.0",
        "features": [
            "Async/concurrent request handling",
            "720x720 cropped cover art",
            "Auto-cleanup old files",
            "Background task processing"
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/download", response_model=DownloadResponse)
async def start_download(req: DownloadRequest, background_tasks: BackgroundTasks):
    """
    Start async download. Returns immediately with job_id.
    Use /status/{job_id} to check progress.
    """
    job_id = uuid.uuid4().hex[:12]
    
    try:
        # Start download in background
        background_tasks.add_task(download_audio_async, req.url, job_id)
        
        # Trigger cleanup in background
        background_tasks.add_task(cleanup_old_files)
        
        return DownloadResponse(
            status="processing",
            job_id=job_id,
            message="Download started. Check /status/{job_id} for progress."
        )
    except Exception as e:
        logger.error(f"Failed to start download: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/download-sync")
async def download_sync(req: DownloadRequest):
    """
    Synchronous download - waits for completion.
    Use this if you want immediate file download.
    """
    job_id = uuid.uuid4().hex[:12]
    
    try:
        output_file = await download_audio_async(req.url, job_id)
        
        # Return file directly
        return FileResponse(
            output_file,
            media_type="audio/m4a",
            filename=os.path.basename(output_file)
        )
    except Exception as e:
        logger.error(f"Download failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files")
async def list_files():
    """List all available files"""
    files = []
    for file in Path(OUTPUT_DIR).glob("*.m4a"):
        stat = file.stat()
        files.append({
            "name": file.name,
            "size_mb": round(stat.st_size / (1024*1024), 2),
            "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "path": str(file)
        })
    
    # Trigger cleanup
    await cleanup_old_files()
    
    return {"count": len(files), "files": files}


@app.get("/file/{filename}")
async def download_file(filename: str):
    """Download a specific file by filename"""
    file_path = os.path.join(OUTPUT_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    if not file_path.startswith(OUTPUT_DIR):
        raise HTTPException(status_code=403, detail="Access denied")
    
    return FileResponse(
        file_path,
        media_type="audio/m4a",
        filename=filename
    )