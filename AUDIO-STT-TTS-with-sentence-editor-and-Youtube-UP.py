import os
import io
import json
import subprocess
import time
import tempfile
import uuid
import re
from pathlib import Path
from typing import Dict, List, Any, Generator
import logging
import requests
import threading
import torch
import soundfile as sf
import yt_dlp as youtube_dl
from transformers.pipelines.audio_utils import ffmpeg_read
import numpy as np
from flask import Flask, request, jsonify, send_file, render_template_string
from flask_cors import CORS
from kokoro import KPipeline

try:
    import whisper
    STT_BACKEND = 'whisper'
except ImportError:
    try:
        import speech_recognition as sr
        STT_BACKEND = 'speech_recognition'
    except ImportError:
        STT_BACKEND = None

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
CORS(app)

# Global variables
pipelines: Dict[str, KPipeline] = {}
stt_model = None
temp_dir = None
tasks: Dict[str, Dict] = {}

# Constants
CHUNK_DURATION = 60  # 1 minute chunks
YT_LENGTH_LIMIT_S = 3600  # 1 hour limit
FILE_LIMIT_MB = 1000

VOICE_MAPPING = {
    'af_heart': 'af_heart', 'af_alloy': 'af_alloy', 'af_bella': 'af_bella',
    'am_adam': 'am_adam', 'am_echo': 'am_echo', 'am_michael': 'am_michael'
}

def init_models():
    """Initialize TTS and STT models"""
    global stt_model, temp_dir
    
    # Create temp directory
    temp_dir = tempfile.mkdtemp()
    
    # Initialize STT model based on available backend
    if STT_BACKEND == 'whisper':
        try:
            stt_model = whisper.load_model("medium")
            app.logger.info("Whisper STT model loaded successfully")
        except Exception as e:
            app.logger.error(f"Failed to load Whisper model: {e}")
            stt_model = None
    elif STT_BACKEND == 'speech_recognition':
        stt_model = sr.Recognizer()
        app.logger.info("Speech Recognition STT initialized")
    else:
        app.logger.warning("No STT backend available")
        stt_model = None
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    app.logger.info(f"Using device: {device}")

def get_pipeline(lang_code: str = 'a') -> KPipeline:
    """Get or create TTS pipeline"""
    if lang_code not in pipelines:
        pipelines[lang_code] = KPipeline(lang_code=lang_code)
    return pipelines[lang_code]

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences based on punctuation (.!?)."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def get_audio_duration(file_path: str) -> float:
    """Get audio duration using ffprobe"""
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', file_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        return float(data['format']['duration'])
    except Exception as e:
        app.logger.error(f"Error getting duration: {e}")
        return 0.0

def extract_audio_chunk(input_path: str, start_time: float, duration: float = CHUNK_DURATION) -> str:
    """Extract audio chunk using ffmpeg and return temp file path"""
    chunk_filename = f"chunk_{int(start_time)}_{uuid.uuid4().hex}.wav"
    chunk_path = os.path.join(temp_dir, chunk_filename)
    
    cmd = [
        'ffmpeg', '-i', input_path,
        '-ss', str(start_time),
        '-t', str(duration),
        '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le',
        chunk_path, '-y'
    ]
    
    subprocess.run(cmd, capture_output=True, check=True)
    return chunk_path

def generate_sentence_audio(sentence: str, voice: str = 'af_heart', speed: float = 1.0) -> np.ndarray:
    """Generate audio for a complete sentence"""
    pipeline = get_pipeline()
    
    with torch.no_grad():
        audio_segments = []
        for _, _, audio_tensor in pipeline(sentence, voice=voice, speed=speed):
            if hasattr(audio_tensor, 'cpu'):
                audio_tensor = audio_tensor.cpu()
            audio_segments.append(audio_tensor.numpy())
        
        if audio_segments:
            return np.concatenate(audio_segments, axis=-1) if len(audio_segments) > 1 else audio_segments[0]
    return np.array([])

def transcribe_audio_with_sentences(audio_path: str) -> List[Dict]:
    """Transcribe audio and return sentence-level data"""
    if not stt_model:
        return []
    
    try:
        if STT_BACKEND == 'whisper':
            result = stt_model.transcribe(audio_path)
            
            sentences_with_timestamps = []
            if 'segments' in result:
                for i, segment in enumerate(result['segments']):
                    sentences_with_timestamps.append({
                        'sentence': segment['text'].strip(),
                        'start_time': segment['start'],
                        'end_time': segment['end'],
                        'confidence': 1.0
                    })
            else:
                # Fallback: split by sentences
                sentences = split_into_sentences(result.get('text', ''))
                duration_per_sentence = 3.0  # Estimate 3s per sentence
                for i, sentence in enumerate(sentences):
                    sentences_with_timestamps.append({
                        'sentence': sentence,
                        'start_time': i * duration_per_sentence,
                        'end_time': (i + 1) * duration_per_sentence,
                        'confidence': 1.0
                    })
            
            return sentences_with_timestamps
            
        elif STT_BACKEND == 'speech_recognition':
            with sr.AudioFile(audio_path) as source:
                audio = stt_model.record(source)
                text = stt_model.recognize_google(audio)
                
                sentences = split_into_sentences(text)
                sentences_with_timestamps = []
                duration_per_sentence = 3.0
                for i, sentence in enumerate(sentences):
                    sentences_with_timestamps.append({
                        'sentence': sentence,
                        'start_time': i * duration_per_sentence,
                        'end_time': (i + 1) * duration_per_sentence,
                        'confidence': 1.0
                    })
                
                return sentences_with_timestamps
        
        return []
    except Exception as e:
        app.logger.error(f"Transcription error: {e}")
        return []

def process_audio_chunks(file_path: str) -> Generator[Dict[str, Any], None, None]:
    """Process audio file in chunks and yield results one by one"""
    total_duration = get_audio_duration(file_path)
    if total_duration <= 0:
        return
    
    current_time = 0.0
    chunk_index = 0
    
    while current_time < total_duration:
        try:
            # Calculate chunk duration (last chunk might be shorter)
            remaining_time = total_duration - current_time
            chunk_duration = min(CHUNK_DURATION, remaining_time)
            
            app.logger.info(f"Processing chunk {chunk_index + 1}: {current_time:.1f}s - {current_time + chunk_duration:.1f}s")
            
            # Extract audio chunk
            chunk_path = extract_audio_chunk(file_path, current_time, chunk_duration)
            
            # Transcribe chunk
            chunk_sentences = transcribe_audio_with_sentences(chunk_path)
            
            # Adjust timestamps to global time
            for sentence in chunk_sentences:
                sentence['start_time'] += current_time
                sentence['end_time'] += current_time
                sentence['chunk_index'] = chunk_index
            
            # Clean up chunk file immediately
            try:
                os.remove(chunk_path)
            except:
                pass
            
            # Yield results
            yield {
                'chunk_index': chunk_index,
                'start_time': current_time,
                'end_time': current_time + chunk_duration,
                'duration': chunk_duration,
                'sentences': chunk_sentences,
                'progress': min(100, ((current_time + chunk_duration) / total_duration) * 100)
            }
            
            current_time += chunk_duration
            chunk_index += 1
            
        except Exception as e:
            app.logger.error(f"Error processing chunk {chunk_index}: {e}")
            # Skip this chunk and continue
            current_time += CHUNK_DURATION
            chunk_index += 1

def download_youtube_chunk(yt_url: str) -> str:
    """Download YouTube video and return local file path"""
    video_filename = f"yt_video_{uuid.uuid4().hex}.%(ext)s"
    video_path = os.path.join(temp_dir, video_filename)
    
    ydl_opts = {
        "outtmpl": video_path,
        "format": "worstaudio[ext=m4a]/worstaudio/worst"
    }
    
    with youtube_dl.YoutubeDL(ydl_opts) as ydl:
        ydl.download([yt_url])
    
    # Find the actual downloaded file
    for file in os.listdir(temp_dir):
        if file.startswith(f"yt_video_{video_filename.split('_')[2].split('.')[0]}"):
            return os.path.join(temp_dir, file)
    
    raise Exception("Downloaded file not found")

def download_yt_audio(yt_url: str, filepath: str) -> Dict[str, Any]:
    """Download YouTube audio and return info"""
    info_loader = youtube_dl.YoutubeDL()
    
    try:
        info = info_loader.extract_info(yt_url, download=False)
    except youtube_dl.utils.DownloadError as err:
        raise Exception(f"YouTube download error: {str(err)}")
    
    # Check duration
    file_length = info.get("duration_string", "0:00")
    file_h_m_s = file_length.split(":")
    file_h_m_s = [int(sub_length) for sub_length in file_h_m_s]
    
    if len(file_h_m_s) == 1:
        file_h_m_s.insert(0, 0)
    if len(file_h_m_s) == 2:
        file_h_m_s.insert(0, 0)
    file_length_s = file_h_m_s[0] * 3600 + file_h_m_s[1] * 60 + file_h_m_s[2]
    
    if file_length_s > YT_LENGTH_LIMIT_S:
        raise Exception(f"YouTube video too long: {file_length_s}s (max: {YT_LENGTH_LIMIT_S}s)")
    
    # Download options
    ydl_opts = {
        "outtmpl": filepath,
        "format": "worstvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"
    }
    
    with youtube_dl.YoutubeDL(ydl_opts) as ydl:
        try:
            ydl.download([yt_url])
        except youtube_dl.utils.ExtractorError as err:
            raise Exception(f"YouTube extraction error: {str(err)}")
    
    return {
        "title": info.get("title", "Unknown"),
        "duration": file_length_s,
        "duration_string": file_length
    }

def transcribe_youtube_audio(yt_url: str) -> tuple[List[Dict], Dict[str, Any]]:
    """Transcribe YouTube video and return sentence-level data"""
    if not stt_model:
        raise Exception("STT model not available")
    
    try:
        # Create temporary file
        temp_video_path = os.path.join(temp_dir, f"yt_video_{uuid.uuid4().hex}.mp4")
        
        # Download YouTube audio
        video_info = download_yt_audio(yt_url, temp_video_path)
        app.logger.info(f"Downloaded YouTube video: {video_info['title']}")
        
        # Convert to audio format for transcription
        temp_audio_path = os.path.join(temp_dir, f"yt_audio_{uuid.uuid4().hex}.wav")
        
        # Extract audio using ffmpeg
        subprocess.run([
            'ffmpeg', '-i', temp_video_path, '-ar', '16000', 
            '-ac', '1', '-c:a', 'pcm_s16le', temp_audio_path, '-y'
        ], check=True, capture_output=True)
        
        # Transcribe the audio
        sentences_with_timestamps = transcribe_audio_with_sentences(temp_audio_path)
        
        # Clean up temp files
        try:
            os.remove(temp_video_path)
            os.remove(temp_audio_path)
        except:
            pass
        
        return sentences_with_timestamps, video_info
        
    except Exception as e:
        app.logger.error(f"YouTube transcription error: {e}")
        raise

def combine_sentence_audios(sentence_audios: List[np.ndarray], sample_rate: int = 22050) -> np.ndarray:
    """Combine multiple sentence audio arrays with pauses"""
    if not sentence_audios:
        return np.array([])
    
    # Add pause between sentences (300ms)
    pause_samples = int(0.3 * sample_rate)
    pause = np.zeros(pause_samples)
    
    combined = []
    for i, audio in enumerate(sentence_audios):
        if len(audio) > 0:
            combined.append(audio)
            if i < len(sentence_audios) - 1:  # Don't add pause after last sentence
                combined.append(pause)
    
    return np.concatenate(combined) if combined else np.array([])

# Flask Routes
@app.route('/transcribe_chunked', methods=['POST'])
def transcribe_chunked():
    """Start chunked transcription process"""
    try:
        if 'file' in request.files:
            # File upload
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected'})
            
            # Save uploaded file
            filename = f"upload_{uuid.uuid4().hex}_{file.filename}"
            file_path = os.path.join(temp_dir, filename)
            file.save(file_path)
            source_type = 'file'
            
        elif request.json and 'youtube_url' in request.json:
            # YouTube URL
            yt_url = request.json['youtube_url'].strip()
            if not yt_url:
                return jsonify({'success': False, 'error': 'No YouTube URL provided'})
            
            # Download YouTube video
            file_path = download_youtube_chunk(yt_url)
            source_type = 'youtube'
            
        else:
            return jsonify({'success': False, 'error': 'No file or YouTube URL provided'})
        
        # Get total duration
        total_duration = get_audio_duration(file_path)
        
        # Create task ID for tracking
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            'status': 'processing',
            'file_path': file_path,
            'total_duration': total_duration,
            'source_type': source_type,
            'chunks_processed': 0,
            'total_chunks': int(total_duration / CHUNK_DURATION) + 1,
            'sentences': [],
            'created_at': time.time()
        }
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'total_duration': total_duration,
            'estimated_chunks': tasks[task_id]['total_chunks']
        })
        
    except Exception as e:
        app.logger.error(f"Chunked transcription error: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_chunk/<task_id>')
def get_next_chunk(task_id):
    """Get next processed chunk"""
    if task_id not in tasks:
        return jsonify({'success': False, 'error': 'Task not found'})
    
    task = tasks[task_id]
    
    try:
        # Process next chunk
        if task['status'] == 'processing':
            file_path = task['file_path']
            chunks_processed = task['chunks_processed']
            
            # Check if we've processed all chunks
            current_time = chunks_processed * CHUNK_DURATION
            if current_time >= task['total_duration']:
                task['status'] = 'completed'
                # Clean up file
                try:
                    os.remove(file_path)
                except:
                    pass
                return jsonify({
                    'success': True,
                    'completed': True,
                    'total_sentences': len(task['sentences'])
                })
            
            # Process next chunk
            chunk_duration = min(CHUNK_DURATION, task['total_duration'] - current_time)
            chunk_path = extract_audio_chunk(file_path, current_time, chunk_duration)
            
            # Transcribe chunk
            chunk_sentences = transcribe_audio_with_sentences(chunk_path)
            
            # Adjust timestamps
            for sentence in chunk_sentences:
                sentence['start_time'] += current_time
                sentence['end_time'] += current_time
                sentence['chunk_index'] = chunks_processed
            
            # Add to task results
            task['sentences'].extend(chunk_sentences)
            task['chunks_processed'] += 1
            
            # Clean up chunk file
            try:
                os.remove(chunk_path)
            except:
                pass
            
            progress = (task['chunks_processed'] / task['total_chunks']) * 100
            
            return jsonify({
                'success': True,
                'completed': False,
                'chunk_index': chunks_processed,
                'sentences': chunk_sentences,
                'progress': progress,
                'total_sentences_so_far': len(task['sentences'])
            })
        
        else:
            return jsonify({'success': False, 'error': f'Task status: {task["status"]}'})
            
    except Exception as e:
        app.logger.error(f"Chunk processing error: {e}")
        task['status'] = 'error'
        return jsonify({'success': False, 'error': str(e)})

@app.route('/transcribe_youtube', methods=['POST'])
def transcribe_youtube():
    """Transcribe YouTube video"""
    try:
        data = request.get_json()
        yt_url = data.get('youtube_url', '').strip()
        
        if not yt_url:
            return jsonify({'success': False, 'error': 'No YouTube URL provided'})
        
        # Validate YouTube URL
        if not ('youtube.com/watch' in yt_url or 'youtu.be/' in yt_url):
            return jsonify({'success': False, 'error': 'Invalid YouTube URL'})
        
        app.logger.info(f"Transcribing YouTube video: {yt_url}")
        
        # Transcribe YouTube video
        sentences_with_timestamps, video_info = transcribe_youtube_audio(yt_url)
        
        # Combine sentences into full text
        full_text = ' '.join([s['sentence'] for s in sentences_with_timestamps])
        
        return jsonify({
            'success': True,
            'text': full_text,
            'sentences': sentences_with_timestamps,
            'video_info': video_info,
            'duration': video_info.get('duration', 0)
        })
        
    except Exception as e:
        app.logger.error(f"YouTube transcription error: {e}")
        return jsonify({'success': False, 'error': str(e)})

# JavaScript constants for chunked processing
CHUNKED_JS = """
        let currentChunkedTask = null;
        
        async function startChunkedTranscription(isYoutube = false) {
            let requestData;
            
            if (isYoutube) {
                const ytUrl = document.getElementById('youtubeUrl').value.trim();
                if (!ytUrl) return alert('Please enter a YouTube URL');
                requestData = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ youtube_url: ytUrl }) };
            } else {
                const fileInput = document.getElementById('fileUpload');
                if (!fileInput.files[0]) return alert('Please select a file');
                const formData = new FormData();
                formData.append('file', fileInput.files[0]);
                requestData = { method: 'POST', body: formData };
            }
            
            updateStatus('Starting chunked transcription...');
            
            try {
                const response = await fetch('/transcribe_chunked', requestData);
                const result = await response.json();
                
                if (result.success) {
                    currentChunkedTask = result.task_id;
                    updateStatus(`Processing ${result.estimated_chunks} chunks (${result.total_duration.toFixed(1)}s total)...`);
                    currentSentences = []; // Clear existing sentences
                    renderSentenceEditor(); // Use your existing function name
                    await processChunksSequentially(result.task_id);
                } else {
                    updateStatus('Failed to start transcription: ' + result.error);
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }
        
                async function processChunksSequentially(taskId) {
            let accumulatedFullText = '';
            let allSentences = [];
            let chunkIndex = 0;
            const maxChunks = 100; // Safety limit
            
            while (chunkIndex < maxChunks) {
                try {
                    const response = await fetch(`/progress/${taskId}`);
                    const result = await response.json();
                    
                    if (result.completed) {
                        DOM.status.textContent = `Transcription completed! Total sentences: ${result.total_sentences}`;
                        DOM.textInput.value = accumulatedFullText;
                        currentSentences = allSentences;
                        
                        // Cache the transcription
                        cacheTranscription(accumulatedFullText, allSentences, 'chunked', 'Large File');
                        
                        displaySentenceEditor();
                        // Show transcription complete workflow
                        showTranscriptionComplete();
                        break;
                    }
                    
                    // Get the current chunk data
                    const chunkResponse = await fetch(`/get_chunk/${taskId}/${chunkIndex}`);
                    const chunkResult = await chunkResponse.json();
                    
                    if (chunkResult.chunk && chunkResult.chunk.text) {
                        accumulatedFullText += (chunkIndex > 0 ? '\n\n' : '') + chunkResult.chunk.text;
                        allSentences.push(...(chunkResult.chunk.sentences || []));
                        DOM.textInput.value = accumulatedFullText;
                        
                        // Update sentence editor with current sentences
                        currentSentences = allSentences;
                        displaySentenceEditor();
                    }
                    
                    DOM.progressBar.style.width = result.progress + '%';
                    DOM.status.textContent = `Processing chunk ${result.chunk_index + 1}... (${result.progress.toFixed(1)}% complete, ${result.total_sentences_so_far} sentences)`;
                    
                    if (result.completed) {
                        DOM.status.textContent = `Transcription completed! Total sentences: ${result.total_sentences}`;
                        DOM.textInput.value = accumulatedFullText;
                        currentSentences = allSentences;
                        
                        // Cache the transcription
                        cacheTranscription(accumulatedFullText, allSentences, 'chunked', 'Large File');
                        
                        displaySentenceEditor();
                        // Show transcription complete workflow
                        showTranscriptionComplete();
                        break;
                    }
                    
                    chunkIndex++;
                    await new Promise(resolve => setTimeout(resolve, 1000)); // Wait 1 second before next chunk
                    
                } catch (error) {
                    DOM.status.textContent = 'Error: ' + error.message;
                    break;
                }
            }
        }

"""

# HTML Template button constants
CHUNKED_BUTTONS = """
                <button class="btn" onclick="startChunkedTranscription(false)">Chunked Transcribe File</button>
                <button class="btn" onclick="startChunkedTranscription(true)">Chunked Transcribe YouTube</button>
"""

# HTML Template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>TTS-STT Sentence-Level Editor</title>
    <style>
        :root {
            --bg-primary: #ffffff;
            --bg-secondary: #f5f5f5;
            --bg-tertiary: #e0e0e0;
            --text-primary: #333333;
            --text-secondary: #666666;
            --text-muted: #999999;
            --border-color: #dddddd;
            --shadow: rgba(0, 0, 0, 0.1);
            --accent: #2196f3;
            --accent-hover: #1976d2;
            --success: #4caf50;
            --success-hover: #388e3c;
            --danger: #f44336;
            --danger-hover: #d32f2f;
            --female-bg: #fce4ec;
            --male-bg: #77c0f5;
        }

        [data-theme="dark"] {
            --bg-primary: #1a1a1a;
            --bg-secondary: #2d2d2d;
            --bg-tertiary: #404040;
            --text-primary: #ffffff;
            --text-secondary: #cccccc;
            --text-muted: #888888;
            --border-color: #555555;
            --shadow: rgba(0, 0, 0, 0.3);
            --accent: #64b5f6;
            --accent-hover: #42a5f5;
            --success: #66bb6a;
            --success-hover: #4caf50;
            --danger: #ef5350;
            --danger-hover: #f44336;
            --female-bg: #8e24aa;
            --male-bg: #1e88e5;
        }

        body { 
            font-family: Arial, sans-serif; 
            margin: 0; 
            padding: 20px; 
            background: var(--bg-secondary); 
            color: var(--text-primary);
            transition: all 0.3s ease;
        }
        
        .theme-toggle {
            position: fixed;
            top: 20px;
            right: 20px;
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            cursor: pointer;
            font-size: 20px;
            box-shadow: 0 2px 10px var(--shadow);
            z-index: 1000;
            transition: all 0.3s ease;
        }

        .theme-toggle:hover {
            background: var(--accent-hover);
            transform: scale(1.1);
        }

        .container { 
            max-width: 1200px; 
            margin: 0 auto; 
            background: var(--bg-primary); 
            padding: 20px; 
            border-radius: 8px; 
            box-shadow: 0 4px 20px var(--shadow);
            transition: all 0.3s ease;
        }
        
        .section { 
            margin: 20px 0; 
            padding: 15px; 
            border: 1px solid var(--border-color); 
            border-radius: 5px; 
            background: var(--bg-primary);
            transition: all 0.3s ease;
        }

        .section.hidden {
            display: none;
        }

        .section h2 {
            color: var(--text-primary);
            border-bottom: 2px solid var(--accent);
            padding-bottom: 5px;
            margin-bottom: 15px;
        }
        
        .sentence-editor { margin: 10px 0; }
        .sentence { 
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px;
            margin: 5px 0;
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            border-radius: 4px;
            cursor: move;
            transition: all 0.2s;
            position: relative;
            padding-right: 50px;
        }
        
        .sentence.female-voice {
            background-color: var(--female-bg) !important;
            color: white;
        }

        .sentence.male-voice {
            background-color: var(--male-bg) !important;
            color: white;
        }

        .editable-sentence-text {
            display: flex;
            align-items: center;
            flex-grow: 1;
            padding: 4px 8px;
            min-height: 32px;
            outline: none;
            background: transparent;
            color: inherit;
        }
        
        .editable-sentence-text:focus {
            outline: 2px solid var(--accent);
            border-radius: 4px;
            background: var(--bg-primary);
        }
        
        .editable-sentence-text .sentence-number {
            margin-right: 8px;
            color: var(--text-secondary);
            user-select: none;
        }
        
        .editable-sentence-text .timestamp {
            margin-left: 8px;
            color: var(--text-secondary);
            font-size: 0.9em;
            user-select: none;
        }
        
        .editable-sentence-text .sentence-btn {
            margin: 0 4px;
            background: var(--bg-primary);
            color: var(--text-primary);
            border: 1px solid var(--border-color);
        }
        
        .editable-sentence-text:focus .sentence-btn {
            background: var(--bg-secondary);
        }

        .sentence.selected { 
            background: var(--success) !important; 
            color: white; 
        }

        .sentence.over-top {
            border-top: 3px solid var(--success);
            padding-top: 7px;
            margin-top: 7px;
        }

        .sentence.over-bottom {
            border-bottom: 3px solid var(--success);
            padding-bottom: 7px;
            margin-bottom: 7px;
        }

        .sentence.editing {
            padding: 3px !important;
            margin: 3px 0 !important;
        }
        
        .sentence.editing .edit-input {
            margin: 0 !important;
            padding: 3px !important;
            background: var(--bg-primary);
            color: var(--text-primary);
        }
        
        .voice-indicator {
            position: absolute;
            right: 10px;
            top: 50%;
            transform: translateY(-50%);
            width: 24px;
            height: 24px;
            border-radius: 50%;
            background-color: var(--text-secondary);
            color: var(--bg-primary);
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 12px;
        }
        
        .sentence.dragging {
            opacity: 0.5;
            background: var(--bg-tertiary);
            border: 2px dashed var(--text-secondary);
        }
        
        .sentence.over {
            position: relative;
            transition: all 0.2s ease;
        }
        
        .sentence-btn { 
            padding: 4px 8px; 
            background: var(--bg-primary); 
            border: 1px solid var(--border-color); 
            border-radius: 3px; 
            cursor: pointer; 
            font-size: 12px;
            color: var(--text-primary);
            transition: all 0.2s ease;
        }

        .sentence-btn:hover {
            background: var(--bg-secondary);
        }

        .sentence.selected .sentence-btn { 
            background: rgba(255,255,255,0.9); 
            color: var(--text-primary);
        }
        
        .controls { margin: 10px 0; }
        .btn { 
            padding: 8px 16px; 
            margin: 5px; 
            background: var(--accent); 
            color: white; 
            border: none; 
            border-radius: 4px; 
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .btn:hover { background: var(--accent-hover); }
        .btn.danger { background: var(--danger); }
        .btn.danger:hover { background: var(--danger-hover); }
        .btn.success { background: var(--success); }
        .btn.success:hover { background: var(--success-hover); }
        
        input, select, textarea { 
            padding: 8px; 
            margin: 5px; 
            border: 1px solid var(--border-color); 
            border-radius: 4px; 
            background: var(--bg-primary);
            color: var(--text-primary);
            transition: all 0.2s ease;
        }

        input:focus, select:focus, textarea:focus {
            outline: 2px solid var(--accent);
            border-color: var(--accent);
        }
        
        textarea { width: 100%; height: 100px; resize: vertical; }
        .progress { 
            width: 100%; 
            height: 20px; 
            background: var(--bg-tertiary); 
            border-radius: 10px; 
            overflow: hidden; 
            border: 1px solid var(--border-color);
        }
        .progress-bar { 
            height: 100%; 
            background: var(--success); 
            width: 0%; 
            transition: width 0.3s; 
        }
        .timestamp { 
            font-size: 0.8em; 
            color: var(--text-secondary); 
            margin-left: 10px; 
        }
        .audio-controls { margin: 10px 0; }
        #fileUpload { margin: 10px 0; }
        .edit-input { 
            width: 100%; 
            padding: 5px; 
            border: 1px solid var(--border-color); 
            border-radius: 3px; 
            background: var(--bg-primary); 
            color: var(--text-primary);
        }
        .sentence-number { 
            background: var(--bg-tertiary); 
            color: var(--text-primary); 
            padding: 2px 6px; 
            border-radius: 10px; 
            font-size: 11px; 
            margin-right: 8px; 
            min-width: 20px; 
            text-align: center;
        }
        .sentence.selected .sentence-number { 
            background: rgba(255,255,255,0.3); 
            color: white; 
        }
        .sentence-audio { display: none; }
        .sentence-btn.danger { 
            background: var(--danger); 
            color: white; 
        }
        .sentence-btn.danger:hover { 
            background: var(--danger-hover); 
        }
        .controls select, .controls input[type="password"] {
            padding: 6px 8px;
            margin: 2px;
            border: 1px solid var(--border-color);
            border-radius: 4px;
            font-size: 14px;
            background: var(--bg-primary);
            color: var(--text-primary);
        }

        .controls label {
            font-weight: bold;
            margin-right: 5px;
            color: var(--text-primary);
        }

        .controls > div {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }

        .step-indicator {
            display: flex;
            justify-content: center;
            margin: 20px 0;
        }

        .step {
            flex: 1;
            text-align: center;
            padding: 10px;
            background: #e9ecef;
            border-radius: 5px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 500;
        }

        .step:hover {
            background: #d1d5db;
        }

        .step.active {
            background: #007bff;
            color: white;
        }

        .step.completed {
            background: #28a745;
            color: white;
        }

        .step.completed:hover {
            background: #218838;
        }

        .step.active:hover {
            background: #0056b3;
        }

        .two-columns {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }

        .section-description {
            font-size: 0.85em;
            color: var(--text-secondary);
            margin-top: -15px;
            margin-bottom: 15px;
            font-style: italic;
            line-height: 1.4;
        }

        h1 {
            color: var(--text-primary);
            text-align: center;
            margin-bottom: 30px;
        }

        audio {
            width: 100%;
            margin: 10px 0;
        }
    </style>
</head>
<body>
    <button class="theme-toggle" onclick="toggleTheme()" title="Toggle dark mode">
        <span id="themeIcon">🌙</span>
    </button>
    
    <div class="container">
        <h1>TTS-STT Sentence-Level Editor</h1>
        
        <!-- Step Indicator -->
        <div class="step-indicator">
            <div class="step active" id="step1" onclick="showStep(1)">1. Get Text</div>
            <div class="step" id="step2" onclick="showStep(2)">2. Process Text</div>
            <div class="step" id="step3" onclick="showStep(3)">3. Generate Speech</div>
        </div>
        
        <!-- Step 1: Text Input Section -->
        <div class="section" id="textInputSection">
            <h2>Step 1: Get Text for Speech Generation</h2>
            
            <!-- Upload Sections (Two Columns) -->
            <div class="two-columns">
                <div class="section" id="uploadSection">
                    <h3>Upload Audio for Transcription</h3>
                    <p class="section-description">Upload any audio or video file and it will be processed with Whisper to extract the spoken text into editable sentences</p>
                    <input type="file" id="fileUpload" accept="audio/*,video/*">
                    <button class="btn" onclick="transcribeFile()">Transcribe</button>
                    <div id="transcriptionResult"></div>
                </div>
                
                <div class="section" id="youtubeSection">
                    <h3>YouTube Video Transcription</h3>
                    <p class="section-description">Downloads the video, extracts audio with ffmpeg, then processes with Whisper to extract the text content</p>
                    <div class="controls">
                        <input type="url" id="youtubeUrl" placeholder="Enter YouTube URL (e.g., https://www.youtube.com/watch?v=...)" style="width: 70%;">
                        <button class="btn" onclick="transcribeYoutube()">Transcribe YouTube</button>
                    </div>
                    <div id="youtubeResult"></div>
                </div>
            </div>

            <!-- New File Button (Initially Hidden) -->
            <div class="section hidden" id="newFileSection">
                <h3>Start with New File</h3>
                <p class="section-description">Clear current work and start fresh with a new audio file, YouTube video, or manual text input</p>
                <button class="btn" onclick="startNewFile()">📁 Upload New File / YouTube</button>
                <button class="btn" onclick="downloadTranscription()">📥 Download Current Text</button>
            </div>

            <!-- AI Help Section (Initially Hidden) -->
            <div class="section hidden" id="aiHelpSection">
                <h3>AI Text Processing</h3>
                <p class="section-description">Use AI to help edit, summarize, or enhance your transcribed text with custom prompts and instructions</p>
                <div class="controls">
                    <label>Provider:</label>
                    <select id="preprocessProvider" onchange="updatePreprocessModels()">
                        <option value="ollama">Ollama</option>
                        <option value="groq">GROQ</option>
                    </select>

                    <label>Model:</label>
                    <select id="preprocessModel">
                        <option value="">Loading...</option>
                    </select>

                    <input type="password" id="preprocessApiKey" placeholder="GROQ API Key" style="display: none;">

                    <div style="margin: 20px 0;">
                        <label for="aiPrompt">Ask AI about the text:</label>
                        <div class="controls">
                            <div>
                                <textarea id="aiPrompt" placeholder="Enter your question or instructions for AI..."></textarea>
                            </div>
                        </div>
                        <button class="btn" onclick="askAI()">Ask AI</button>
                    </div>
                </div>
            </div>

            <div class="section">
                <h3>Chunked Transcription (for large files)</h3>
                <p class="section-description">For long audio files, this splits the audio into smaller chunks for more accurate and reliable transcription processing</p>
                <button class="btn" onclick="startChunkedTranscription(false)">Chunked Transcribe File</button>
                <button class="btn" onclick="startChunkedTranscription(true)">Chunked Transcribe YouTube</button>   
            </div>

            <div class="section">
                <h3>Or Enter Text Manually</h3>
                <p class="section-description">Type or paste text directly instead of using audio transcription - perfect for written content or copying from other sources</p>
                <div class="controls">
                    <div>
                        <textarea id="textInput" placeholder="Enter text or use transcription above..."></textarea>
                    </div>
                    <div style="margin: 10px 0;">
                        <button class="btn" onclick="TextFormatting()">Format Text</button>
                    </div>
                </div>
            </div>
            
            <div style="text-align: center; margin-top: 20px;">
                <button class="btn success" onclick="showStep(3)" id="step1Next" disabled>Next Step: Process Text →</button>
            </div>
        </div>

        <!-- Step 3: Speech Generation Section (Initially Hidden) -->
        <div class="section hidden" id="speechGenerationSection">
            <h2>Step 3: Generate Speech</h2>
            
            <div class="section">
                <h3>Voice Settings</h3>
                <p class="section-description">Choose the voice type and adjust speech speed for generating natural-sounding audio from your text</p>
                <div class="controls">
                    <div>
                        <label>Voice: </label>
                        <select id="voiceSelect">
                            <option value="af_heart">Female Heart</option>
                            <option value="af_alloy">Female Alloy</option>
                            <option value="af_bella">Female Bella</option>
                            <option value="am_adam">Male Adam</option>
                            <option value="am_echo">Male Echo</option>
                            <option value="am_michael">Male Michael</option>
                        </select>
                    </div>
                    <div style="margin-top: 10px;">
                        <label>Speed: </label>
                        <input type="range" id="speedSlider" min="0.5" max="2.0" step="0.1" value="1.0">
                        <span id="speedValue">1.0</span>
                    </div>
                </div>
            </div>
            
            <button class="btn success" onclick="generateFromText()">Generate Speech</button>
            
            <div class="section">
                <h3>Sentence-Level Editor</h3>
                <p class="section-description">Edit individual sentences, adjust timing, regenerate specific parts, and reorder sentences for perfect audio output</p>
                <div id="sentenceEditor" class="sentence-editor"></div>
                <div class="controls">
                    <button class="btn success" onclick="regenerateSelected()">Regenerate Selected</button>
                    <button class="btn" onclick="regenerateAll()">Regenerate All</button>
                    <button class="btn success" onclick="recompileAudio()">Recompile</button>
                    <button class="btn" onclick="playAudio()">Play Audio</button>
                    <button class="btn" onclick="addNewSentence()">Add New Sentence</button>
                    <button class="btn danger" onclick="clearAll()">Clear All</button>
                </div>
                <div class="progress">
                    <div id="progressBar" class="progress-bar"></div>
                </div>
                <div id="status"></div>
            </div>
            
            <div class="section">
                <h3>Audio Output</h3>
                <p class="section-description">Listen to the generated audio and download the final file in your preferred format for sharing or storage</p>
                <div class="audio-controls">
                    <audio id="audioPlayer" controls style="width: 100%;"></audio>
                    <button class="btn" onclick="downloadAudio()">Download Audio</button>
                </div>
            </div>
            
            <div style="text-align: center; margin-top: 20px;">
                <button class="btn" onclick="showStep(1)">← Start New File</button>
            </div>
        </div>
    </div>

    <script>
        // Theme and Step Management
        function toggleTheme() {
            const html = document.documentElement;
            const themeIcon = document.getElementById('themeIcon');
            
            if (html.getAttribute('data-theme') === 'dark') {
                html.removeAttribute('data-theme');
                themeIcon.textContent = '🌙';
                localStorage.setItem('theme', 'light');
            } else {
                html.setAttribute('data-theme', 'dark');
                themeIcon.textContent = '☀️';
                localStorage.setItem('theme', 'dark');
            }
        }

        function loadTheme() {
            const savedTheme = localStorage.getItem('theme');
            const themeIcon = document.getElementById('themeIcon');
            
            if (savedTheme === 'dark') {
                document.documentElement.setAttribute('data-theme', 'dark');
                themeIcon.textContent = '☀️';
            }
        }

        function showStep(stepNumber) {
            // Hide all sections
            document.getElementById('textInputSection').classList.add('hidden');
            document.getElementById('speechGenerationSection').classList.add('hidden');
            
            // Reset all step indicators
            document.getElementById('step1').classList.remove('active', 'completed');
            document.getElementById('step2').classList.remove('active', 'completed');
            document.getElementById('step3').classList.remove('active', 'completed');
            
            // Show appropriate section and update indicators
            if (stepNumber === 1) {
                document.getElementById('textInputSection').classList.remove('hidden');
                document.getElementById('step1').classList.add('active');
            } else if (stepNumber === 2) {
                // Step 2 is now integrated into Step 1, so we just show completion
                document.getElementById('textInputSection').classList.remove('hidden');
                document.getElementById('step1').classList.add('completed');
                document.getElementById('step2').classList.add('active');
                // Focus on AI help section
                const aiSection = document.getElementById('aiHelpSection');
                if (aiSection && !aiSection.classList.contains('hidden')) {
                    aiSection.scrollIntoView({ behavior: 'smooth' });
                }
            } else if (stepNumber === 3) {
                document.getElementById('speechGenerationSection').classList.remove('hidden');
                document.getElementById('step1').classList.add('completed');
                document.getElementById('step2').classList.add('completed');
                document.getElementById('step3').classList.add('active');
            }
        }

        function checkTextAndProceed() {
            const text = DOM.textInput.value.trim();
            const nextButton = document.getElementById('step1Next');
            
            if (text) {
                nextButton.disabled = false;
                nextButton.textContent = 'Next Step: Generate Speech →';
            } else {
                nextButton.disabled = true;
                nextButton.textContent = 'Enter text first to continue →';
            }
        }

        function showTranscriptionComplete() {
            // Hide upload sections and show new file/AI options
            document.getElementById('uploadSection').classList.add('hidden');
            document.getElementById('youtubeSection').classList.add('hidden');
            document.getElementById('newFileSection').classList.remove('hidden');
            document.getElementById('aiHelpSection').classList.remove('hidden');
            
            // Update step 2 as completed
            document.getElementById('step2').classList.add('completed');
            
            // Enable next button
            checkTextAndProceed();
        }

        function startNewFile() {
            // Show upload sections again and hide new file/AI sections
            document.getElementById('uploadSection').classList.remove('hidden');
            document.getElementById('youtubeSection').classList.remove('hidden');
            document.getElementById('newFileSection').classList.add('hidden');
            document.getElementById('aiHelpSection').classList.add('hidden');
            
            // Clear current text input but keep cache
            DOM.textInput.value = '';
            document.getElementById('transcriptionResult').innerHTML = '';
            document.getElementById('youtubeResult').innerHTML = '';
            
            // Reset steps
            document.getElementById('step2').classList.remove('completed');
            checkTextAndProceed();
            
            // Show cached transcription if available
            if (cachedTranscription.text) {
                const timeAgo = getTimeAgo(cachedTranscription.timestamp);
                const cacheMessage = document.createElement('div');
                cacheMessage.className = 'cache-notice';
                cacheMessage.innerHTML = `
                    <div style="background: var(--bg-secondary, #f8f9fa); padding: 15px; margin: 15px 0; border-radius: 8px; border-left: 4px solid var(--primary, #007bff);">
                        <h4 style="margin: 0 0 10px 0; color: var(--text-primary);">📝 Previous Transcription Available</h4>
                        <p style="margin: 5px 0; color: var(--text-secondary); font-size: 0.9em;">
                            Source: ${cachedTranscription.source} (${cachedTranscription.filename}) - ${timeAgo}
                        </p>
                        <div style="margin-top: 10px;">
                            <button class="btn" onclick="restoreCachedTranscription()">🔄 Restore Previous Text</button>
                            <button class="btn danger" onclick="clearCachedTranscription()" style="margin-left: 10px;">🗑️ Clear Cache</button>
                        </div>
                    </div>
                `;
                
                // Insert after the two-columns div
                const twoColumns = document.querySelector('.two-columns');
                twoColumns.parentNode.insertBefore(cacheMessage, twoColumns.nextSibling);
            }
        }

        function restoreCachedTranscription() {
            if (cachedTranscription.text) {
                DOM.textInput.value = cachedTranscription.text;
                currentSentences = cachedTranscription.sentences;
                
                // Show AI help section and complete step 2
                document.getElementById('aiHelpSection').classList.remove('hidden');
                document.getElementById('step2').classList.add('completed');
                
                // Remove cache notice
                const cacheNotice = document.querySelector('.cache-notice');
                if (cacheNotice) {
                    cacheNotice.remove();
                }
                
                // Enable next button
                checkTextAndProceed();
                
                DOM.status.textContent = 'Previous transcription restored';
            }
        }

        function clearCachedTranscription() {
            cachedTranscription = {
                text: '',
                sentences: [],
                source: '',
                filename: '',
                timestamp: null
            };
            
            // Remove cache notice
            const cacheNotice = document.querySelector('.cache-notice');
            if (cacheNotice) {
                cacheNotice.remove();
            }
            
            DOM.status.textContent = 'Cache cleared';
        }

        function cacheTranscription(text, sentences, source, filename) {
            cachedTranscription = {
                text: text,
                sentences: sentences,
                source: source,
                filename: filename,
                timestamp: new Date()
            };
        }

        function getTimeAgo(timestamp) {
            if (!timestamp) return '';
            
            const now = new Date();
            const diff = Math.floor((now - timestamp) / 1000); // seconds
            
            if (diff < 60) return 'just now';
            if (diff < 3600) return Math.floor(diff / 60) + ' minutes ago';
            if (diff < 86400) return Math.floor(diff / 3600) + ' hours ago';
            return Math.floor(diff / 86400) + ' days ago';
        }

        function downloadTranscription() {
            const text = DOM.textInput.value.trim();
            if (!text) {
                alert('No text to download');
                return;
            }
            
            const blob = new Blob([text], { type: 'text/plain' });
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = 'transcription.txt';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            window.URL.revokeObjectURL(url);
        }

        // Initialize theme on page load
        document.addEventListener('DOMContentLoaded', () => {
            loadTheme();
            
            // Add text input listener to show step 2 when text is available
            DOM.textInput.addEventListener('input', checkTextAndProceed);
            
            // Initialize preprocessing dropdowns on page load
            updatePreprocessModels();
        });

        let currentChunkedTask = null;
        let currentSentences = [];
        let selectedSentences = new Set();
        let currentTaskId = null;
        let editingIndex = -1;
        let currentPlayingAudio = null;
        let currentPlayingIndex = -1;
        let sentenceAudios = new Map(); // Store individual sentence audio data
        let aiTaskId = null;

        // Transcription caching
        let cachedTranscription = {
            text: '',
            sentences: [],
            source: '', // 'file', 'youtube', or 'manual'
            filename: '',
            timestamp: null
        };

        // DOM element caching
        const DOM = {
            textInput: document.getElementById('textInput'),
            progressBar: document.getElementById('progressBar'),
            status: document.getElementById('status'),
            audioPlayer: document.getElementById('audioPlayer'),
            sentenceEditor: document.getElementById('sentenceEditor'),
            voiceSelect: document.getElementById('voiceSelect'),
            speedSlider: document.getElementById('speedSlider'),
            preprocessProvider: document.getElementById('preprocessProvider'),
            preprocessModel: document.getElementById('preprocessModel'),
            preprocessApiKey: document.getElementById('preprocessApiKey'),
            aiPrompt: document.getElementById('aiPrompt'),
            youtubeUrl: document.getElementById('youtubeUrl'),
            fileUpload: document.getElementById('fileUpload')
        };

        // Consolidated API call function
        async function apiCall(url, data = null, method = 'POST') {
            const opts = data ? { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) } : {};
            const res = await fetch(url, opts);
            const result = await res.json();
            if (!result.success) throw new Error(result.error);
            return result;
        }

        async function askAI() {
            const text = DOM.textInput.value.trim();
            const promptInstruction = DOM.aiPrompt.value.trim();
            
            if (!text) return alert('Please enter some text in the main text area');
            if (!promptInstruction) return alert('Please enter your question or instructions for AI');

            const provider = DOM.preprocessProvider.value;
            const model = DOM.preprocessModel.value;
            const apiKey = DOM.preprocessApiKey.value.trim();

            if (!model) {
                return alert('Please select a model');
            }

            if (provider === 'groq' && !apiKey) {
                return alert('Please enter GROQ API key');
            }

            DOM.status.textContent = 'Asking AI...';
            
            try {
                const result = await apiCall('/ask-ai', { 
                    text, 
                    prompt: promptInstruction,
                    provider, 
                    model, 
                    api_key: apiKey 
                });
                
                aiTaskId = result.task_id;
                pollAIProgress();
            } catch (error) {
                DOM.status.textContent = 'Error: ' + error.message;
            }
        }

        async function pollAIProgress() {
            if (!aiTaskId) return;
            
            try {
                const response = await fetch(`/ai-progress/${aiTaskId}`);
                const result = await response.json();
                
                DOM.progressBar.style.width = result.progress + '%';
                DOM.status.textContent = `AI processing: ${result.progress}%`;
                
                if (result.status === 'completed') {
                    // Update the main text input with AI response
                    DOM.textInput.value = result.final_text;
                    DOM.status.textContent = 'AI response completed successfully';
                    DOM.progressBar.style.width = '0%';
                    aiTaskId = null;
                } else if (result.status === 'failed') {
                    DOM.status.textContent = 'AI failed: ' + result.error;
                    DOM.progressBar.style.width = '0%';
                    aiTaskId = null;
                } else {
                    setTimeout(pollAIProgress, 1000);
                }
            } catch (error) {
                DOM.status.textContent = 'Error checking AI progress: ' + error.message;
                aiTaskId = null;
            }
        }


        DOM.speedSlider.oninput = function() {
            document.getElementById('speedValue').textContent = this.value;
        };
        
        async function startChunkedTranscription(isYoutube = false) {
            let requestData;
            if (isYoutube) {
                const ytUrl = DOM.youtubeUrl.value.trim();
                if (!ytUrl) return alert('Please enter a YouTube URL');
                requestData = { youtube_url: ytUrl };
            } else {
                const fileInput = DOM.fileUpload;
                if (!fileInput.files[0]) return alert('Please select a file');
                const formData = new FormData();
                formData.append('file', fileInput.files[0]);
                requestData = formData;
            }
            DOM.status.textContent = 'Starting chunked transcription...';
            try {
                let result;
                if (isYoutube) {
                    result = await apiCall('/transcribe_chunked', requestData);
                } else {
                    // For file uploads, we need to use FormData differently
                    const response = await fetch('/transcribe_chunked', {
                        method: 'POST',
                        body: requestData
                    });
                    result = await response.json();
                    if (!result.success) throw new Error(result.error);
                }
                currentChunkedTask = result.task_id;
                DOM.status.textContent = `Processing ${result.estimated_chunks} chunks (${result.total_duration.toFixed(1)}s total)...`;
                // DO NOT clear currentSentences or update the Sentence Editor here.
                // currentSentences = []; // REMOVED
                // displaySentenceEditor(); // REMOVED
                await processChunksSequentially(result.task_id); // Pass the task ID
            } catch (error) {
                DOM.status.textContent = 'Error: ' + error.message;
            }
        }

        async function processChunksSequentially(taskId) {
            // Use a local variable to accumulate the full text progressively
            let accumulatedFullText = "";
            // Optional: Keep track of sentences if needed for other purposes within this function,
            // but DO NOT update the global `currentSentences` until Generate Speech.
            // let accumulatedSentences = [];

            while (true) {
                try {
                    const response = await fetch(`/get_chunk/${taskId}`);
                    const result = await response.json();
                    if (!result.success) {
                        DOM.status.textContent = 'Error processing chunk: ' + result.error;
                        break;
                    }
                    if (result.completed) {
                        DOM.status.textContent = `Transcription completed! Total sentences: ${result.total_sentences}`;
                        // Use the final accumulated text
                        DOM.textInput.value = accumulatedFullText;
                        break;
                    }
                    // Add new sentences from this chunk ONLY to the text input
                    if (result.sentences && result.sentences.length > 0) {
                        // Build the text for sentences in THIS chunk response
                        const chunkSentencesText = result.sentences.map(s => s.sentence).join(' ');

                        // Append it to the accumulated full text with a space if needed
                        if (accumulatedFullText.length > 0 && chunkSentencesText.length > 0) {
                             // Add space only if the accumulated text doesn't already end with one
                             // and the new chunk doesn't start with one.
                             const needsSpace = !accumulatedFullText.endsWith(' ') && !chunkSentencesText.startsWith(' ');
                             accumulatedFullText += (needsSpace ? ' ' : '') + chunkSentencesText;
                        } else {
                             // If one is empty, simple concatenation works.
                             accumulatedFullText += chunkSentencesText;
                        }

                        // Update ONLY the text input with current accumulated progress
                        DOM.textInput.value = accumulatedFullText;

                        // DO NOT update global `currentSentences` or call `displaySentenceEditor()`
                        // currentSentences.push(...result.sentences); // REMOVED
                        // displaySentenceEditor(); // REMOVED

                        // Optional: If you need sentence objects locally (not for UI update)
                        // accumulatedSentences.push(...result.sentences);
                    }
                    // Update progress
                    DOM.progressBar.style.width = result.progress + '%';
                    DOM.status.textContent = `Processing chunk ${result.chunk_index + 1}... (${result.progress.toFixed(1)}% complete, ${result.total_sentences_so_far} sentences)`;
                    // Small delay to prevent overwhelming the server
                    await new Promise(resolve => setTimeout(resolve, 100));
                } catch (error) {
                    DOM.status.textContent = 'Error: ' + error.message;
                    break;
                }
            }
            // Ensure final text is set (redundant with the check inside the loop, but safe)
            // This line is actually redundant now because the loop handles it,
            // but kept for clarity if logic changes slightly.
            // document.getElementById('textInput').value = accumulatedFullText;
        }

        // Utility functions for backward compatibility
        function updateStatus(message) {
            DOM.status.textContent = message;
        }

        function updateProgress(percent) {
            DOM.progressBar.style.width = percent + '%';
        }

        async function transcribeFile() {
            const fileInput = DOM.fileUpload;
            const file = fileInput.files[0];
            if (!file) return alert('Please select a file');
            
            const formData = new FormData();
            formData.append('file', file);
            
            DOM.status.textContent = 'Transcribing audio...';
            try {
                const response = await fetch('/transcribe', {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                if (result.success) {
                    DOM.textInput.value = result.text;
                    currentSentences = result.sentences || [];
                    
                    // Cache the transcription
                    cacheTranscription(result.text, result.sentences || [], 'file', file.name);
                    
                    displayTranscription(result);
                    DOM.status.textContent = 'Transcription complete';
                    // Show transcription complete workflow
                    showTranscriptionComplete();
                } else {
                    DOM.status.textContent = 'Transcription failed: ' + result.error;
                }
            } catch (error) {
                DOM.status.textContent = 'Error: ' + error.message;
            }
        }
        
        async function transcribeYoutube() {
            const ytUrl = DOM.youtubeUrl.value.trim();
            if (!ytUrl) return alert('Please enter a YouTube URL');
            
            DOM.status.textContent = 'Downloading and transcribing YouTube video...';
            try {
                const result = await apiCall('/transcribe_youtube', { youtube_url: ytUrl });
                DOM.textInput.value = result.text;
                currentSentences = result.sentences || [];
                
                // Cache the transcription
                cacheTranscription(result.text, result.sentences || [], 'youtube', result.video_info?.title || 'YouTube Video');
                
                displayYouTubeResult(result);
                DOM.status.textContent = 'YouTube transcription complete';
                // Show transcription complete workflow
                showTranscriptionComplete();
            } catch (error) {
                DOM.status.textContent = 'Error: ' + error.message;
            }
        }
        
        function displayYouTubeResult(result) {
            const div = document.getElementById('youtubeResult');
            div.innerHTML = `
                <h4>YouTube Transcription Result:</h4>
                <p><strong>Title:</strong> ${result.video_info?.title || 'Unknown'}</p>
                <p><strong>Duration:</strong> ${result.video_info?.duration_string || 'N/A'}</p>
                <p><strong>Text:</strong> ${result.text}</p>
                <p><strong>Sentences:</strong> ${result.sentences?.length || 0}</p>
            `;
        }

        function updateSentenceDiv(index) {
            const sentenceDiv = document.querySelector(`.sentence[data-index="${index}"]`);
            if (!sentenceDiv) return;
            
            const sentenceInfo = currentSentences[index];
            const voice = sentenceInfo.voice || document.getElementById('voiceSelect').value;
            const genderClass = getVoiceGenderClass(voice);
            const voiceInitial = getVoiceInitial(voice);
            
            // Update classes
            sentenceDiv.className = `sentence ${genderClass}`;
            if (selectedSentences.has(index)) {
                sentenceDiv.classList.add('selected');
            }
            
            // Update sentence text
            const sentenceText = sentenceDiv.querySelector('.sentence-text span:not(.sentence-number):not(.timestamp)');
            if (sentenceText) {
                sentenceText.textContent = sentenceInfo.sentence;
            }
            
            // Update voice indicator
            const voiceIndicator = sentenceDiv.querySelector('.voice-indicator');
            if (voiceIndicator) {
                const speedValue = sentenceInfo.speed;
                if (speedValue !== undefined && speedValue !== null) {
                    const speedStr = speedValue.toFixed(1);
                    voiceIndicator.innerHTML = `${voiceInitial}<span class="speed-display">${speedStr}</span>`;
                    voiceIndicator.title = `Voice: ${voice}\nSpeed: ${speedStr}`;
                } else {
                    voiceIndicator.textContent = voiceInitial;
                    voiceIndicator.title = `Voice: ${voice}\nSpeed: (Default)`;
                }
            }
        }

        function displayTranscription(result) {
            const div = document.getElementById('transcriptionResult');
            div.innerHTML = `
                <h4>Transcription Result:</h4>
                <p><strong>Text:</strong> ${result.text}</p>
                <p><strong>Duration:</strong> ${result.duration?.toFixed(2) || 'N/A'}s</p>
                <p><strong>Sentences:</strong> ${result.sentences?.length || 0}</p>
            `;
        }
        
        // Store the original text before generating
        let originalText = '';
        
        async function generateFromText() {
            const text = DOM.textInput.value.trim();
            if (!text) return alert('Please enter some text');
            
            // Show step 3 when starting speech generation
            showStep(3);
            
            // Store the original text
            originalText = text;
            
            const voice = DOM.voiceSelect.value;
            const speed = parseFloat(DOM.speedSlider.value);
            
            DOM.status.textContent = 'Generating speech...';
            
            try {
                const result = await apiCall('/generate-speech', { text, voice, speed });
                currentTaskId = result.task_id;
                // Convert the simple sentence array to the full format expected by the editor
                currentSentences = result.sentences.map(sentence => ({
                    sentence: typeof sentence === 'string' ? sentence : (sentence.sentence || ''),
                    audio: null,
                    start_time: 0,
                    end_time: 0,
                    original_sentence: typeof sentence === 'string' ? sentence : (sentence.sentence || '')
                }));
                displaySentenceEditor();
                pollProgress();
            } catch (error) {
                DOM.status.textContent = 'Error: ' + error.message;
            }
        }
        
        // Handle drag and drop functionality
        let dragStartIndex = -1;
        
        function handleDragStart(e) {
            dragStartIndex = parseInt(e.target.dataset.index);
            e.dataTransfer.effectAllowed = 'move';
            e.dataTransfer.setData('text/plain', dragStartIndex);
            e.target.classList.add('dragging');
            
            // Add a small delay to make the drag image work better
            setTimeout(() => {
                e.target.classList.add('invisible');
            }, 0);
        }

        function handleDragOver(e) {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
            
            const draggingElement = document.querySelector('.dragging');
            const targetElement = e.target.closest('.sentence');
            
            if (targetElement && targetElement !== draggingElement) {
                // Remove any existing over classes
                document.querySelectorAll('.sentence.over').forEach(el => {
                    el.classList.remove('over');
                });
                
                // Add over class to the target element
                const rect = targetElement.getBoundingClientRect();
                const next = (e.clientY - rect.top) / (rect.bottom - rect.top) > 0.5;
                
                if (next) {
                    targetElement.classList.add('over-bottom');
                } else {
                    targetElement.classList.add('over-top');
                }
                
                targetElement.classList.add('over');
            }
        }

        function handleDragLeave(e) {
            e.preventDefault();
            const targetElement = e.target.closest('.sentence');
            if (targetElement) {
                targetElement.classList.remove('over', 'over-top', 'over-bottom');
            }
        }

                async function handleDragEnd(e) {
            e.preventDefault();
            // Remove drag-related classes
            const sentences = document.querySelectorAll('.sentence');
            sentences.forEach(s => {
                s.classList.remove('dragging', 'over-top', 'over-bottom');
            });

            try {
                // Get the new order of indices from the DOM elements.
                const editor = document.getElementById('sentenceEditor');
                const newOrderIndices = Array.from(editor.children).map(el => parseInt(el.dataset.index));

                // Validate indices
                if (newOrderIndices.length !== currentSentences.length || newOrderIndices.some(i => isNaN(i) || i < 0 || i >= currentSentences.length)) {
                     console.error("Invalid new order indices after drag and drop:", newOrderIndices);
                     updateStatus("Error: Invalid sentence order after drag and drop.");
                     // Re-render to potentially show old order
                     displaySentenceEditor();
                     return;
                }

                // Check if the order has actually changed
                const isOrderChanged = newOrderIndices.some((val, idx) => val !== idx);
                if (!isOrderChanged) {
                    // No change, nothing to do
                    return;
                }

                // Reorder currentSentences array to match new DOM order
                const newSentences = newOrderIndices.map(i => currentSentences[i]);
                currentSentences.length = 0;
                currentSentences.push(...newSentences);

                // Update the display to show new numbers (indices in DOM will be correct now)
                displaySentenceEditor();

                // If we have an active task, update the backend with the new sentence order
                if (currentTaskId) {
                    const response = await fetch(`/update-sentence-order/${currentTaskId}`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        // Send the array of indices representing the new order directly
                        body: JSON.stringify(newOrderIndices)
                    });

                    if (!response.ok) {
                        const errorData = await response.json().catch(() => ({}));
                        throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
                    }
                    const result = await response.json();
                    if (result.success) {
                        updateStatus('Sentence order updated and saved.');
                        // --- AUTO-RECOMPILE ON ORDER CHANGE ---
                        // Recompile audio after successful order update
                        await recompileAudio().catch(error => {
                            console.error("Auto-recompile after DnD failed:", error);
                            updateStatus("Auto-recompilation failed: " + error.message);
                        });
                        // ---
                    } else {
                        throw new Error(result.error || 'Failed to update sentence order');
                    }
                } else {
                     updateStatus('Sentence order updated locally.');
                }
            } catch (error) {
                console.error('Error updating sentence order:', error);
                updateStatus('Error updating sentence order: ' + error.message);
                // Revert the UI if the update fails? (Might be tricky)
                // For now, just show the error. User can manually recompile/regen if needed.
                // displaySentenceEditor(); // Potentially reverts if backend sync fails
            }
        }
        
        function handleDrop(e) {
            e.preventDefault();
            e.stopPropagation();
            
            const draggingElement = document.querySelector('.dragging');
            const targetElement = e.target.closest('.sentence');
            
            if (draggingElement && targetElement) {
                const rect = targetElement.getBoundingClientRect();
                const next = (e.clientY - rect.top) / (rect.bottom - rect.top) > 0.5;
                const dropTarget = next ? targetElement.nextSibling : targetElement;
                
                if (draggingElement !== dropTarget) {
                    const editor = document.getElementById('sentenceEditor');
                    editor.insertBefore(draggingElement, dropTarget);
                }
            }
            
            // Clean up
            document.querySelectorAll('.sentence').forEach(el => {
                el.classList.remove('over', 'over-top', 'over-bottom');
            });
            
            return false;
        }

        function resetPlayButton(index) {
            const playBtn = document.querySelector(`.sentence[data-index="${index}"] .sentence-btn`);
            if (playBtn) {
                playBtn.textContent = 'Play';
                playBtn.style.background = ''; // Reset to default
            }
            currentPlayingAudio = null;
            currentPlayingIndex = -1;
        }
        
        function stopCurrentAudio() {
            if (currentPlayingAudio) {
                currentPlayingAudio.pause();
                currentPlayingAudio.currentTime = 0;
                resetPlayButton(currentPlayingIndex);
            }
        }

        function getVoiceGenderClass(voice) {
            if (!voice) return '';
            // Check if voice contains 'f_' for female or 'm_' for male
            if (voice.includes('f_')) return 'female-voice';
            if (voice.includes('m_')) return 'male-voice';
            return '';
        }

        function getVoiceInitial(voice) {
            if (!voice) return '?';
            // Extract the letter after the underscore (e.g., "af_alloy" -> "a", "am_adam" -> "a")
            const match = voice.match(/_([a-z])/i);
            return match ? match[1].toUpperCase() : voice.charAt(0).toUpperCase();
        }
        
        function displaySentenceEditor() {
            // Stop any currently playing audio when redisplaying
            if (currentPlayingAudio) {
                stopCurrentAudio();
            }
            
            const currentVoice = DOM.voiceSelect.value;
            
            // Generate HTML using template literals
            const html = currentSentences.map((sentenceInfo, index) => {
                const voice = sentenceInfo.voice || currentVoice;
                const genderClass = getVoiceGenderClass(voice);
                const voiceInitial = getVoiceInitial(voice);
                const speedValue = sentenceInfo.speed;
                const speedStr = speedValue !== undefined && speedValue !== null ? speedValue.toFixed(1) : '';
                const timestampDisplay = sentenceInfo.start_time > 0 ? `<span class="timestamp">[${sentenceInfo.start_time.toFixed(2)}s]</span>` : '';
                const isNewButton = sentenceInfo.isNew ? `<button class="sentence-btn" style="margin-right: 8px;" onclick="generateSentence(${index})">GEN</button>` : `<span class="sentence-number">${index + 1}</span>`;
                
                return `
                    <div class="sentence ${genderClass} ${selectedSentences.has(index) ? 'selected' : ''}" 
                         data-index="${index}" 
                         draggable="true">
                        <div class="sentence-text editable-sentence-text" 
                             contenteditable="true" 
                             data-index="${index}"
                             data-original-content="${sentenceInfo.sentence || ''}"
                             onfocus="handleSentenceFocus(this)"
                             onblur="handleSentenceBlur(this, ${index})"
                             onkeydown="handleSentenceKeydown(event, this)">
                            ${isNewButton}
                            <span class="editable-sentence-span" 
                                  style="display: inline-block; min-width: 50px; outline: none;"
                                  data-original-content="${sentenceInfo.sentence || ''}">${sentenceInfo.sentence || ''}</span>
                            ${timestampDisplay}
                        </div>
                        <div class="sentence-controls">
                            <button class="sentence-btn" onclick="playSentence(${index})">Play</button>
                            <button class="sentence-btn" onclick="focusSentence(${index})">Edit</button>
                            <button class="sentence-btn" onclick="regenerateSentence(${index})">Regen</button>
                            <button class="sentence-btn danger" onclick="deleteSentence(${index})">-</button>
                        </div>
                        <div class="voice-indicator" 
                             data-speed="${sentenceInfo.speed ?? 'N/A'}"
                             title="Voice: ${voice}\nSpeed: ${speedStr || '(Default)'}">
                            ${speedStr ? `${voiceInitial}<span class="speed-display">${speedStr}</span>` : voiceInitial}
                        </div>
                    </div>
                `;
            }).join('');
            
            DOM.sentenceEditor.innerHTML = html;
            
            // Attach drag and drop event listeners
            attachDragListeners();
        }
        
        // Helper functions for template literal approach
        function handleSentenceFocus(element) {
            element.classList.add('editing');
            const editableSpan = element.querySelector('.editable-sentence-span');
            if (editableSpan) {
                editableSpan.dataset.originalContent = editableSpan.textContent;
                editableSpan.classList.add('editing');
            }
        }
        
        function handleSentenceBlur(element, index) {
            element.classList.remove('editing');
            const editableSpan = element.querySelector('.editable-sentence-span');
            if (editableSpan) {
                editableSpan.classList.remove('editing');
                const newText = editableSpan.textContent.trim();
                const originalText = editableSpan.dataset.originalContent.trim();
                if (newText !== originalText) {
                    if (currentSentences[index]) {
                        currentSentences[index].sentence = newText;
                        DOM.status.textContent = `Sentence ${index + 1} updated.`;
                        // Auto-regenerate on edit
                        regenerateSentence(index).then(() => {
                            if (currentTaskId) {
                                return recompileAudio();
                            }
                        }).catch(error => {
                            console.error("Auto-gen failed:", error);
                            DOM.status.textContent = "Auto-generation failed: " + error.message;
                        });
                    }
                }
                editableSpan.dataset.originalContent = newText;
            }
        }
        
        function handleSentenceKeydown(event, element) {
            if (event.key === 'Enter') {
                event.preventDefault();
                element.blur();
            } else if (event.key === 'Escape') {
                event.preventDefault();
                const editableSpan = element.querySelector('.editable-sentence-span');
                if (editableSpan) {
                    editableSpan.textContent = editableSpan.dataset.originalContent;
                    element.blur();
                }
            }
        }
        
        function focusSentence(index) {
            const sentenceDiv = DOM.sentenceEditor.querySelector(`.sentence[data-index="${index}"]`);
            if (sentenceDiv) {
                const editableSpan = sentenceDiv.querySelector('.editable-sentence-span');
                if (editableSpan) {
                    editableSpan.focus();
                    // Select all text
                    const range = document.createRange();
                    range.selectNodeContents(editableSpan);
                    const selection = window.getSelection();
                    selection.removeAllRanges();
                    selection.addRange(range);
                    editableSpan.classList.add('editing');
                }
            }
        }
        
        function attachDragListeners() {
            const sentences = DOM.sentenceEditor.querySelectorAll('.sentence');
            sentences.forEach(sentence => {
                sentence.addEventListener('dragstart', handleDragStart);
                sentence.addEventListener('dragover', handleDragOver);
                sentence.addEventListener('dragleave', handleDragLeave);
                sentence.addEventListener('dragend', handleDragEnd);
                sentence.addEventListener('drop', handleDrop);
                sentence.addEventListener('dragenter', (e) => e.preventDefault());
                sentence.addEventListener('dragover', (e) => e.preventDefault());
                sentence.addEventListener('drop', (e) => e.preventDefault());
                
                // Handle click to select sentence
                sentence.onclick = (e) => {
                    const index = parseInt(sentence.dataset.index);
                    if (e.target.closest('.editable-sentence-span')) {
                        e.target.classList.add('editing');
                        return;
                    }
                    if (e.target.classList.contains('sentence-number') || e.target.classList.contains('timestamp')) {
                        focusSentence(index);
                        return;
                    }
                    if (!e.target.closest('.sentence-controls')) {
                        toggleSentenceSelection(index);
                    }
                };
            });
        }
        
        function toggleSentenceSelection(index) {
            if (editingIndex === index) return; // Don't select while editing
            
            const sentenceDivs = document.querySelectorAll('.sentence');
            if (selectedSentences.has(index)) {
                selectedSentences.delete(index);
                sentenceDivs[index].classList.remove('selected');
            } else {
                selectedSentences.add(index);
                sentenceDivs[index].classList.add('selected');
            }
        }
        
        async function playSentence(index) {
            if (!currentTaskId) return alert('No active task');
            
            const playBtn = document.querySelector(`.sentence[data-index="${index}"] .sentence-btn`);
            
            // If this sentence is currently playing, stop it
            if (currentPlayingIndex === index && currentPlayingAudio) {
                stopCurrentAudio();
                return;
            }
            
            // Stop any currently playing audio
            if (currentPlayingAudio) {
                stopCurrentAudio();
            }
            
            try {
                // Update button to "Stop"
                playBtn.textContent = 'Stop';
                playBtn.style.background = '#f44336'; // Red background
                currentPlayingIndex = index;
                
                // Fetch the audio blob for the specific sentence
                const response = await fetch(`/play-sentence/${currentTaskId}/${index}`);
                if (response.ok) {
                    const audioBlob = await response.blob();
                    const audioUrl = URL.createObjectURL(audioBlob);

                    // Create a temporary audio element to play the sentence audio
                    currentPlayingAudio = new Audio(audioUrl);
                    
                    // Handle when audio ends
                    currentPlayingAudio.addEventListener('ended', () => {
                        resetPlayButton(index);
                        URL.revokeObjectURL(audioUrl);
                    });
                    
                    // Handle play errors
                    currentPlayingAudio.addEventListener('error', (e) => {
                        console.error('Error playing sentence audio:', e);
                        alert('Error playing sentence audio.');
                        resetPlayButton(index);
                        URL.revokeObjectURL(audioUrl);
                    });
                    
                    // Play the sentence audio
                    await currentPlayingAudio.play();

                } else {
                    const errorData = await response.json();
                    alert('Failed to play sentence audio: ' + (errorData.error || 'Unknown error'));
                }
            } catch (error) {
                console.error('Error fetching sentence audio:', error);
                alert('Error fetching sentence audio: ' + error.message);
            }
        }
        
        function toggleDragHandlers(sentenceDiv, enable) {
            if (enable) {
                // Enable drag handlers
                sentenceDiv.draggable = true;
                sentenceDiv.addEventListener('dragstart', handleDragStart);
                sentenceDiv.addEventListener('dragover', handleDragOver);
                sentenceDiv.addEventListener('dragleave', handleDragLeave);
                sentenceDiv.addEventListener('dragend', handleDragEnd);
                sentenceDiv.addEventListener('drop', handleDrop);
            } else {
                // Disable drag handlers
                sentenceDiv.draggable = false;
                sentenceDiv.removeEventListener('dragstart', handleDragStart);
                sentenceDiv.removeEventListener('dragover', handleDragOver);
                sentenceDiv.removeEventListener('dragleave', handleDragLeave);
                sentenceDiv.removeEventListener('dragend', handleDragEnd);
                sentenceDiv.removeEventListener('drop', handleDrop);
            }
        }

        async function generateSentence(index) {
            if (!currentSentences[index]) return;

            // --- FIX: Get text from the editable span BEFORE removing isNew ---
            const sentenceDiv = document.querySelector(`.sentence[data-index="${index}"]`);
            let sentenceText = '';
            if (sentenceDiv) {
                const editableSpan = sentenceDiv.querySelector('span:not(.sentence-number):not(.timestamp)');
                if (editableSpan) {
                    sentenceText = editableSpan.textContent.trim();
                    // Clear placeholder if it was used
                    if (sentenceText === 'Type your sentence here...') {
                        sentenceText = '';
                    }
                }
            }
            // If not found in DOM, fallback to stored sentence (less likely needed now)
            if (!sentenceText) {
                 sentenceText = currentSentences[index].sentence || '';
            }
            // --- END FIX ---

            // Remove the isNew flag
            delete currentSentences[index].isNew;

            // Update the sentence object with the text obtained above
            currentSentences[index].sentence = sentenceText; // <-- Use the text from the editor

            // Make sure we have text (fallback if somehow still empty)
            if (!currentSentences[index].sentence) {
                currentSentences[index].sentence = 'New sentence'; // Or handle empty case differently
            }
            
            // Make sure we have a valid sentence text
            if (!currentSentences[index].sentence) {
                currentSentences[index].sentence = 'New sentence';
            }
            
            // Get the current voice and speed settings
            const voice = document.getElementById('voiceSelect').value;
            const speed = parseFloat(document.getElementById('speedSlider').value);
            
            // Update the sentence with current settings
            currentSentences[index].voice = voice;
            currentSentences[index].speed = speed;
            
            try {
                updateStatus(`Generating audio for sentence...`);
                
                // Regenerate the audio
                await regenerateSentence(index);
                
                // Update the display to show the new index
                displaySentenceEditor();
                
                // Recompile the full audio
                if (currentTaskId) {
                    await recompileAudio();
                }
                
                updateStatus('Sentence generated successfully');
                
                // Scroll to the updated sentence
                const sentenceDivs = document.querySelectorAll('.sentence');
                if (sentenceDivs[index]) {
                    sentenceDivs[index].scrollIntoView({ behavior: 'smooth', block: 'center' });
                }
            } catch (error) {
                console.error('Error generating sentence:', error);
                updateStatus('Error generating sentence: ' + error.message);
            }
        }
        
        async function regenerateSelected() {
            if (selectedSentences.size === 0) return alert('Please select sentences to regenerate');
            if (!currentTaskId) return alert('No active task');
            
            const indices = Array.from(selectedSentences);
            
            // Get global defaults
            const globalVoice = document.getElementById('voiceSelect').value;
            const globalSpeed = parseFloat(document.getElementById('speedSlider').value);
            
            // Prepare sentence texts and individual voice/speed settings
            const sentenceTexts = [];
            const sentenceVoices = [];
            const sentenceSpeeds = [];
            
            // Process each selected sentence
            indices.forEach(index => {
                if (currentSentences[index]) {
                    const sentenceInfo = currentSentences[index];
                    
                    // Use stored voice/speed or fallback to global settings
                    const voice = sentenceInfo.voice || globalVoice;
                    const speed = (sentenceInfo.speed !== undefined && sentenceInfo.speed !== null)
                        ? sentenceInfo.speed 
                        : globalSpeed;
                    
                    // Update the sentence object with the values being used
                    currentSentences[index].voice = voice;
                    currentSentences[index].speed = speed;
                    
                    // Collect data for the request
                    sentenceTexts.push(sentenceInfo.sentence);
                    sentenceVoices.push(voice);
                    sentenceSpeeds.push(speed);
                }
            });
            
            updateStatus('Regenerating selected sentences...');
            
            try {
                const representativeVoice = sentenceVoices[0] || globalVoice;
                const representativeSpeed = sentenceSpeeds[0] || globalSpeed;
                
                const response = await fetch('/regenerate-sentences', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        task_id: currentTaskId, 
                        sentence_indices: indices,
                        sentence_texts: sentenceTexts,
                        voice: representativeVoice,
                        speed: representativeSpeed
                    })
                });

                if (!response.ok) throw new Error('Failed to regenerate sentences');
                
                const result = await response.json();
                if (result.success) {
                    // Update the UI for each regenerated sentence
                    indices.forEach((index, i) => {
                        if (result.updated_sentences && result.updated_sentences[i]) {
                            const updated = result.updated_sentences[i];
                            if (currentSentences[index]) {
                                currentSentences[index] = { ...currentSentences[index], ...updated };
                                updateSentenceDiv(index);
                            }
                        }
                    });
                    updateStatus('Selected sentences regenerated successfully');
                } else {
                    throw new Error(result.error || 'Failed to regenerate sentences');
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }

        async function regenerateSentence(index) {
            if (!currentTaskId) return alert('No active task');
            
            // Get sentence info or use empty object if not available
            const sentenceInfo = currentSentences[index] || {};
            
            // Always use current global settings for regeneration
            const voice = document.getElementById('voiceSelect').value;
            const speed = parseFloat(document.getElementById('speedSlider').value);
                
            // Update the sentence object with the new values being used
            if (currentSentences[index]) {
                currentSentences[index].voice = voice;
                currentSentences[index].speed = speed;
            }
            
            updateStatus(`Regenerating sentence ${index + 1}...`);
            
            try {
                const response = await fetch('/regenerate-sentences', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        task_id: currentTaskId, 
                        sentence_indices: [index],
                        sentence_texts: [currentSentences[index].sentence],
                        voice, 
                        speed 
                    })
                });
                
                const result = await response.json();
                if (result.success) {
                    if (result.updated_sentences && result.updated_sentences.length > 0) {
                        const updatedSentence = result.updated_sentences[0];
                        // Update only this specific sentence
                        currentSentences[index].sentence = updatedSentence.sentence;
                        currentSentences[index].start_time = updatedSentence.start_time;
                        currentSentences[index].end_time = updatedSentence.end_time;
                        currentSentences[index].voice = updatedSentence.voice;
                        currentSentences[index].speed = updatedSentence.speed;
                        
                        // Update only the specific sentence div instead of redisplaying entire editor
                        updateSentenceDiv(index);
                        updateStatus(`Sentence ${index + 1} regenerated successfully`);
                        playSentence(index);
                    }
                } else {
                    updateStatus('Regeneration failed: ' + result.error);
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }
        
        async function regenerateAll() {
            if (!currentTaskId) return alert('No active task');
            const voice = document.getElementById('voiceSelect').value;
            const speed = parseFloat(document.getElementById('speedSlider').value);
            updateStatus('Regenerating all sentences...');
            try {
                // --- FIX: Use current UI state (text, order) ---
                // Get current sentence texts and order from the UI/currentSentences
                const sentenceTexts = currentSentences.map(s => s.sentence || '');
                const sentenceOrder = currentSentences.map((_, index) => index); // Identity order for regeneration
                // --- END FIX ---
                const response = await fetch('/regenerate-all', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        task_id: currentTaskId,
                        voice,
                        speed,
                        // --- FIX: Pass actual current texts ---
                        sentence_texts: sentenceTexts, // Pass the texts currently in the UI
                        sentence_order: sentenceOrder  // Pass current sentence order to backend
                        // --- END FIX ---
                    })
                });
                const result = await response.json();
                if (result.success) {
                    pollProgress();
                } else {
                    updateStatus('Regeneration failed: ' + result.error);
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }
        
        async function pollProgress() {
            if (!currentTaskId) return;
            
            try {
                const response = await fetch(`/progress/${currentTaskId}`);
                const result = await response.json();
                
                DOM.progressBar.style.width = result.progress + '%';
                DOM.status.textContent = result.status;
                
                if (result.status === 'completed') {
                    DOM.audioPlayer.src = `/download/${currentTaskId}`;
                    // Auto-play when ready
                    DOM.audioPlayer.play().catch(e => console.log('Autoplay prevented:', e));
                } else if (result.status !== 'failed') {
                    setTimeout(pollProgress, 1000);
                }
            } catch (error) {
                DOM.status.textContent = 'Error checking progress: ' + error.message;
            }
        }
        
        function playAudio() {
            if (DOM.audioPlayer.src) {
                DOM.audioPlayer.play();
            } else {
                alert('No audio available');
            }
        }
        
        function downloadAudio() {
            if (!currentTaskId) return alert('No audio to download');
            window.open(`/download/${currentTaskId}`, '_blank');
        }
        
        async function recompileAudio() {
            if (!currentTaskId) return alert('No active task to recompile');
            
            updateStatus('Recompiling audio...');
            try {
                const response = await fetch(`/recompile-audio/${currentTaskId}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        sentence_texts: currentSentences.map(s => s.sentence || ''),
                        // Send the current order - backend will reorder existing audio chunks
                        sentence_count: currentSentences.length
                    })
                });
                const result = await response.json();
                if (result.success) {
                    updateStatus('Recompilation complete. Audio is ready.');
                    const audioPlayer = document.getElementById('audioPlayer');
                    audioPlayer.src = `/download/${currentTaskId}?t=${new Date().getTime()}`;
                    audioPlayer.play().catch(e => console.log('Autoplay prevented:', e));
                } else {
                    updateStatus('Recompilation failed: ' + result.error);
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }

        function clearAll() {
            currentSentences = [];
            selectedSentences.clear();
            currentTaskId = null;
            editingIndex = -1;
            sentenceAudios.clear();
            DOM.sentenceEditor.innerHTML = '';
            DOM.audioPlayer.src = '';
            DOM.status.textContent = 'Cleared';
            DOM.progressBar.style.width = '0%';
        }

        function addNewSentence() {
            let insertIndex = currentSentences.length; // Default to end
            
            // If there are selected sentences, insert after the last selected one
            if (selectedSentences.size > 0) {
                const indices = Array.from(selectedSentences).sort((a, b) => a - b);
                insertIndex = Math.max(...indices) + 1;
            }
            
            const newSentence = {
                sentence: '',
                audio: null,
                start_time: 0,
                end_time: 0,
                voice: document.getElementById('voiceSelect').value,
                speed: parseFloat(document.getElementById('speedSlider').value),
                isNew: true
            };
            
            currentSentences.splice(insertIndex, 0, newSentence);
            
            // Update selected sentences indices (shift up any that were at or after insert index)
            const newSelectedSentences = new Set();
            selectedSentences.forEach(selectedIndex => {
                if (selectedIndex < insertIndex) {
                    newSelectedSentences.add(selectedIndex);
                } else {
                    newSelectedSentences.add(selectedIndex + 1);
                }
            });
            selectedSentences = newSelectedSentences;
            
            displaySentenceEditor();
            
            // Focus the new sentence for editing after a short delay to ensure DOM is updated
            setTimeout(() => {
                const newSentenceElement = document.querySelector(`.sentence[data-index="${insertIndex}"]`);
                if (newSentenceElement) {
                    const editableSpan = newSentenceElement.querySelector('.editable-sentence-span');
                    if (editableSpan) {
                        // Focus the editable span
                        editableSpan.focus();
                        // Select all text for easier editing
                        const range = document.createRange();
                        range.selectNodeContents(editableSpan);
                        const selection = window.getSelection();
                        selection.removeAllRanges();
                        selection.addRange(range);
                        editableSpan.classList.add('editing');
                        
                        // Set placeholder text if empty
                        if (!editableSpan.textContent) {
                            editableSpan.textContent = 'Type your sentence here...';
                            editableSpan.style.color = '#999';
                            // Clear placeholder on first focus
                            const handler = function() {
                                if (editableSpan.textContent === 'Type your sentence here...') {
                                    editableSpan.textContent = '';
                                    editableSpan.style.color = '';
                                }
                                editableSpan.removeEventListener('focus', handler);
                            };
                            editableSpan.addEventListener('focus', handler);
                        }
                    }
                }
            }, 100);
        }
        
        function editSentence(index) {
            // This function is kept for backward compatibility but is now a no-op
            // since we're using contenteditable spans directly
            console.log('editSentence called, but using contenteditable spans now');
        }
        
        function deleteSentence(index) {
            if (currentSentences.length <= 1) {
                alert('Cannot delete the last sentence');
                return;
            }
            
            if (confirm(`Delete sentence ${index + 1}?`)) {
                // Remove the sentence
                currentSentences.splice(index, 1);
                
                // Update selected sentences indices (shift down any that were after deleted index)
                const newSelectedSentences = new Set();
                selectedSentences.forEach(selectedIndex => {
                    if (selectedIndex < index) {
                        newSelectedSentences.add(selectedIndex);
                    } else if (selectedIndex > index) {
                        newSelectedSentences.add(selectedIndex - 1);
                    }
                    // Skip the deleted index
                });
                selectedSentences = newSelectedSentences;
                
                displaySentenceEditor();
                
                // If we have an active task, recompile the audio
                if (currentTaskId) {
                    recompileAudio();
                }
            }
        }
        
        function updateSentenceIndices() {
            // This function ensures all sentences have sequential indices
            currentSentences.forEach((sentence, index) => {
                // Update any internal index references if needed
                sentence.index = index;
            });
            
            // Update the UI to reflect the new indices
            displaySentenceEditor();
        }
        
        // Update the handleDragEnd function to properly update indices
        function handleDragEnd(e) {
            e.preventDefault();
            
            // Remove drag-related classes
            const sentences = document.querySelectorAll('.sentence');
            sentences.forEach(s => {
                s.classList.remove('dragging', 'over-top', 'over-bottom');
            });
            
            // Update the sentence order in currentSentences based on the new DOM order
            const newOrder = [];
            const sentenceDivs = document.querySelectorAll('.sentence');
            
            sentenceDivs.forEach((div, newIndex) => {
                const oldIndex = parseInt(div.dataset.index);
                if (!isNaN(oldIndex) && currentSentences[oldIndex]) {
                    newOrder.push(currentSentences[oldIndex]);
                }
            });
            
            // Update currentSentences with the new order
            currentSentences.length = 0;
            currentSentences.push(...newOrder);
            
            // Update indices
            updateSentenceIndices();
            
            // Update the server with the new order if we have a task ID
            if (currentTaskId) {
                updateSentenceOrder();
            }
        }
        
        // --- FIXED updateSentenceOrder ---
        async function updateSentenceOrder() {
            if (!currentTaskId) {
                console.warn("updateSentenceOrder called without currentTaskId");
                return;
            }
            try {
                // --- FIX: Send the correct data format ---
                // Get the current order of indices from the DOM elements.
                // This reflects the user's drag-and-drop reordering.
                const editor = document.getElementById('sentenceEditor');
                const newOrderIndices = Array.from(editor.children).map(el => parseInt(el.dataset.index));

                // Send ONLY the array of indices representing the new order.
                const response = await fetch(`/update-sentence-order/${currentTaskId}`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(newOrderIndices) // Send the array directly
                });
                // --- END FIX ---

                if (!response.ok) {
                    const errorData = await response.json().catch(() => ({}));
                    throw new Error(errorData.error || `HTTP error! status: ${response.status}`);
                }
                const result = await response.json();
                if (result.success) {
                    updateStatus('Sentence order updated on server.');
                    // Optional: Trigger a recompile here if desired immediately after DnD?
                    // await recompileAudio();
                } else {
                    throw new Error(result.error || 'Failed to update sentence order');
                }
            } catch (error) {
                console.error('Error updating sentence order with backend:', error);
                updateStatus('Error updating sentence order: ' + error.message);
                // Depending on requirements, you might want to revert the UI here
                // displaySentenceEditor(); // Re-render to potentially show old order
            }
        }
        // --- END FIXED updateSentenceOrder ---


        // Text preprocessing functionality
        let preprocessTaskId = null;

        // Initialize preprocessing dropdowns on page load
        window.addEventListener('DOMContentLoaded', () => {
            // ... existing DOMContentLoaded code ...
            
            // Initialize preprocessing provider and models
            updatePreprocessModels();
        });

        async function updatePreprocessModels() {
            const provider = document.getElementById('preprocessProvider').value;
            const modelSelect = document.getElementById('preprocessModel');
            const apiKeyInput = document.getElementById('preprocessApiKey');
            
            modelSelect.innerHTML = '<option value="">Loading models...</option>';
            
            if (provider === 'groq') {
                apiKeyInput.style.display = 'inline-block';
                apiKeyInput.placeholder = 'Enter GROQ API Key';
                
                // Use the same API key from the main interface if available
                const mainApiKey = currentApiKey || '';
                if (mainApiKey) {
                    apiKeyInput.value = mainApiKey;
                    await loadGroqModelsForPreprocess(mainApiKey);
                } else {
                    modelSelect.innerHTML = '<option value="">Enter API key first</option>';
                }
                
                // Update models when API key is entered
                apiKeyInput.addEventListener('input', async (e) => {
                    const key = e.target.value.trim();
                    if (key.length > 20) { // Basic validation
                        await loadGroqModelsForPreprocess(key);
                    }
                });
                
            } else {
                apiKeyInput.style.display = 'none';
                await loadOllamaModelsForPreprocess();
            }
        }

        async function loadGroqModelsForPreprocess(apiKey) {
            const modelSelect = document.getElementById('preprocessModel');
            
            try {
                const response = await fetch('https://api.groq.com/openai/v1/models', {
                    headers: {
                        'Authorization': `Bearer ${apiKey}`,
                        'Content-Type': 'application/json'
                    }
                });

                if (!response.ok) {
                    throw new Error('Failed to fetch models');
                }
                
                const data = await response.json();
                const models = data.data.map(model => model.id);
                
                modelSelect.innerHTML = models.map(model => 
                    `<option value="${model}">${model}</option>`
                ).join('') || '<option value="">No models available</option>';
                
                // Select a good default model for text processing
                const preferredModels = ['llama3-70b-8192', 'llama3-8b-8192', 'mixtral-8x7b-32768'];
                for (const preferred of preferredModels) {
                    if (models.includes(preferred)) {
                        modelSelect.value = preferred;
                        break;
                    }
                }
                
            } catch (error) {
                console.error('Error fetching GROQ models for preprocessing:', error);
                modelSelect.innerHTML = '<option value="">Error loading models</option>';
            }
        }

        async function loadOllamaModelsForPreprocess() {
            const modelSelect = document.getElementById('preprocessModel');
            
            try {
                const response = await fetch('/proxy/ollama/tags');
                const data = await response.json();
                const models = data.models.map(model => model.name);
                
                modelSelect.innerHTML = models.map(model => 
                    `<option value="${model}">${model}</option>`
                ).join('');
                
                // Select a good default model for text processing
                const preferredModels = ['llama3', 'llama2', 'mistral'];
                for (const preferred of preferredModels) {
                    const foundModel = models.find(m => m.includes(preferred));
                    if (foundModel) {
                        modelSelect.value = foundModel;
                        break;
                    }
                }
                
            } catch (error) {
                console.error('Error fetching Ollama models for preprocessing:', error);
                modelSelect.innerHTML = '<option value="">Error loading models</option>';
            }
        }

        async function TextFormatting() {
            const text = document.getElementById('textInput').value.trim();
            if (!text) return alert('Please enter some text to preprocess');
            
            const provider = document.getElementById('preprocessProvider').value;
            const model = document.getElementById('preprocessModel').value;
            const apiKey = document.getElementById('preprocessApiKey').value.trim();
            
            if (!model) {
                return alert('Please select a model');
            }
            
            if (provider === 'groq' && !apiKey) {
                return alert('Please enter GROQ API key');
            }
            
            updateStatus('Starting text preprocessing...');
            
            try {
                const response = await fetch('/preprocess-text', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, provider, model, api_key: apiKey })
                });
                
                const result = await response.json();
                if (result.success) {
                    preprocessTaskId = result.task_id;
                    pollPreprocessProgress();
                } else {
                    updateStatus('Preprocessing failed: ' + result.error);
                }
            } catch (error) {
                updateStatus('Error: ' + error.message);
            }
        }

        async function pollPreprocessProgress() {
            if (!preprocessTaskId) return;
            
            try {
                const response = await fetch(`/preprocess-progress/${preprocessTaskId}`);
                const result = await response.json();
                
                updateProgress(result.progress);
                updateStatus(`Preprocessing: ${result.progress}%`);
                
                if (result.status === 'completed') {
                    document.getElementById('textInput').value = result.final_text;
                    updateStatus('Text preprocessing completed successfully');
                    updateProgress(0); // Reset progress bar
                    preprocessTaskId = null;
                } else if (result.status === 'failed') {
                    updateStatus('Preprocessing failed: ' + result.error);
                    updateProgress(0); // Reset progress bar
                    preprocessTaskId = null;
                } else {
                    setTimeout(pollPreprocessProgress, 1000);
                }
            } catch (error) {
                updateStatus('Error checking preprocessing progress: ' + error.message);
                preprocessTaskId = null;
            }
        }
    </script>
</body>
</html>
"""

@app.route('/proxy/ollama/tags')
def proxy_ollama_tags():
    """Proxy Ollama API to bypass CORS"""
    try:
        response = requests.get('http://localhost:11434/api/tags', timeout=10)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/transcribe', methods=['POST'])
def transcribe():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        # Save uploaded file
        file_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}_{file.filename}")
        file.save(file_path)
        
        # Transcribe with sentences
        sentences_with_timestamps = transcribe_audio_with_sentences(file_path)
        
        # Extract full text
        full_text = ' '.join([s['sentence'] for s in sentences_with_timestamps])
        
        # Clean up
        os.remove(file_path)
        
        return jsonify({
            'success': True,
            'text': full_text,
            'sentences': sentences_with_timestamps,
            'duration': sentences_with_timestamps[-1]['end_time'] if sentences_with_timestamps else 0
        })
        
    except Exception as e:
        app.logger.error(f"Transcription error: {e}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/preprocess-text', methods=['POST'])
def preprocess_text():
    """Preprocess text using AI models to format and correct grammar"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        provider = data.get('provider', 'ollama')
        model = data.get('model', '')
        api_key = data.get('api_key', '')
        
        if not text:
            return jsonify({'success': False, 'error': 'No text provided'})
        if not model:
            return jsonify({'success': False, 'error': 'No model specified'})
            
        # Create preprocessing task
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            'status': 'processing',
            'progress': 0,
            'original_text': text,
            'processed_chunks': [],
            'final_text': '',
            'provider': provider,
            'model': model,
            'api_key': api_key
        }
        
        # Start preprocessing in background
        import threading
        thread = threading.Thread(target=process_text_chunks, args=(task_id, text, provider, model, api_key))
        thread.daemon = True
        thread.start()
        
        return jsonify({'success': True, 'task_id': task_id})
        
    except Exception as e:
        app.logger.error(f"Text preprocessing error: {e}")
        return jsonify({'success': False, 'error': str(e)})

def process_text_chunks(task_id, text, provider, model, api_key):
    """Process text in chunks using AI models"""
    try:
        task = tasks[task_id]
        
        # Split text into chunks (approximately 3600 tokens = ~2700 words)
        words = text.split()
        chunk_size = 2700  # Conservative estimate for token limit
        chunks = [' '.join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]
        
        task['total_chunks'] = len(chunks)
        processed_chunks = []
        
        formatting_prompt = """Please format and correct the following text:
- Fix grammar and spelling errors
- Improve sentence structure and flow
- Ensure proper punctuation
- Make it suitable for text-to-speech conversion
- Keep the original meaning intact
- Return only the corrected text without any additional comments

Text to format:
"""
        
        for i, chunk in enumerate(chunks):
            try:
                if provider == 'groq':
                    processed_chunk = call_groq_api(formatting_prompt + chunk, model, api_key)
                else:
                    processed_chunk = call_ollama_api(formatting_prompt + chunk, model)
                
                processed_chunks.append(processed_chunk)
                task['processed_chunks'] = processed_chunks
                task['progress'] = int((i + 1) / len(chunks) * 100)
                
            except Exception as e:
                app.logger.error(f"Error processing chunk {i}: {e}")
                task['status'] = 'failed'
                task['error'] = f"Failed at chunk {i+1}: {str(e)}"
                return
        
        # Combine all processed chunks
        final_text = ' '.join(processed_chunks)
        task['final_text'] = final_text
        task['status'] = 'completed'
        task['progress'] = 100
        
    except Exception as e:
        app.logger.error(f"Text processing error: {e}")
        task['status'] = 'failed'
        task['error'] = str(e)

def call_groq_api(prompt, model, api_key):
    """Call GROQ API for text processing"""
    import requests
    
    response = requests.post(
        'https://api.groq.com/openai/v1/chat/completions',
        headers={
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        },
        json={
            'model': model,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0.3,
            'max_tokens': 4000
        }
    )
    
    if not response.ok:
        raise Exception(f'GROQ API error: {response.status_code}')
    
    return response.json()['choices'][0]['message']['content']

def call_ollama_api(prompt, model):
    """Call Ollama API for text processing"""
    import requests
    
    response = requests.post(
        'http://localhost:11434/api/generate',
        json={
            'model': model,
            'prompt': prompt,
            'stream': False,
            'options': {'temperature': 0.3}
        }
    )
    
    if not response.ok:
        raise Exception(f'Ollama API error: {response.status_code}')
    
    return response.json()['response']

def process_ai_request(task_id, text, user_prompt, provider, model, api_key):
    """Process AI request with user's custom prompt"""
    try:
        task = tasks[task_id]
        
        # Create the full prompt: user's question + the text
        full_prompt = f"{user_prompt}\n\nText:\n{text}"
        
        task['progress'] = 50  # Update progress
        
        try:
            if provider == 'groq':
                ai_response = call_groq_api(full_prompt, model, api_key)
            else:
                ai_response = call_ollama_api(full_prompt, model)
            
            task['final_text'] = ai_response
            task['status'] = 'completed'
            task['progress'] = 100
            
        except Exception as e:
            app.logger.error(f"Error processing AI request: {e}")
            task['status'] = 'failed'
            task['error'] = f"AI processing failed: {str(e)}"
            return
        
    except Exception as e:
        app.logger.error(f"AI request processing error: {e}")
        task['status'] = 'failed'
        task['error'] = str(e)

@app.route('/preprocess-progress/<task_id>')
def get_preprocess_progress(task_id):
    """Get preprocessing progress"""
    if task_id not in tasks:
        return jsonify({'status': 'not_found', 'progress': 0}), 404
    
    task = tasks[task_id]
    response_data = {
        'status': task['status'],
        'progress': task['progress']
    }
    
    if task['status'] == 'completed':
        response_data['final_text'] = task['final_text']
    elif task['status'] == 'failed':
        response_data['error'] = task.get('error', 'Unknown error')
    
    return jsonify(response_data)

@app.route('/ask-ai', methods=['POST'])
def ask_ai():
    """Ask AI a question about the text"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        prompt_instruction = data.get('prompt', '').strip()
        provider = data.get('provider', 'ollama')
        model = data.get('model', '')
        api_key = data.get('api_key', '')

        if not text:
            return jsonify({'success': False, 'error': 'No text provided'})
        if not prompt_instruction:
            return jsonify({'success': False, 'error': 'No AI prompt/question provided'})
        if not model:
            return jsonify({'success': False, 'error': 'No model specified'})

        # Create AI task
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            'status': 'processing',
            'progress': 0,
            'original_text': text,
            'user_prompt': prompt_instruction,
            'final_text': '',
            'provider': provider,
            'model': model,
            'api_key': api_key
        }

        # Start AI processing in background
        import threading
        thread = threading.Thread(target=process_ai_request, args=(task_id, text, prompt_instruction, provider, model, api_key))
        thread.daemon = True
        thread.start()

        return jsonify({
            'success': True,
            'task_id': task_id
        })
    except Exception as e:
        app.logger.error(f"Ask AI error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/ai-progress/<task_id>')
def get_ai_progress(task_id):
    """Get AI processing progress"""
    if task_id not in tasks:
        return jsonify({'status': 'not_found', 'progress': 0}), 404
    
    task = tasks[task_id]
    response_data = {
        'status': task['status'],
        'progress': task['progress']
    }
    
    if task['status'] == 'completed':
        response_data['final_text'] = task['final_text']
    elif task['status'] == 'failed':
        response_data['error'] = task.get('error', 'Unknown error')
    
    return jsonify(response_data)

@app.route('/generate-speech', methods=['POST'])
def generate_speech():
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        voice = data.get('voice', 'af_heart')
        speed = data.get('speed', 1.0)
        if not text:
            return jsonify({'success': False, 'error': 'No text provided'})
        task_id = str(uuid.uuid4())
        sentences = split_into_sentences(text)

        # --- FIX: Initialize task with 'sentence' holding the current text ---
        tasks[task_id] = {
            'status': 'processing',
            'progress': 0,
            'sentences': [{'sentence': sentence, 'audio': None} for sentence in sentences], # Store current text in 'sentence'
            'voice': voice,
            'speed': speed,
            'combined_audio': None,
            'output_path': None
        }
        # ---

        # Generate audio for each sentence
        sentence_audios = []
        for i, sentence in enumerate(sentences): # Use the sentence text from the list
            audio = generate_sentence_audio(sentence, voice, speed)
            sentence_audios.append(audio)
            tasks[task_id]['sentences'][i]['audio'] = audio # Store audio
            tasks[task_id]['progress'] = int((i + 1) / len(sentences) * 100)

        # Combine all sentence audios
        combined_audio = combine_sentence_audios(sentence_audios)
        tasks[task_id]['combined_audio'] = combined_audio

        # Save combined audio to file
        output_path = os.path.join(temp_dir, f"{task_id}_output.wav")
        sf.write(output_path, combined_audio, 22050)
        tasks[task_id]['output_path'] = output_path
        tasks[task_id]['status'] = 'completed'

        # --- FIX: Return the current sentence text in the response ---
        return jsonify({
            'success': True,
            'task_id': task_id,
            'sentences': [{'sentence': sentence_info['sentence']} for sentence_info in tasks[task_id]['sentences']] # Return current text
        })
        # ---
    except Exception as e:
        app.logger.error(f"Speech generation error: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/regenerate-sentences', methods=['POST'])
def regenerate_sentences():
    try:
        data = request.get_json()
        task_id = data.get('task_id')
        sentence_indices = data.get('sentence_indices', [])
        voice = data.get('voice', 'af_heart')
        speed = data.get('speed', 1.0)
        if task_id not in tasks:
            return jsonify({'success': False, 'error': 'Task not found'})
        task = tasks[task_id]
        task['status'] = 'processing'
        
        # Get the sentence texts from the request if provided, otherwise use existing text
        sentence_texts = data.get('sentence_texts', [])
        
        # Regenerate selected sentences
        for idx, i in enumerate(sentence_indices):
            if 0 <= i < len(task['sentences']):
                sentence_info = task['sentences'][i]
                
                # Use the provided text if available, otherwise fall back to existing text
                sentence_text = sentence_texts[idx] if idx < len(sentence_texts) else sentence_info.get('sentence', '')
                # Update the sentence text in the task to ensure consistency (ALWAYS do this)
                sentence_info['sentence'] = sentence_text
                # Generate new audio if there's text, otherwise clear the audio
                if sentence_text:
                    new_audio = generate_sentence_audio(sentence_text, voice, speed)
                else:
                    # Handle empty sentence: Generate silence or clear audio
                    # Option 1: Generate a short silence (e.g., 0.1 seconds)
                    silence_duration_seconds = 0.1
                    silence_samples = int(silence_duration_seconds * 22050) # Assuming 22050 Hz sample rate
                    new_audio = np.zeros(silence_samples, dtype=np.float32)
                    # Option 2: Use None or an empty array to represent no audio
                    # new_audio = np.array([]) # or new_audio = None
                sentence_info['audio'] = new_audio

        # Recombine all audios (using potentially updated sentence audios)
        sentence_audios = [s['audio'] for s in task['sentences'] if s['audio'] is not None]
        task['combined_audio'] = combine_sentence_audios(sentence_audios)

        # Save combined audio to file
        output_path = os.path.join(temp_dir, f"{task_id}_output.wav")
        sf.write(output_path, task['combined_audio'], 22050)
        task['output_path'] = output_path
        task['status'] = 'completed'
        task['progress'] = 100
        # ---

        # Return only the updated sentences that were actually regenerated
        updated_sentences = []
        for idx, i in enumerate(sentence_indices):
            if 0 <= i < len(task['sentences']):
                sentence_info = task['sentences'][i]
                updated_sentences.append({
                    'sentence': sentence_info['sentence'], 
                    'start_time': sentence_info.get('start_time', 0), 
                    'end_time': sentence_info.get('end_time', 0),
                    'voice': voice,
                    'speed': speed
                })

        return jsonify({
            'success': True,
            'updated_sentences': updated_sentences
        })

    except Exception as e:
        app.logger.error(f"Sentence regeneration error: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/regenerate-all', methods=['POST'])
def regenerate_all():
    try:
        data = request.get_json()
        task_id = data.get('task_id')
        voice = data.get('voice', 'af_heart')
        speed = data.get('speed', 1.0)
        sentence_order = data.get('sentence_order')  # Get the current sentence order from frontend
        # --- FIX: Accept sentence texts from frontend ---
        sentence_texts = data.get('sentence_texts')
        # --- END FIX ---

        if task_id not in tasks:
            return jsonify({'success': False, 'error': 'Task not found'})

        task = tasks[task_id]
        # Update task status and settings
        task['status'] = 'processing'
        task['voice'] = voice
        task['speed'] = speed

        # If sentence_order is provided, reorder the sentences before regeneration
        if sentence_order and len(sentence_order) == len(task['sentences']):
            task['sentences'] = [task['sentences'][i] for i in sentence_order]

        # --- FIX: Update sentence texts if provided ---
        if sentence_texts is not None:
            if len(sentence_texts) == len(task['sentences']):
                for i, text in enumerate(sentence_texts):
                    task['sentences'][i]['sentence'] = text # Update text
            else:
                 app.logger.warning("Mismatch between provided sentence_texts length and reordered task sentences length during regenerate-all.")
        # --- END FIX ---

        # Regenerate all sentences while preserving any edits (now including updated text)
        sentence_audios = []
        for i, sentence_info in enumerate(task['sentences']):
            # Use the current sentence text (which might have been edited or updated)
            sentence_text = sentence_info.get('sentence', '')  # Get current text
            if sentence_text:  # Check if text exists
                new_audio = generate_sentence_audio(sentence_text, voice, speed)
                sentence_info['audio'] = new_audio
                sentence_audios.append(new_audio)
            else:
                # For empty sentences, store None in both the sentence info and audio list
                # to maintain alignment between the two data structures
                sentence_info['audio'] = None
                sentence_audios.append(None)
            task['progress'] = int((i + 1) / len(task['sentences']) * 100)

        # Recombine (using potentially updated sentence audios)
        task['combined_audio'] = combine_sentence_audios(sentence_audios)
        # Save combined audio to file
        output_path = os.path.join(temp_dir, f"{task_id}_output.wav")
        sf.write(output_path, task['combined_audio'], 22050)
        task['output_path'] = output_path
        task['status'] = 'completed'
        return jsonify({'success': True})
    except Exception as e:
        app.logger.error(f"Full regeneration error: {e}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/progress/<task_id>')
def get_progress(task_id):
    if task_id not in tasks:
        return jsonify({'status': 'not_found', 'progress': 0}), 404
    
    task = tasks[task_id]
    return jsonify({
        'status': task['status'],
        'progress': task['progress']
    })

@app.route('/play-sentence/<task_id>/<int:sentence_index>')
def play_sentence(task_id, sentence_index):
    if task_id not in tasks:
        return jsonify({'error': 'Task not found'}), 404
    
    task = tasks[task_id]
    if sentence_index >= len(task['sentences']) or sentence_index < 0:
        return jsonify({'error': 'Invalid sentence index'}), 400
    
    sentence_audio = task['sentences'][sentence_index]['audio']
    if sentence_audio is None:
        return jsonify({'error': 'Sentence audio not available'}), 404
    
    # Create WAV file in memory
    output_buffer = io.BytesIO()
    sf.write(output_buffer, sentence_audio, 22050, format='wav')
    output_buffer.seek(0)
    
    return send_file(output_buffer, mimetype='audio/wav')

@app.route('/update-sentence-order/<task_id>', methods=['POST'])
def update_sentence_order(task_id):
    """Update the order of sentences in the task."""
    if task_id not in tasks:
        return jsonify({'success': False, 'error': 'Task not found'}), 404

    try:
        # --- FIX: Expect a list of integers directly ---
        # sentence_order = request.get_json().get('sentence_order') # OLD way
        sentence_order = request.get_json() # NEW way: Get the list directly
        # --- END FIX ---

        # Validate input: Check if it's a list
        if not isinstance(sentence_order, list):
             return jsonify({'success': False, 'error': 'Invalid data format. Expected a list of indices.'}), 400

        task = tasks[task_id]
        current_sentences = task.get('sentences', [])

        # Validate the sentence order: Check length and contents
        if len(sentence_order) != len(current_sentences):
            return jsonify({'success': False, 'error': f'Invalid sentence order length. Expected {len(current_sentences)}, got {len(sentence_order)}.'}), 400

        # Check if all elements are integers within the valid range
        expected_indices = set(range(len(current_sentences)))
        received_indices = set()
        for item in sentence_order:
            if not isinstance(item, int) or item < 0 or item >= len(current_sentences):
                return jsonify({'success': False, 'error': f'Invalid index in order list: {item}. Indices must be integers between 0 and {len(current_sentences) - 1}.'}), 400
            received_indices.add(item)

        # Check if it's a valid permutation (contains each index exactly once)
        if received_indices != expected_indices:
             return jsonify({'success': False, 'error': 'Invalid sentence order. Indices must form a valid permutation.'}), 400

        # --- Reorder the sentences ---
        reordered_sentences = [current_sentences[i] for i in sentence_order]
        task['sentences'] = reordered_sentences
        # --- END Reorder ---

        # Recompile the audio with the new order
        try:
            sentence_audios = [s.get('audio') for s in reordered_sentences if s.get('audio') is not None and len(s.get('audio')) > 0]
            if sentence_audios:
                task['combined_audio'] = combine_sentence_audios(sentence_audios)
                output_path = os.path.join(temp_dir, f"{task_id}_output.wav")
                sf.write(output_path, task['combined_audio'], 22050) # Assuming 22050 Hz sample rate
                task['output_path'] = output_path
                task['status'] = 'completed' # Update status after successful recompile
            else:
                 # Handle case where no audio data is available
                 task['combined_audio'] = np.array([]) # Or None
                 task['output_path'] = None
                 # Decide if status should be 'completed' or something else if no audio
                 task['status'] = 'completed' # Assuming recompile step is done, even if silent
        except Exception as e:
            app.logger.error(f"Error recompiling audio after reorder: {e}")
            # Decide: Return error here, or just log and continue?
            # Returning an error might prevent the order update from being saved.
            # Let's log the error but still consider the order update successful.
            # The audio file might be broken, but the order is correct.
            # Optionally, you could set status to 'error_audio' or similar.
            # For now, let's proceed but log the audio error.
            # return jsonify({'success': False, 'error': 'Failed to recompile audio after reorder'}), 500

        return jsonify({'success': True, 'message': 'Sentence order updated and audio recompiled.'})

    except ValueError as e: # Catch specific value errors during validation
        app.logger.error(f"Value error in update_sentence_order: {e}")
        return jsonify({'success': False, 'error': f'Invalid data: {str(e)}'}), 400
    except Exception as e:
        app.logger.error(f"Unexpected error in update_sentence_order: {e}", exc_info=True) # Log full traceback
        return jsonify({'success': False, 'error': 'An internal server error occurred.'}), 500

# Add this import at the top if not already present
# import time

@app.route('/recompile-audio/<task_id>', methods=['POST'])
def recompile_audio(task_id):
    if task_id not in tasks:
        return jsonify({'success': False, 'error': 'Task not found'}), 404
    
    data = request.get_json()
    task = tasks[task_id]
    
    sentence_texts = data.get('sentence_texts', [])
    
    # Generate audio for each sentence in the current order
    sentence_audios = []
    for i, text in enumerate(sentence_texts):
        if text.strip():  # Only if text exists
            # Generate new audio for this text
            audio = generate_sentence_audio(
                text, 
                task.get('voice', 'af_heart'),
                task.get('speed', 1.0)
            )
            sentence_audios.append(audio)
        else:
            sentence_audios.append(None)
    
    # Combine and save
    combined_audio = combine_sentence_audios(sentence_audios)
    output_path = os.path.join(temp_dir, f"{task_id}_output.wav")
    sf.write(output_path, combined_audio, 22050)
    task['output_path'] = output_path
    
    return jsonify({'success': True})



@app.route('/download/<task_id>')
def download_audio(task_id):
    if task_id not in tasks:
        return jsonify({'error': 'Audio not available'}), 404
    
    task = tasks[task_id]
    
    # Try to serve from file first
    if task.get('output_path') and os.path.exists(task['output_path']):
        return send_file(task['output_path'], mimetype='audio/wav', as_attachment=True, download_name='speech.wav')
    
    # Fallback to in-memory audio
    if task['combined_audio'] is None:
        return jsonify({'error': 'Audio not available'}), 404
    
    # Create WAV file in memory
    output_buffer = io.BytesIO()
    sf.write(output_buffer, task['combined_audio'], 22050, format='wav')
    output_buffer.seek(0)
    
    return send_file(output_buffer, mimetype='audio/wav', as_attachment=True, download_name='speech.wav')

if __name__ == '__main__':
    init_models()
    app.run(host='0.0.0.0', port=8008, debug=False)