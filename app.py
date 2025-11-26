from flask import Flask, render_template, request, jsonify, send_file, url_for
import os
import json
import time
from datetime import datetime
from werkzeug.utils import secure_filename
import logging

from config import Config
from audio_extractor import AudioExtractor
from transcriber import Transcriber
from summarizer import Summarizer
from sentiment_analyzer import SentimentAnalyzer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)
Config.init_app()

# Initialize processors (lazy loading)
audio_extractor = None
transcriber = None
summarizer = None
sentiment_analyzer = None

def get_audio_extractor():
    """Lazy load audio extractor"""
    global audio_extractor
    if audio_extractor is None:
        audio_extractor = AudioExtractor(
            sample_rate=Config.SAMPLE_RATE,
            audio_format=Config.AUDIO_FORMAT
        )
    return audio_extractor

def get_transcriber():
    """Lazy load transcriber"""
    global transcriber
    if transcriber is None:
        transcriber = Transcriber(
            model_size=Config.WHISPER_MODEL,
            device=Config.DEVICE
        )
    return transcriber

def get_sentiment_analyzer():
    """Lazy load sentiment analyzer"""
    global sentiment_analyzer
    if sentiment_analyzer is None and Config.ENABLE_SENTIMENT_PRESERVATION:
        sentiment_analyzer = SentimentAnalyzer(
            model_name=Config.SENTIMENT_MODEL,
            device=Config.DEVICE
        )
    return sentiment_analyzer

def get_summarizer():
    """Lazy load summarizer"""
    global summarizer
    if summarizer is None:
        # Pass sentiment analyzer if enabled
        sent_analyzer = get_sentiment_analyzer() if Config.ENABLE_SENTIMENT_PRESERVATION else None
        summarizer = Summarizer(
            model_name=Config.SUMMARIZATION_MODEL,
            device=Config.DEVICE,
            sentiment_analyzer=sent_analyzer
        )
    return summarizer

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html', device=Config.DEVICE)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and processing"""
    try:
        # Check if file is present
        if 'video' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['video']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: mp4, avi, mov, mkv, webm'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        video_path = os.path.join(Config.UPLOAD_FOLDER, filename)
        file.save(video_path)
        
        logger.info(f"File uploaded: {video_path}")
        
        # Get processing options
        language = request.form.get('language', None)
        if language == 'auto':
            language = None
        
        # Create task ID for tracking
        task_id = timestamp
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'filename': filename,
            'message': 'File uploaded successfully. Starting processing...'
        })
        
    except Exception as e:
        logger.error(f"Error during upload: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/process/<task_id>/<filename>', methods=['POST'])
def process_video(task_id, filename):
    """Process video: extract audio, transcribe, summarize"""
    try:
        video_path = os.path.join(Config.UPLOAD_FOLDER, filename)
        
        if not os.path.exists(video_path):
            return jsonify({'error': 'Video file not found'}), 404
        
        language = request.json.get('language', None) if request.json else None
        
        results = {
            'task_id': task_id,
            'filename': filename,
            'steps': {}
        }
        
        # Step 1: Extract audio
        logger.info("Step 1: Extracting audio...")
        results['steps']['extraction'] = {'status': 'processing'}
        
        extractor = get_audio_extractor()
        audio_path = os.path.join(Config.OUTPUT_FOLDER, f"{task_id}_audio.{Config.AUDIO_FORMAT}")
        audio_path = extractor.extract_audio(video_path, audio_path)
        
        results['steps']['extraction'] = {
            'status': 'completed',
            'audio_path': audio_path
        }
        
        # Step 2: Transcribe
        logger.info("Step 2: Transcribing audio...")
        results['steps']['transcription'] = {'status': 'processing'}
        
        trans = get_transcriber()
        transcription_result = trans.transcribe(audio_path, language=language)
        
        if not transcription_result['success']:
            raise Exception(f"Transcription failed: {transcription_result.get('error', 'Unknown error')}")
        
        results['steps']['transcription'] = {
            'status': 'completed',
            'text': transcription_result['text'],
            'language': transcription_result['language']
        }
        
        # Step 3: Summarize
        logger.info("Step 3: Generating summary...")
        results['steps']['summarization'] = {'status': 'processing'}
        
        summ = get_summarizer()
        summary_result = summ.summarize(
            transcription_result['text'],
            max_length=Config.MAX_SUMMARY_LENGTH,
            min_length=Config.MIN_SUMMARY_LENGTH,
            language=transcription_result['language'],
            preserve_sentiment=Config.ENABLE_SENTIMENT_PRESERVATION
        )
        
        if not summary_result['success']:
            raise Exception(f"Summarization failed: {summary_result.get('error', 'Unknown error')}")
        
        results['steps']['summarization'] = {
            'status': 'completed',
            'summary': summary_result['summary']
        }
        
        # Add sentiment analysis results if available
        if 'sentiment' in summary_result:
            results['steps']['sentiment_analysis'] = {
                'status': 'completed',
                'data': summary_result['sentiment']
            }
        
        # Save results to JSON file
        output_json_path = os.path.join(Config.OUTPUT_FOLDER, f"{task_id}_results.json")
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        results['output_file'] = output_json_path
        results['success'] = True
        
        logger.info(f"Processing completed for task {task_id}")
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error during processing: {str(e)}")
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

@app.route('/results/<task_id>')
def get_results(task_id):
    """Get results for a specific task"""
    try:
        results_path = os.path.join(Config.OUTPUT_FOLDER, f"{task_id}_results.json")
        
        if not os.path.exists(results_path):
            return jsonify({'error': 'Results not found'}), 404
        
        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Error retrieving results: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/download/<task_id>')
def download_results(task_id):
    """Download results as JSON file"""
    try:
        results_path = os.path.join(Config.OUTPUT_FOLDER, f"{task_id}_results.json")
        
        if not os.path.exists(results_path):
            return jsonify({'error': 'Results not found'}), 404
        
        return send_file(
            results_path,
            as_attachment=True,
            download_name=f"meeting_summary_{task_id}.json"
        )
        
    except Exception as e:
        logger.error(f"Error downloading results: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': Config.DEVICE,
        'whisper_model': Config.WHISPER_MODEL,
        'summarization_model': Config.SUMMARIZATION_MODEL,
        'sentiment_preservation': Config.ENABLE_SENTIMENT_PRESERVATION,
        'sentiment_model': Config.SENTIMENT_MODEL if Config.ENABLE_SENTIMENT_PRESERVATION else None
    })

if __name__ == '__main__':
    logger.info(f"Starting Meeting Summarizer on {Config.DEVICE}")
    logger.info(f"Whisper Model: {Config.WHISPER_MODEL}")
    logger.info(f"Summarization Model: {Config.SUMMARIZATION_MODEL}")
    logger.info(f"Sentiment Preservation: {'Enabled' if Config.ENABLE_SENTIMENT_PRESERVATION else 'Disabled'}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
