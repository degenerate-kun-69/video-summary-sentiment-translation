import whisper
import torch
import logging
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Transcriber:
    """Transcribes audio to text using OpenAI Whisper model"""
    
    def __init__(self, model_size='small', device=None):
        """
        Initialize Transcriber with Whisper model
        
        Args:
            model_size (str): Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
            device (str): Device to run model on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_size = model_size
        self.model = None
        
        logger.info(f"Initializing Whisper {model_size} model on {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model"""
        try:
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info(f"Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading Whisper model: {str(e)}")
            raise
    
    def transcribe(self, audio_path: str, language: Optional[str] = None, 
                   task: str = 'transcribe') -> Dict:
        """
        Transcribe audio file to text
        
        Args:
            audio_path (str): Path to audio file
            language (str): Language code (e.g., 'en', 'hi', None for auto-detect)
            task (str): 'transcribe' or 'translate' (translate to English)
            
        Returns:
            dict: Transcription results with text, segments, and detected language
        """
        try:
            logger.info(f"Transcribing audio file: {audio_path}")
            
            # Whisper transcription options
            options = {
                'task': task,
                'fp16': self.device == 'cuda',  # Use FP16 on GPU for speed
                'verbose': False
            }
            
            if language:
                options['language'] = language
            
            # Transcribe
            result = self.model.transcribe(audio_path, **options)
            
            logger.info(f"Transcription completed. Detected language: {result.get('language', 'unknown')}")
            
            return {
                'text': result['text'].strip(),
                'segments': result['segments'],
                'language': result.get('language', 'unknown'),
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Error during transcription: {str(e)}")
            return {
                'text': '',
                'segments': [],
                'language': 'unknown',
                'success': False,
                'error': str(e)
            }
    
    def transcribe_with_timestamps(self, audio_path: str, language: Optional[str] = None) -> Dict:
        """
        Transcribe with detailed timestamps for each segment
        
        Args:
            audio_path (str): Path to audio file
            language (str): Language code or None for auto-detect
            
        Returns:
            dict: Transcription with timestamped segments
        """
        result = self.transcribe(audio_path, language)
        
        if not result['success']:
            return result
        
        # Format segments with timestamps
        formatted_segments = []
        for segment in result['segments']:
            formatted_segments.append({
                'start': segment['start'],
                'end': segment['end'],
                'text': segment['text'].strip(),
                'id': segment['id']
            })
        
        result['formatted_segments'] = formatted_segments
        return result
    
    def get_supported_languages(self):
        """
        Get list of languages supported by Whisper
        
        Returns:
            dict: Language codes and names
        """
        # Whisper supports 98 languages
        return whisper.tokenizer.LANGUAGES
    
    def unload_model(self):
        """Unload model from memory"""
        if self.model is not None:
            del self.model
            self.model = None
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            logger.info("Model unloaded from memory")
