import os
import torch

class Config:
    """Configuration settings for the Meeting Summarizer application"""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    UPLOAD_FOLDER = 'uploads'
    OUTPUT_FOLDER = 'outputs'
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max file size
    ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    
    # Model settings
    # Whisper model: 'tiny', 'base', 'small', 'medium' (small is good balance for 8GB VRAM)
    WHISPER_MODEL = 'large'  # Supports 98 languages including Hindi
    
    # Summarization model - lightweight options for 8GB VRAM
    # Options: 'facebook/mbart-large-50' (multilingual) or 'facebook/bart-large-cnn' (English)
    SUMMARIZATION_MODEL = 'facebook/mbart-large-50'  # Better for Hinglish
    
    # Device configuration
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Processing settings
    AUDIO_FORMAT = 'wav'
    SAMPLE_RATE = 16000
    
    # Summarization settings
    MAX_SUMMARY_LENGTH = 500
    MIN_SUMMARY_LENGTH = 100
    
    # Sentiment analysis settings
    SENTIMENT_MODEL = 'cardiffnlp/twitter-xlm-roberta-base-sentiment'  # Multilingual sentiment
    ENABLE_SENTIMENT_PRESERVATION = True
    SENTIMENT_THRESHOLD = 0.3  # Minimum confidence for sentiment detection
    
    @staticmethod
    def init_app():
        """Initialize application directories"""
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.OUTPUT_FOLDER, exist_ok=True)
