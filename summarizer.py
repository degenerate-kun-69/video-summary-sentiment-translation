import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import logging
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Summarizer:
    """Summarizes text using mBART multilingual model with sentiment preservation"""
    
    def __init__(self, model_name='facebook/mbart-large-50', device=None, 
                 sentiment_analyzer=None):
        """
        Initialize Summarizer
        
        Args:
            model_name (str): HuggingFace model name
            device (str): Device to run model on ('cuda' or 'cpu')
            sentiment_analyzer: Optional sentiment analyzer for preservation
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.sentiment_analyzer = sentiment_analyzer
        
        logger.info(f"Initializing summarization model on {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load model and tokenizer"""
        try:
            logger.info(f"Loading {self.model_name}...")
            self.tokenizer = MBart50TokenizerFast.from_pretrained(self.model_name)
            self.model = MBartForConditionalGeneration.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def _chunk_text(self, text: str, max_chunk_size: int = 1000) -> List[str]:
        """
        Split text into chunks that fit within model's token limit
        
        Args:
            text (str): Input text
            max_chunk_size (int): Maximum tokens per chunk
            
        Returns:
            list: List of text chunks
        """
        # Split by sentences or paragraphs
        sentences = text.replace('\n', ' ').split('. ')
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(self.tokenizer.encode(sentence))
            
            if current_length + sentence_length > max_chunk_size and current_chunk:
                chunks.append('. '.join(current_chunk) + '.')
                current_chunk = [sentence]
                current_length = sentence_length
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append('. '.join(current_chunk) + '.')
        
        return chunks
    
    def summarize(self, text: str, max_length: int = 500, min_length: int = 100,
                  language: str = 'en_XX', preserve_sentiment: bool = True) -> Dict:
        """
        Summarize text with optional sentiment preservation
        
        Args:
            text (str): Input text to summarize
            max_length (int): Maximum summary length in tokens
            min_length (int): Minimum summary length in tokens
            language (str): Source language code (e.g., 'en_XX', 'hi_IN')
            preserve_sentiment (bool): Whether to analyze and preserve sentiment
            
        Returns:
            dict: Summary results with optional sentiment analysis
        """
        try:
            if not text or len(text.strip()) < 50:
                return {
                    'summary': text,
                    'success': True,
                    'note': 'Text too short to summarize'
                }
            
            logger.info(f"Summarizing text (length: {len(text)} chars)")
            
            # Analyze sentiment if enabled
            sentiment_data = None
            if preserve_sentiment and self.sentiment_analyzer:
                logger.info("Analyzing sentiment for preservation...")
                sentiment_data = self.sentiment_analyzer.get_overall_sentiment(text)
                logger.info(f"Detected sentiment: {sentiment_data['overall']['label']} "
                          f"(confidence: {sentiment_data['overall']['confidence']:.2%})")
            
            # Map common language codes to mBART language codes
            lang_map = {
                'en': 'en_XX',
                'hi': 'hi_IN',
                'unknown': 'en_XX'
            }
            
            src_lang = lang_map.get(language, 'en_XX')
            
            # Set source language
            self.tokenizer.src_lang = src_lang
            
            # For very long texts, chunk and summarize
            chunks = self._chunk_text(text, max_chunk_size=1000)
            
            summaries = []
            for i, chunk in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{len(chunks)}")
                
                # Tokenize
                inputs = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    max_length=1024,
                    truncation=True
                ).to(self.device)
                
                # Generate summary
                with torch.no_grad():
                    summary_ids = self.model.generate(
                        inputs.input_ids,
                        max_length=max_length,
                        min_length=min_length,
                        num_beams=4,
                        length_penalty=2.0,
                        early_stopping=True,
                        forced_bos_token_id=self.tokenizer.lang_code_to_id[src_lang]
                    )
                
                # Decode summary
                summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                summaries.append(summary)
            
            # Combine summaries
            final_summary = ' '.join(summaries)
            
            # If we have multiple chunk summaries and they're still long, summarize again
            if len(chunks) > 1 and len(final_summary) > max_length * 5:
                logger.info("Creating final consolidated summary")
                final_summary = self._summarize_single(final_summary, max_length, min_length, src_lang)
            
            logger.info(f"Summary completed (length: {len(final_summary)} chars)")
            
            result = {
                'summary': final_summary.strip(),
                'success': True,
                'chunks_processed': len(chunks)
            }
            
            # Add sentiment information if available
            if sentiment_data:
                result['sentiment'] = {
                    'original_text': sentiment_data['overall'],
                    'distribution': sentiment_data['distribution'],
                    'total_segments': sentiment_data['total_segments']
                }
                
                # Analyze summary sentiment to verify preservation
                if self.sentiment_analyzer:
                    summary_sentiment = self.sentiment_analyzer.analyze_sentiment(final_summary)
                    result['sentiment']['summary'] = summary_sentiment
                    
                    # Check if sentiment was preserved
                    result['sentiment']['preserved'] = (
                        sentiment_data['overall']['label'] == summary_sentiment['label']
                    )
            
            return result
            
        except Exception as e:
            logger.error(f"Error during summarization: {str(e)}")
            return {
                'summary': '',
                'success': False,
                'error': str(e)
            }
    
    def _summarize_single(self, text: str, max_length: int, min_length: int, 
                         src_lang: str) -> str:
        """Summarize a single piece of text"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=1024,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs.input_ids,
                max_length=max_length,
                min_length=min_length,
                num_beams=4,
                length_penalty=2.0,
                early_stopping=True,
                forced_bos_token_id=self.tokenizer.lang_code_to_id[src_lang]
            )
        
        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    
    def unload_model(self):
        """Unload model from memory"""
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            logger.info("Model unloaded from memory")
