import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import logging
from typing import Dict, List, Tuple
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Analyzes sentiment in text using multilingual models"""
    
    def __init__(self, model_name='cardiffnlp/twitter-xlm-roberta-base-sentiment', device=None):
        """
        Initialize Sentiment Analyzer
        
        Args:
            model_name (str): HuggingFace model name for sentiment analysis
            device (str): Device to run model on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        
        logger.info(f"Initializing sentiment analyzer on {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load sentiment model and tokenizer"""
        try:
            logger.info(f"Loading sentiment model: {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Sentiment model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading sentiment model: {str(e)}")
            raise
    
    def analyze_sentiment(self, text: str) -> Dict:
        """
        Analyze sentiment of text
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            dict: Sentiment scores and label
        """
        try:
            if not text or len(text.strip()) < 3:
                return {
                    'label': 'neutral',
                    'scores': {'negative': 0.33, 'neutral': 0.34, 'positive': 0.33},
                    'confidence': 0.34
                }
            
            # Tokenize
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                scores = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            # Extract sentiment scores
            scores_dict = {
                'negative': scores[0][0].item(),
                'neutral': scores[0][1].item(),
                'positive': scores[0][2].item()
            }
            
            # Determine label
            label = max(scores_dict, key=scores_dict.get)
            confidence = scores_dict[label]
            
            return {
                'label': label,
                'scores': scores_dict,
                'confidence': confidence
            }
            
        except Exception as e:
            logger.error(f"Error analyzing sentiment: {str(e)}")
            return {
                'label': 'neutral',
                'scores': {'negative': 0.33, 'neutral': 0.34, 'positive': 0.33},
                'confidence': 0.34,
                'error': str(e)
            }
    
    def analyze_segments(self, text: str, segment_size: int = 200) -> List[Dict]:
        """
        Analyze sentiment of text segments
        
        Args:
            text (str): Input text
            segment_size (int): Approximate words per segment
            
        Returns:
            list: List of sentiment analyses for each segment
        """
        # Split text into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        segments = []
        current_segment = []
        current_word_count = 0
        
        for sentence in sentences:
            words = sentence.split()
            if current_word_count + len(words) > segment_size and current_segment:
                segment_text = ' '.join(current_segment)
                sentiment = self.analyze_sentiment(segment_text)
                segments.append({
                    'text': segment_text,
                    'sentiment': sentiment
                })
                current_segment = [sentence]
                current_word_count = len(words)
            else:
                current_segment.append(sentence)
                current_word_count += len(words)
        
        # Add last segment
        if current_segment:
            segment_text = ' '.join(current_segment)
            sentiment = self.analyze_sentiment(segment_text)
            segments.append({
                'text': segment_text,
                'sentiment': sentiment
            })
        
        return segments
    
    def get_overall_sentiment(self, text: str) -> Dict:
        """
        Get overall sentiment with detailed breakdown
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Overall sentiment with segment analysis
        """
        # Analyze overall text
        overall = self.analyze_sentiment(text)
        
        # Analyze segments for detailed view
        segments = self.analyze_segments(text)
        
        # Calculate sentiment distribution
        sentiment_counts = {'negative': 0, 'neutral': 0, 'positive': 0}
        for segment in segments:
            label = segment['sentiment']['label']
            sentiment_counts[label] += 1
        
        total_segments = len(segments)
        sentiment_distribution = {
            label: count / total_segments if total_segments > 0 else 0
            for label, count in sentiment_counts.items()
        }
        
        return {
            'overall': overall,
            'segments': segments,
            'distribution': sentiment_distribution,
            'total_segments': total_segments
        }
    
    def get_sentiment_prompt(self, sentiment_data: Dict) -> str:
        """
        Generate a prompt instruction for preserving sentiment in summary
        
        Args:
            sentiment_data (dict): Sentiment analysis results
            
        Returns:
            str: Prompt instruction
        """
        overall = sentiment_data['overall']
        label = overall['label']
        confidence = overall['confidence']
        
        if confidence < 0.4:
            return "Maintain a balanced and neutral tone in the summary."
        
        prompts = {
            'positive': f"The text has a positive tone (confidence: {confidence:.2f}). Preserve the optimistic and constructive sentiment in the summary.",
            'negative': f"The text has a negative tone (confidence: {confidence:.2f}). Preserve the critical or concerned sentiment in the summary.",
            'neutral': "The text has a neutral tone. Maintain an objective and balanced perspective in the summary."
        }
        
        return prompts.get(label, "Maintain the original tone in the summary.")
    
    def format_sentiment_report(self, sentiment_data: Dict) -> str:
        """
        Format sentiment analysis as a readable report
        
        Args:
            sentiment_data (dict): Sentiment analysis results
            
        Returns:
            str: Formatted report
        """
        overall = sentiment_data['overall']
        dist = sentiment_data['distribution']
        
        report = f"Overall Sentiment: {overall['label'].upper()} (confidence: {overall['confidence']:.2%})\n\n"
        report += "Sentiment Breakdown:\n"
        report += f"  Positive: {dist['positive']:.1%}\n"
        report += f"  Neutral:  {dist['neutral']:.1%}\n"
        report += f"  Negative: {dist['negative']:.1%}\n\n"
        report += f"Analyzed {sentiment_data['total_segments']} segments"
        
        return report
    
    def unload_model(self):
        """Unload model from memory"""
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            if self.device == 'cuda':
                torch.cuda.empty_cache()
            logger.info("Sentiment model unloaded from memory")
