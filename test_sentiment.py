#!/usr/bin/env python3
"""
Test sentiment preservation feature
"""

import sys
sys.path.insert(0, '/home/kokonut/Documents/Projects/nlp proj')

from sentiment_analyzer import SentimentAnalyzer
from summarizer import Summarizer
from config import Config
import torch

def test_sentiment_basic():
    """Test basic sentiment analysis"""
    print("="*60)
    print("Testing Basic Sentiment Analysis")
    print("="*60)
    
    analyzer = SentimentAnalyzer(device=Config.DEVICE)
    
    test_texts = [
        ("This is a wonderful meeting! Everyone is happy.", "positive"),
        ("The project is progressing as planned.", "neutral"),
        ("We're facing serious problems and delays.", "negative"),
        ("यह बहुत अच्छा है! Team ने great job किया।", "positive")  # Hinglish
    ]
    
    for text, expected in test_texts:
        result = analyzer.analyze_sentiment(text)
        print(f"\nText: {text}")
        print(f"Expected: {expected}")
        print(f"Detected: {result['label']} (confidence: {result['confidence']:.2%})")
        print(f"Scores: {result['scores']}")
        
        if result['label'] == expected:
            print("✅ PASS")
        else:
            print("⚠️  Different from expected")

def test_sentiment_preservation():
    """Test sentiment preservation in summarization"""
    print("\n" + "="*60)
    print("Testing Sentiment Preservation in Summarization")
    print("="*60)
    
    analyzer = SentimentAnalyzer(device=Config.DEVICE)
    summarizer = Summarizer(
        model_name=Config.SUMMARIZATION_MODEL,
        device=Config.DEVICE,
        sentiment_analyzer=analyzer
    )
    
    test_text = """
    Yesterday's team meeting was absolutely fantastic! Everyone presented 
    their achievements with great enthusiasm. The sales team exceeded their 
    targets by 150%, which is incredibly impressive. Our new product launch 
    received overwhelming positive feedback from customers. The development 
    team did an outstanding job delivering features ahead of schedule. 
    Overall, it was one of the best quarterly reviews we've had!
    """
    
    print("\nOriginal Text:")
    print(test_text.strip())
    
    # Analyze original sentiment
    original_sentiment = analyzer.get_overall_sentiment(test_text)
    print(f"\nOriginal Sentiment: {original_sentiment['overall']['label'].upper()}")
    print(f"Confidence: {original_sentiment['overall']['confidence']:.2%}")
    
    # Generate summary with sentiment preservation
    result = summarizer.summarize(
        test_text,
        max_length=150,
        min_length=50,
        preserve_sentiment=True
    )
    
    print("\nSummary:")
    print(result['summary'])
    
    if 'sentiment' in result:
        summary_sentiment = result['sentiment']['summary']
        print(f"\nSummary Sentiment: {summary_sentiment['label'].upper()}")
        print(f"Confidence: {summary_sentiment['confidence']:.2%}")
        
        if result['sentiment']['preserved']:
            print("\n✅ SENTIMENT PRESERVED!")
        else:
            print("\n⚠️  Sentiment changed in summary")
    
    print("\n" + "="*60)

def test_negative_sentiment():
    """Test with negative sentiment"""
    print("\nTesting Negative Sentiment Preservation")
    print("="*60)
    
    analyzer = SentimentAnalyzer(device=Config.DEVICE)
    summarizer = Summarizer(
        model_name=Config.SUMMARIZATION_MODEL,
        device=Config.DEVICE,
        sentiment_analyzer=analyzer
    )
    
    test_text = """
    The quarterly review revealed several critical issues. Sales figures 
    are significantly below target, and customer complaints have increased 
    dramatically. The product launch was poorly received, with negative 
    reviews dominating social media. Team morale is low, and we've lost 
    three key employees this month. Budget overruns are severe, and 
    stakeholders are expressing serious concerns about project viability.
    """
    
    print("\nOriginal Text:")
    print(test_text.strip())
    
    original_sentiment = analyzer.analyze_sentiment(test_text)
    print(f"\nOriginal Sentiment: {original_sentiment['label'].upper()}")
    
    result = summarizer.summarize(test_text, preserve_sentiment=True)
    
    print("\nSummary:")
    print(result['summary'])
    
    if 'sentiment' in result:
        print(f"\nSummary Sentiment: {result['sentiment']['summary']['label'].upper()}")
        print(f"Preserved: {'✅ Yes' if result['sentiment']['preserved'] else '⚠️  No'}")

def main():
    print("\nSentiment Preservation Feature Tests")
    print("Device:", Config.DEVICE)
    print()
    
    if not Config.ENABLE_SENTIMENT_PRESERVATION:
        print("⚠️  Sentiment preservation is disabled in config!")
        print("Enable it by setting ENABLE_SENTIMENT_PRESERVATION = True")
        return
    
    try:
        # Test 1: Basic sentiment analysis
        test_sentiment_basic()
        
        # Test 2: Positive sentiment preservation
        test_sentiment_preservation()
        
        # Test 3: Negative sentiment preservation
        test_negative_sentiment()
        
        print("\n" + "="*60)
        print("✅ All tests completed!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error during testing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
