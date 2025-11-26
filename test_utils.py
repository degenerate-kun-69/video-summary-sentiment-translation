#!/usr/bin/env python3
"""
Utility script for testing individual components
"""

import os
import sys
import argparse
from config import Config

def test_audio_extraction(video_path):
    """Test audio extraction"""
    print("Testing audio extraction...")
    from audio_extractor import AudioExtractor
    
    extractor = AudioExtractor()
    audio_path = extractor.extract_audio(video_path)
    print(f"✅ Audio extracted to: {audio_path}")
    
    info = extractor.get_audio_info(audio_path)
    print(f"   Duration: {info['duration']:.2f}s")
    print(f"   Sample rate: {info['sample_rate']}Hz")
    return audio_path

def test_transcription(audio_path, language=None):
    """Test transcription"""
    print("\nTesting transcription...")
    from transcriber import Transcriber
    
    transcriber = Transcriber(model_size=Config.WHISPER_MODEL, device=Config.DEVICE)
    result = transcriber.transcribe(audio_path, language=language)
    
    if result['success']:
        print(f"✅ Transcription completed")
        print(f"   Detected language: {result['language']}")
        print(f"   Text length: {len(result['text'])} characters")
        print(f"\n   Preview: {result['text'][:200]}...")
        return result['text'], result['language']
    else:
        print(f"❌ Transcription failed: {result.get('error')}")
        return None, None

def test_summarization(text, language='en'):
    """Test summarization"""
    print("\nTesting summarization...")
    from summarizer import Summarizer
    
    summarizer = Summarizer(model_name=Config.SUMMARIZATION_MODEL, device=Config.DEVICE)
    result = summarizer.summarize(
        text,
        max_length=Config.MAX_SUMMARY_LENGTH,
        min_length=Config.MIN_SUMMARY_LENGTH,
        language=language
    )
    
    if result['success']:
        print(f"✅ Summary generated")
        print(f"   Summary length: {len(result['summary'])} characters")
        print(f"\n   Summary: {result['summary']}")
        return result['summary']
    else:
        print(f"❌ Summarization failed: {result.get('error')}")
        return None

def test_full_pipeline(video_path, language=None):
    """Test full pipeline"""
    print("="*60)
    print("TESTING FULL PIPELINE")
    print("="*60)
    
    Config.init_app()
    
    # Extract audio
    audio_path = test_audio_extraction(video_path)
    if not audio_path:
        return
    
    # Transcribe
    text, detected_language = test_transcription(audio_path, language)
    if not text:
        return
    
    # Summarize
    summary = test_summarization(text, detected_language)
    if not summary:
        return
    
    print("\n" + "="*60)
    print("✅ FULL PIPELINE TEST COMPLETED SUCCESSFULLY")
    print("="*60)

def check_system():
    """Check system configuration"""
    print("="*60)
    print("SYSTEM CHECK")
    print("="*60)
    
    # Check FFmpeg
    print("\n1. FFmpeg:")
    import subprocess
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        version = result.stdout.split('\n')[0]
        print(f"   ✅ {version}")
    except FileNotFoundError:
        print("   ❌ FFmpeg not found")
    
    # Check Python packages
    print("\n2. Python Packages:")
    packages = ['torch', 'whisper', 'transformers', 'flask', 'ffmpeg']
    for package in packages:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} not installed")
    
    # Check GPU
    print("\n3. GPU:")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"   ✅ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   ✅ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("   ⚠️  No GPU detected (will use CPU)")
    except:
        print("   ❌ Cannot check GPU status")
    
    # Check directories
    print("\n4. Directories:")
    for directory in [Config.UPLOAD_FOLDER, Config.OUTPUT_FOLDER]:
        if os.path.exists(directory):
            print(f"   ✅ {directory}/")
        else:
            print(f"   ⚠️  {directory}/ (will be created)")
    
    print("\n" + "="*60)

def main():
    parser = argparse.ArgumentParser(description='Meeting Summarizer Test Utility')
    parser.add_argument('--check', action='store_true', help='Check system configuration')
    parser.add_argument('--video', type=str, help='Path to video file for testing')
    parser.add_argument('--language', type=str, help='Language code (e.g., en, hi)')
    parser.add_argument('--test', choices=['audio', 'transcribe', 'summarize', 'all'],
                       help='Test specific component')
    
    args = parser.parse_args()
    
    if args.check:
        check_system()
    elif args.video:
        if not os.path.exists(args.video):
            print(f"❌ Video file not found: {args.video}")
            sys.exit(1)
        
        if args.test == 'audio':
            Config.init_app()
            test_audio_extraction(args.video)
        elif args.test == 'all' or args.test is None:
            test_full_pipeline(args.video, args.language)
        else:
            print("For transcribe/summarize tests, please use full pipeline (--test all)")
    else:
        parser.print_help()

if __name__ == '__main__':
    main()
