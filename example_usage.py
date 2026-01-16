#!/usr/bin/env python3
"""
Simple example of using the LaughDetector programmatically
"""

from laugh_detector import LaughDetector

# Example 1: Basic usage
print("Example 1: Basic Detection")
print("-" * 50)

detector = LaughDetector('your_audio.mp3', sensitivity=0.5)
laugh_segments = detector.detect_laughter_simple()
detector.print_results()
detector.save_results('output.json')

# Example 2: Adjust sensitivity for more/fewer detections
print("\n\nExample 2: High Sensitivity")
print("-" * 50)

detector_sensitive = LaughDetector('your_audio.mp3', sensitivity=0.7)
detector_sensitive.detect_laughter_simple()
detector_sensitive.print_results()

# Example 3: Get statistics programmatically
print("\n\nExample 3: Working with Statistics")
print("-" * 50)

detector = LaughDetector('your_audio.mp3', sensitivity=0.5)
detector.detect_laughter_simple()

stats = detector.get_statistics()
if stats:
    print(f"Found {stats['total_laughs']} laughs")
    print(f"Total laugh time: {stats['total_laugh_time']:.1f} seconds")
    print(f"That's {stats['laugh_percentage']:.1f}% of the audio!")
    
    # Check if there's a lot of laughter
    if stats['laugh_percentage'] > 20:
        print("This is a very funny recording!")

# Example 4: Process each laugh segment
print("\n\nExample 4: Process Individual Segments")
print("-" * 50)

for i, segment in enumerate(detector.laugh_segments, 1):
    print(f"Laugh {i}:")
    print(f"  Starts at: {segment['start']:.2f}s")
    print(f"  Duration: {segment['duration']:.2f}s")
    print(f"  Intensity: {segment['intensity']:.2f}")

# Example 5: Create visualization
print("\n\nExample 5: Create Visualization")
print("-" * 50)

detector.visualize('laugh_plot.png')
print("Visualization created!")
