# Laughter Detection Tool

A Python tool to automatically detect, count, and analyze laughter in audio files using audio signal processing and machine learning techniques.

## Features

- ✅ Detects laughter segments in audio files
- ✅ Counts total number of laughs
- ✅ Calculates statistics (duration, intensity, frequency)
- ✅ Generates visualizations (waveform, spectrogram, energy)
- ✅ Exports results to JSON
- ✅ Adjustable sensitivity
- ✅ Works with various audio formats (MP3, WAV, FLAC, etc.)

## Installation

```bash
# Install required packages
pip install -r requirements.txt
```

## Quick Start

### Command Line Usage

```bash
# Basic usage
python laugh_detector.py audio.mp3

# Adjust sensitivity (0.0 - 1.0, higher = more sensitive)
python laugh_detector.py audio.mp3 -s 0.7

# Save results to custom file
python laugh_detector.py audio.mp3 -o results.json

# Generate visualization
python laugh_detector.py audio.mp3 -v

# Full example
python laugh_detector.py audio.mp3 -s 0.6 -o analysis.json -v --viz-output plot.png
```

### Programmatic Usage

```python
from laugh_detector import LaughDetector

# Create detector
detector = LaughDetector('audio.mp3', sensitivity=0.5)

# Detect laughter
laugh_segments = detector.detect_laughter_simple()

# Print results
detector.print_results()

# Get statistics
stats = detector.get_statistics()
print(f"Total laughs: {stats['total_laughs']}")
print(f"Laugh percentage: {stats['laugh_percentage']:.1f}%")

# Save results
detector.save_results('output.json')

# Create visualization
detector.visualize('plot.png')
```

## How It Works

The detector analyzes audio using multiple features:

1. **Energy (RMS)** - Laughter typically has higher energy bursts
2. **Zero Crossing Rate** - Laughter has distinctive periodic patterns
3. **Spectral Centroid** - Laughter has specific frequency characteristics

These features are combined to create a detection score. Segments above a threshold (based on sensitivity) are marked as laughter.

## Parameters

### Sensitivity
- Range: `0.0` to `1.0`
- `0.3` - Low sensitivity (only very obvious laughs)
- `0.5` - Medium sensitivity (default, balanced)
- `0.7` - High sensitivity (catches more subtle laughs)

## Output

### Console Output
```
==============================================================
LAUGHTER DETECTION RESULTS
==============================================================

Detected 5 laugh segment(s):

  1. 0:00:12.500 - 0:00:14.200 (1.70s, intensity: 2.45)
  2. 0:00:28.300 - 0:00:30.100 (1.80s, intensity: 3.12)
  ...

==============================================================
STATISTICS:
==============================================================
  Total laughs: 5
  Total laugh time: 8.50s
  Audio duration: 120.00s
  Laugh percentage: 7.1%
  Average laugh duration: 1.70s
  Longest laugh: 2.50s
  Shortest laugh: 0.80s
  Laughs per minute: 2.5
==============================================================
```

### JSON Output
```json
{
  "audio_file": "audio.mp3",
  "statistics": {
    "total_laughs": 5,
    "total_laugh_time": 8.5,
    "audio_duration": 120.0,
    "laugh_percentage": 7.1,
    "avg_laugh_duration": 1.7,
    "longest_laugh": 2.5,
    "shortest_laugh": 0.8,
    "laughs_per_minute": 2.5
  },
  "laugh_segments": [
    {
      "start": 12.5,
      "end": 14.2,
      "duration": 1.7,
      "intensity": 2.45
    }
  ]
}
```

### Visualization

The tool generates three plots:
1. **Waveform** - Audio amplitude over time with highlighted laugh segments (red)
2. **Spectrogram** - Frequency content over time
3. **Energy Plot** - Audio energy (RMS) over time

## Use Cases

- 📺 Analyze comedy shows or stand-up performances
- 🎙️ Podcast engagement analysis
- 👥 Meeting or conversation analysis
- 🎬 Video content analysis
- 📊 Research on humor and laughter

## Tips for Best Results

1. **Adjust Sensitivity**: Start with 0.5, then tune up or down
2. **Clean Audio**: Works best with clear audio (minimal background noise)
3. **Check Results**: Review the visualization to verify detections
4. **Multiple Speakers**: Works well with single or multiple speakers

## Supported Audio Formats

- MP3
- WAV
- FLAC
- OGG
- M4A
- And more (anything supported by librosa)

## Advanced Usage

### Batch Processing

```python
import os
from laugh_detector import LaughDetector

audio_files = ['file1.mp3', 'file2.mp3', 'file3.mp3']

for audio_file in audio_files:
    print(f"\nProcessing: {audio_file}")
    detector = LaughDetector(audio_file, sensitivity=0.5)
    detector.detect_laughter_simple()
    
    stats = detector.get_statistics()
    if stats:
        print(f"Laughs: {stats['total_laughs']}, "
              f"Percentage: {stats['laugh_percentage']:.1f}%")
    
    detector.save_results(f"{os.path.splitext(audio_file)[0]}_analysis.json")
```

### Extract Laugh Audio Segments

```python
import soundfile as sf
from laugh_detector import LaughDetector

detector = LaughDetector('audio.mp3')
detector.detect_laughter_simple()

# Extract each laugh to separate file
for i, segment in enumerate(detector.laugh_segments, 1):
    start_sample = int(segment['start'] * detector.sr)
    end_sample = int(segment['end'] * detector.sr)
    
    laugh_audio = detector.y[start_sample:end_sample]
    sf.write(f'laugh_{i}.wav', laugh_audio, detector.sr)
```

## Limitations

- Detection is based on audio features, not AI trained specifically on laughter
- May detect other high-energy vocalizations (screaming, cheering)
- Background noise can affect accuracy
- Works best with speech/conversation audio

## Future Improvements

- [ ] Deep learning model trained on laughter data
- [ ] Distinguish between different types of laughter
- [ ] Real-time detection capability
- [ ] Speaker diarization (who laughed?)
- [ ] Emotional intensity classification

## License

MIT License - Feel free to use and modify!

## Contributing

Contributions welcome! Feel free to submit issues or pull requests.
