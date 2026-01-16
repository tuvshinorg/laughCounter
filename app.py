#!/usr/bin/env python3
"""
Laughter Detection and Analysis Tool
Detects, counts, and analyzes laughter in audio files
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy import signal
import json
from datetime import timedelta

class LaughDetector:
    def __init__(self, audio_path, sensitivity=0.5):
        """
        Initialize the laughter detector
        
        Args:
            audio_path: Path to audio file
            sensitivity: Detection sensitivity (0-1, higher = more sensitive)
        """
        self.audio_path = audio_path
        self.sensitivity = sensitivity
        
        # Load audio file
        print(f"Loading audio file: {audio_path}")
        self.y, self.sr = librosa.load(audio_path, sr=None)
        self.duration = librosa.get_duration(y=self.y, sr=self.sr)
        print(f"Audio loaded: {self.duration:.2f} seconds, {self.sr} Hz")
        
        self.laugh_segments = []
        
    def detect_laughter_simple(self):
        """
        Simple laughter detection using audio features
        Laughter typically has:
        - Higher energy bursts
        - Periodic patterns
        - Specific frequency characteristics
        """
        print("\nDetecting laughter using audio features...")
        
        # Calculate features
        hop_length = 512
        
        # Energy/RMS
        rms = librosa.feature.rms(y=self.y, hop_length=hop_length)[0]
        
        # Zero crossing rate (laughter has distinctive patterns)
        zcr = librosa.feature.zero_crossing_rate(y=self.y, hop_length=hop_length)[0]
        
        # Spectral centroid (brightness of sound)
        spectral_centroid = librosa.feature.spectral_centroid(y=self.y, sr=self.sr, hop_length=hop_length)[0]
        
        # Normalize features
        rms_norm = (rms - np.mean(rms)) / (np.std(rms) + 1e-8)
        zcr_norm = (zcr - np.mean(zcr)) / (np.std(zcr) + 1e-8)
        spec_norm = (spectral_centroid - np.mean(spectral_centroid)) / (np.std(spectral_centroid) + 1e-8)
        
        # Combined detection score
        # Laughter: high energy + high ZCR + variable spectral content
        detection_score = (rms_norm * 0.5) + (zcr_norm * 0.3) + (np.abs(spec_norm) * 0.2)
        
        # Dynamic threshold based on sensitivity
        threshold = np.percentile(detection_score, 100 * (1 - self.sensitivity))
        
        # Find segments above threshold
        above_threshold = detection_score > threshold
        
        # Convert to time segments
        times = librosa.frames_to_time(np.arange(len(detection_score)), sr=self.sr, hop_length=hop_length)
        
        # Group consecutive frames into segments
        in_segment = False
        start_time = 0
        min_duration = 0.3  # Minimum laugh duration in seconds
        max_gap = 0.2  # Maximum gap to merge segments
        
        for i, (is_laugh, time) in enumerate(zip(above_threshold, times)):
            if is_laugh and not in_segment:
                start_time = time
                in_segment = True
            elif not is_laugh and in_segment:
                duration = time - start_time
                if duration >= min_duration:
                    # Check if we should merge with previous segment
                    if self.laugh_segments and (start_time - self.laugh_segments[-1]['end']) < max_gap:
                        self.laugh_segments[-1]['end'] = time
                        self.laugh_segments[-1]['duration'] = time - self.laugh_segments[-1]['start']
                    else:
                        self.laugh_segments.append({
                            'start': start_time,
                            'end': time,
                            'duration': duration,
                            'intensity': np.mean(detection_score[
                                int(start_time * self.sr / hop_length):int(time * self.sr / hop_length)
                            ])
                        })
                in_segment = False
        
        return self.laugh_segments
    
    def get_statistics(self):
        """Calculate statistics about detected laughter"""
        if not self.laugh_segments:
            return None
        
        durations = [seg['duration'] for seg in self.laugh_segments]
        intensities = [seg['intensity'] for seg in self.laugh_segments]
        
        total_laugh_time = sum(durations)
        laugh_percentage = (total_laugh_time / self.duration) * 100
        
        stats = {
            'total_laughs': len(self.laugh_segments),
            'total_laugh_time': total_laugh_time,
            'audio_duration': self.duration,
            'laugh_percentage': laugh_percentage,
            'avg_laugh_duration': np.mean(durations),
            'longest_laugh': max(durations),
            'shortest_laugh': min(durations),
            'avg_intensity': np.mean(intensities),
            'laughs_per_minute': len(self.laugh_segments) / (self.duration / 60)
        }
        
        return stats
    
    def print_results(self):
        """Print detection results"""
        print(f"\n{'='*60}")
        print(f"LAUGHTER DETECTION RESULTS")
        print(f"{'='*60}")
        
        if not self.laugh_segments:
            print("No laughter detected!")
            return
        
        print(f"\nDetected {len(self.laugh_segments)} laugh segment(s):\n")
        
        for i, seg in enumerate(self.laugh_segments, 1):
            start_str = str(timedelta(seconds=seg['start']))[:-3]
            end_str = str(timedelta(seconds=seg['end']))[:-3]
            print(f"  {i}. {start_str} - {end_str} "
                  f"({seg['duration']:.2f}s, intensity: {seg['intensity']:.2f})")
        
        stats = self.get_statistics()
        if stats:
            print(f"\n{'='*60}")
            print("STATISTICS:")
            print(f"{'='*60}")
            print(f"  Total laughs: {stats['total_laughs']}")
            print(f"  Total laugh time: {stats['total_laugh_time']:.2f}s")
            print(f"  Audio duration: {stats['audio_duration']:.2f}s")
            print(f"  Laugh percentage: {stats['laugh_percentage']:.1f}%")
            print(f"  Average laugh duration: {stats['avg_laugh_duration']:.2f}s")
            print(f"  Longest laugh: {stats['longest_laugh']:.2f}s")
            print(f"  Shortest laugh: {stats['shortest_laugh']:.2f}s")
            print(f"  Laughs per minute: {stats['laughs_per_minute']:.1f}")
            print(f"{'='*60}")
    
    def save_results(self, output_file='laugh_analysis.json'):
        """Save results to JSON file"""
        stats = self.get_statistics()
        
        results = {
            'audio_file': self.audio_path,
            'statistics': stats,
            'laugh_segments': self.laugh_segments
        }
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {output_file}")
    
    def visualize(self, output_file='laugh_visualization.png'):
        """Create visualization of laughter detection"""
        print("\nCreating visualization...")
        
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # Waveform
        times = np.arange(len(self.y)) / self.sr
        axes[0].plot(times, self.y, alpha=0.5, color='blue', linewidth=0.5)
        axes[0].set_ylabel('Amplitude')
        axes[0].set_title('Audio Waveform with Detected Laughter')
        axes[0].set_xlim([0, self.duration])
        
        # Highlight laugh segments
        for seg in self.laugh_segments:
            axes[0].axvspan(seg['start'], seg['end'], alpha=0.3, color='red')
        
        # Spectrogram
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.y)), ref=np.max)
        img = librosa.display.specshow(D, sr=self.sr, x_axis='time', y_axis='hz', ax=axes[1])
        axes[1].set_ylabel('Frequency (Hz)')
        axes[1].set_title('Spectrogram')
        fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
        
        # Highlight laugh segments
        for seg in self.laugh_segments:
            axes[1].axvspan(seg['start'], seg['end'], alpha=0.2, color='red')
        
        # Energy over time
        hop_length = 512
        rms = librosa.feature.rms(y=self.y, hop_length=hop_length)[0]
        times_rms = librosa.frames_to_time(np.arange(len(rms)), sr=self.sr, hop_length=hop_length)
        
        axes[2].plot(times_rms, rms, color='green', linewidth=1)
        axes[2].set_ylabel('Energy (RMS)')
        axes[2].set_xlabel('Time (seconds)')
        axes[2].set_title('Audio Energy')
        axes[2].set_xlim([0, self.duration])
        
        # Highlight laugh segments
        for seg in self.laugh_segments:
            axes[2].axvspan(seg['start'], seg['end'], alpha=0.3, color='red')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {output_file}")
        
        return fig


def main():
    """Main function to run laughter detection"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Detect and analyze laughter in audio files')
    parser.add_argument('audio_file', help='Path to audio file')
    parser.add_argument('-s', '--sensitivity', type=float, default=0.5,
                       help='Detection sensitivity (0-1, default: 0.5)')
    parser.add_argument('-o', '--output', default='laugh_analysis.json',
                       help='Output JSON file (default: laugh_analysis.json)')
    parser.add_argument('-v', '--visualize', action='store_true',
                       help='Create visualization')
    parser.add_argument('--viz-output', default='laugh_visualization.png',
                       help='Visualization output file (default: laugh_visualization.png)')
    
    args = parser.parse_args()
    
    # Create detector
    detector = LaughDetector(args.audio_file, sensitivity=args.sensitivity)
    
    # Detect laughter
    detector.detect_laughter_simple()
    
    # Print results
    detector.print_results()
    
    # Save results
    detector.save_results(args.output)
    
    # Create visualization if requested
    if args.visualize:
        detector.visualize(args.viz_output)


if __name__ == '__main__':
    main()
