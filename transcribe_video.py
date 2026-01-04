import sys
import whisper
from tqdm import tqdm

# Check if correct number of arguments provided
if len(sys.argv) != 4:
    print("Usage: python transcribe.py <model_size> <input_video_path> <output_text_path>")
    print("Model sizes: tiny, base, small, medium, large")
    print("Example: python transcribe.py small video.mp4 transcript.txt")
    sys.exit(1)

model_size = sys.argv[1]
input_path = sys.argv[2]
output_path = sys.argv[3]

# Validate model size
valid_models = ["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"]
if model_size not in valid_models:
    print(f"Error: Invalid model size '{model_size}'")
    print(f"Valid options: {', '.join(valid_models)}")
    sys.exit(1)

print(f"\nTranscribing {input_path}...")
print(f"Using {model_size} model (this may take a moment the first time)...\n")

# Load the model
model = whisper.load_model(model_size)

# Transcribe with progress bar
print("Transcribing... (this may take a while)")
result = model.transcribe(input_path, verbose=False)

# Write transcription to file with progress bar
print("\nWriting transcription to file...")
with open(output_path, 'w', encoding='utf-8') as f:
    for segment in tqdm(result['segments'], desc="Progress", unit="segment"):
        timestamp = f"[{segment['start']:.2f}s -> {segment['end']:.2f}s]"
        f.write(f"{timestamp} {segment['text']}\n")

print(f"\nTranscription complete! Saved to {output_path}")
print(f"Total segments: {len(result['segments'])}")
