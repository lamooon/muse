import os
import shutil
import yaml
import soundfile as sf
import numpy as np
from multiprocessing import Pool, cpu_count
import time

slakh_dir = '/Volumes/T7/dataset/slakh'
output_dir = '/Volumes/T7/dataset/slakh_bass'
subsets = ['train', 'validation', 'test']

def process_track(args):
    subset, track_name, subset_dir, output_subset_dir = args
    track_path = os.path.join(subset_dir, track_name)
    
    if not os.path.isdir(track_path):
        return
    
    metadata_path = os.path.join(track_path, 'metadata.yaml')
    if not os.path.exists(metadata_path):
        return
        
    try:
        with open(metadata_path, 'r') as f:
            metadata = yaml.safe_load(f)
    except Exception as e:
        print(f"Error reading metadata for {track_name}: {e}")
        return

    bass_stems = []
    if 'stems' in metadata:
        for stem_name, stem_data in metadata['stems'].items():
            if stem_data.get('inst_class') == 'Bass':
                bass_stems.append(stem_name)
    
    if not bass_stems:
        return

    output_track_dir = os.path.join(output_subset_dir, track_name)
    if not os.path.exists(output_track_dir):
        try:
            os.makedirs(output_track_dir, exist_ok=True)
        except FileExistsError:
            pass 

    # Copy mix.flac
    src_mix = os.path.join(track_path, 'mix.flac')
    dst_mix = os.path.join(output_track_dir, 'mix.flac')
    
    if os.path.exists(src_mix):
         if not os.path.exists(dst_mix):
             shutil.copy2(src_mix, dst_mix)

    # Process bass stems
    output_bass_path = os.path.join(output_track_dir, 'bass.flac')
    current_stems_dir = os.path.join(track_path, 'stems')

    if len(bass_stems) == 1:
        stem_file = bass_stems[0] + '.flac'
        src_stem = os.path.join(current_stems_dir, stem_file)
        if os.path.exists(src_stem):
            if not os.path.exists(output_bass_path):
                shutil.copy2(src_stem, output_bass_path)
    else:
        mixed_audio = None
        sr = None
        valid_stems = []
        for stem_name in bass_stems:
            stem_file = stem_name + '.flac'
            src_stem = os.path.join(current_stems_dir, stem_file)
            if os.path.exists(src_stem):
                valid_stems.append(src_stem)
        
        if valid_stems:
             if not os.path.exists(output_bass_path):
                for src_stem in valid_stems:
                    try:
                        audio, samplerate = sf.read(src_stem)
                        if mixed_audio is None:
                            mixed_audio = audio
                            sr = samplerate
                        else:
                            if samplerate != sr:
                                mixed_audio = None
                                break
                            
                            # Pad arrays to match length if needed
                            if len(audio) > len(mixed_audio):
                                pad_len = len(audio) - len(mixed_audio)
                                mixed_audio = np.pad(mixed_audio, ((0, pad_len), (0,0)) if mixed_audio.ndim > 1 else (0, pad_len), 'constant')
                                mixed_audio += audio
                            elif len(audio) < len(mixed_audio):
                                pad_len = len(mixed_audio) - len(audio)
                                audio = np.pad(audio, ((0, pad_len), (0,0)) if audio.ndim > 1 else (0, pad_len), 'constant')
                                mixed_audio += audio
                            else:
                                mixed_audio += audio
                    except Exception as e:
                        print(f"Error processing audio for {track_name}: {e}")

                if mixed_audio is not None and sr is not None:
                    sf.write(output_bass_path, mixed_audio, sr)

    # Copy metadata.yaml
    src_metadata = metadata_path
    dst_metadata = os.path.join(output_track_dir, 'metadata.yaml')
    if not os.path.exists(dst_metadata):
        shutil.copy2(src_metadata, dst_metadata)

def create_slakh_bass():
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    tasks = []

    for subset in subsets:
        subset_dir = os.path.join(slakh_dir, subset)
        if not os.path.exists(subset_dir):
            print(f"Subset directory not found: {subset_dir}")
            continue
            
        output_subset_dir = os.path.join(output_dir, subset)
        if not os.path.exists(output_subset_dir):
            os.makedirs(output_subset_dir)
            
        print(f"Scanning subset: {subset}")
        
        for track_name in os.listdir(subset_dir):
             tasks.append((subset, track_name, subset_dir, output_subset_dir))
    
    print(f"Found {len(tasks)} tracks to process.")
    
    # Use substantially more processes if available, but limit to reasonable number to avoid disk thrashing
    num_processes = min(cpu_count(), 16) 
    print(f"Starting processing with {num_processes} processes...")
    
    start_time = time.time()
    with Pool(processes=num_processes) as pool:
        # map_async is good, but simple map or imap is fine here. 
        # Using imap_unordered to maybe get faster completion
        list(pool.imap_unordered(process_track, tasks))
        
    end_time = time.time()
    print(f"Completed in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    create_slakh_bass()
