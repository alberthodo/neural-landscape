#!/usr/bin/env python3
"""
Phase 2: Data Preprocessing Pipeline
Neural Landscape Visualization Project

This script implements the data preprocessing pipeline as specified in the detailed plan:
- Load and preprocess iEEG data using MNE-Python
- Extract high gamma power and other frequency bands
- Implement coordinate transformation for electrode-to-mesh mapping
- Export processed data for web visualization
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import mne
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import nibabel as nib
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class DataPreprocessor:
    """Data preprocessing pipeline for neural landscape visualization"""
    
    def __init__(self, project_root="/Users/alberthodo/Documents/GitHub/neural-landscape"):
        self.project_root = Path(project_root)
        self.dataset_path = self.project_root / "ds003688-fresh"
        self.mesh_path = self.project_root / "Macaque_Human_Homologs_M9_4mg8Z"
        self.output_path = self.project_root / "data" / "processed"
        self.output_path.mkdir(parents=True, exist_ok=True)
        
    def load_neural_data(self):
        """Load and preprocess iEEG data using MNE-Python"""
        print("=" * 60)
        print("PHASE 2.1: NEURAL DATA PROCESSING")
        print("=" * 60)
        
        # Load iEEG data
        eeg_file = self.dataset_path / "sub-01/ses-iemu/ieeg/sub-01_ses-iemu_task-film_acq-clinical_run-1_ieeg.vhdr"
        
        if not eeg_file.exists():
            raise FileNotFoundError(f"EEG file not found: {eeg_file}")
        
        print(f"Loading EEG data from: {eeg_file}")
        raw = mne.io.read_raw_brainvision(eeg_file, preload=True)
        
        print(f"Raw data loaded: {len(raw.ch_names)} channels, {raw.times[-1]:.1f}s duration")
        print(f"Sampling frequency: {raw.info['sfreq']} Hz")
        
        # Filter and preprocess
        print("\nApplying filters...")
        raw.filter(0.5, 150)  # Bandpass filter
        raw.notch_filter(50)  # Remove line noise
        
        # Exclude bad channels
        bad_channels = ['AR8', 'MFL15']  # From Phase 1 analysis
        if bad_channels:
            print(f"Excluding bad channels: {bad_channels}")
            raw.drop_channels(bad_channels)
        
        # Re-reference to common average
        print("Re-referencing to common average...")
        raw.set_eeg_reference('average', projection=True)
        raw.apply_proj()
        
        print(f"After preprocessing: {len(raw.ch_names)} channels")
        
        return raw
    
    def extract_frequency_features(self, raw, frame_rate=30.0):
        """Extract frequency band features for visualization"""
        print("\n" + "=" * 60)
        print("PHASE 2.1: FREQUENCY FEATURE EXTRACTION")
        print("=" * 60)
        
        # Define frequency bands
        freq_bands = {
            'high_gamma': (70, 150),  # Primary feature
            'beta': (13, 30),        # Secondary feature
            'alpha': (8, 13)         # Tertiary feature
        }
        
        features = {}
        
        for band_name, (low_freq, high_freq) in freq_bands.items():
            print(f"Extracting {band_name} power ({low_freq}-{high_freq} Hz)...")
            
            # Filter to frequency band
            raw_band = raw.copy().filter(low_freq, high_freq)
            
            # Compute power using Hilbert transform
            raw_band.apply_hilbert(envelope=True)
            power_data = np.abs(raw_band.get_data()) ** 2
            
            # Downsample to target frame rate
            original_sfreq = raw.info['sfreq']
            downsample_factor = int(original_sfreq / frame_rate)
            
            if downsample_factor > 1:
                # Simple decimation (could be improved with proper anti-aliasing)
                power_data = power_data[:, ::downsample_factor]
            
            # Smooth across time
            for ch_idx in range(power_data.shape[0]):
                power_data[ch_idx, :] = gaussian_filter1d(power_data[ch_idx, :], sigma=2.0)
            
            features[band_name] = power_data
            print(f"  {band_name}: {power_data.shape} (channels × frames)")
        
        return features, frame_rate
    
    def load_electrode_coordinates(self):
        """Load electrode coordinates from TSV file"""
        print("\n" + "=" * 60)
        print("PHASE 2.2: ELECTRODE COORDINATE LOADING")
        print("=" * 60)
        
        electrodes_file = self.dataset_path / "sub-01/ses-iemu/ieeg/sub-01_ses-iemu_acq-clinical_electrodes.tsv"
        
        if not electrodes_file.exists():
            raise FileNotFoundError(f"Electrodes file not found: {electrodes_file}")
        
        electrodes_df = pd.read_csv(electrodes_file, sep='\t')
        electrode_coords = electrodes_df[['x', 'y', 'z']].values
        
        print(f"Loaded {len(electrode_coords)} electrode coordinates")
        print(f"Coordinate ranges:")
        print(f"  X: {electrode_coords[:, 0].min():.2f} to {electrode_coords[:, 0].max():.2f}")
        print(f"  Y: {electrode_coords[:, 1].min():.2f} to {electrode_coords[:, 1].max():.2f}")
        print(f"  Z: {electrode_coords[:, 2].min():.2f} to {electrode_coords[:, 2].max():.2f}")
        
        return electrode_coords, electrodes_df
    
    def load_mesh_vertices(self):
        """Load mesh vertices from Gifti file"""
        print("\n" + "=" * 60)
        print("PHASE 2.2: MESH VERTEX LOADING")
        print("=" * 60)
        
        # Find mesh file
        mesh_files = list(self.mesh_path.rglob("*.gii"))
        if not mesh_files:
            raise FileNotFoundError("No mesh files found")
        
        mesh_file = mesh_files[0]  # Use first mesh file
        print(f"Loading mesh from: {mesh_file}")
        
        mesh = nib.load(mesh_file)
        mesh_vertices = mesh.darrays[0].data
        
        print(f"Loaded mesh with {len(mesh_vertices)} vertices")
        print(f"Mesh coordinate ranges:")
        print(f"  X: {mesh_vertices[:, 0].min():.2f} to {mesh_vertices[:, 0].max():.2f}")
        print(f"  Y: {mesh_vertices[:, 1].min():.2f} to {mesh_vertices[:, 1].max():.2f}")
        print(f"  Z: {mesh_vertices[:, 2].min():.2f} to {mesh_vertices[:, 2].max():.2f}")
        
        return mesh_vertices
    
    def map_electrodes_to_mesh(self, electrode_coords, mesh_vertices):
        """Map electrode coordinates to nearest mesh vertices"""
        print("\n" + "=" * 60)
        print("PHASE 2.2: COORDINATE TRANSFORMATION")
        print("=" * 60)
        
        # Create KD-tree for fast nearest neighbor search
        tree = cKDTree(mesh_vertices)
        distances, nearest_vertex_indices = tree.query(electrode_coords)
        
        print(f"Mapped {len(electrode_coords)} electrodes to mesh vertices")
        print(f"Average distance to nearest vertex: {distances.mean():.2f}")
        print(f"Maximum distance: {distances.max():.2f}")
        print(f"Minimum distance: {distances.min():.2f}")
        
        # Create mapping dictionary
        electrode_to_vertex = {
            i: int(nearest_vertex_indices[i]) for i in range(len(electrode_coords))
        }
        
        return electrode_to_vertex, distances
    
    def export_processed_data(self, features, electrode_coords, mesh_vertices, 
                            electrode_to_vertex, frame_rate):
        """Export processed data for web visualization"""
        print("\n" + "=" * 60)
        print("PHASE 2.3: DATA EXPORT FOR WEB")
        print("=" * 60)
        
        # Prepare data for export
        export_data = {
            'activity_data': {},
            'electrode_positions': electrode_coords.astype(np.float32),
            'mesh_vertices': mesh_vertices.astype(np.float32),
            'electrode_to_vertex_mapping': electrode_to_vertex,
            'frame_rate': frame_rate,
            'n_channels': len(electrode_coords),
            'n_frames': features['high_gamma'].shape[1],
            'n_vertices': len(mesh_vertices)
        }
        
        # Export activity data for each frequency band
        for band_name, power_data in features.items():
            # Normalize to 0-1 range
            power_normalized = (power_data - power_data.min()) / (power_data.max() - power_data.min())
            export_data['activity_data'][band_name] = power_normalized.astype(np.float32)
            print(f"Exported {band_name} data: {power_normalized.shape}")
        
        # Save as compressed numpy arrays
        output_file = self.output_path / "processed_neural_data.npz"
        np.savez_compressed(
            output_file,
            activity_high_gamma=export_data['activity_data']['high_gamma'],
            activity_beta=export_data['activity_data']['beta'],
            activity_alpha=export_data['activity_data']['alpha'],
            electrode_positions=export_data['electrode_positions'],
            mesh_vertices=export_data['mesh_vertices'],
            electrode_to_vertex_mapping=np.array(list(export_data['electrode_to_vertex_mapping'].values())),
            frame_rate=export_data['frame_rate'],
            n_channels=export_data['n_channels'],
            n_frames=export_data['n_frames'],
            n_vertices=export_data['n_vertices']
        )
        
        # Save metadata as JSON
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'frame_rate': frame_rate,
            'n_channels': len(electrode_coords),
            'n_frames': features['high_gamma'].shape[1],
            'n_vertices': len(mesh_vertices),
            'frequency_bands': list(features.keys()),
            'coordinate_ranges': {
                'electrodes': {
                    'x': [float(electrode_coords[:, 0].min()), float(electrode_coords[:, 0].max())],
                    'y': [float(electrode_coords[:, 1].min()), float(electrode_coords[:, 1].max())],
                    'z': [float(electrode_coords[:, 2].min()), float(electrode_coords[:, 2].max())]
                },
                'mesh': {
                    'x': [float(mesh_vertices[:, 0].min()), float(mesh_vertices[:, 0].max())],
                    'y': [float(mesh_vertices[:, 1].min()), float(mesh_vertices[:, 1].max())],
                    'z': [float(mesh_vertices[:, 2].min()), float(mesh_vertices[:, 2].max())]
                }
            }
        }
        
        metadata_file = self.output_path / "processing_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nData exported successfully:")
        print(f"  Main data file: {output_file}")
        print(f"  Metadata file: {metadata_file}")
        print(f"  File size: {output_file.stat().st_size / 1024 / 1024:.1f} MB")
        
        return export_data
    
    def run_phase2_preprocessing(self):
        """Run complete Phase 2 preprocessing pipeline"""
        print("Starting Phase 2: Data Preprocessing Pipeline")
        print("=" * 60)
        
        try:
            # Step 1: Load and preprocess neural data
            raw = self.load_neural_data()
            
            # Step 2: Extract frequency features
            features, frame_rate = self.extract_frequency_features(raw)
            
            # Step 3: Load electrode coordinates
            electrode_coords, electrodes_df = self.load_electrode_coordinates()
            
            # Step 4: Load mesh vertices
            mesh_vertices = self.load_mesh_vertices()
            
            # Step 5: Map electrodes to mesh
            electrode_to_vertex, distances = self.map_electrodes_to_mesh(electrode_coords, mesh_vertices)
            
            # Step 6: Export processed data
            export_data = self.export_processed_data(features, electrode_coords, mesh_vertices, 
                                                   electrode_to_vertex, frame_rate)
            
            print("\n" + "=" * 60)
            print("✅ PHASE 2 PREPROCESSING COMPLETE")
            print("=" * 60)
            print("All data processed and exported for web visualization")
            print("Ready for Phase 3: Frontend Development")
            
            return export_data
            
        except Exception as e:
            print(f"\n❌ Phase 2 preprocessing failed: {e}")
            raise

def main():
    """Main function to run Phase 2 preprocessing"""
    preprocessor = DataPreprocessor()
    export_data = preprocessor.run_phase2_preprocessing()
    return export_data

if __name__ == "__main__":
    main()
