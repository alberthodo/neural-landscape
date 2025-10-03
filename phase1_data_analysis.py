#!/usr/bin/env python3
"""
Phase 1: Data Analysis & Preprocessing Setup
Neural Landscape Visualization Project

This script performs comprehensive analysis of the ds003688 dataset and macaque mesh
to understand data structure, coordinate systems, and preprocessing requirements.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
import nibabel as nib
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class DataAnalyzer:
    """Comprehensive data analysis for neural landscape project"""
    
    def __init__(self, project_root="/Users/alberthodo/Documents/GitHub/neural-landscape"):
        self.project_root = Path(project_root)
        self.dataset_path = self.project_root / "ds003688-master"
        self.mesh_path = self.project_root / "Macaque_Human_Homologs_M9_4mg8Z"
        self.results = {}
        
    def analyze_dataset_structure(self):
        """Analyze the ds003688 dataset structure and extract key information"""
        print("=" * 60)
        print("PHASE 1.1: DATASET STRUCTURE ANALYSIS")
        print("=" * 60)
        
        # Check if dataset exists
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found at {self.dataset_path}")
        
        # Analyze dataset structure
        dataset_info = {
            "dataset_path": str(self.dataset_path),
            "exists": True,
            "subjects": [],
            "sessions": {},
            "total_size": 0
        }
        
        # Count subjects and sessions
        for subject_dir in self.dataset_path.glob("sub-*"):
            if subject_dir.is_dir():
                subject_id = subject_dir.name
                dataset_info["subjects"].append(subject_id)
                
                # Analyze sessions for each subject
                sessions = []
                for session_dir in subject_dir.glob("ses-*"):
                    if session_dir.is_dir():
                        sessions.append(session_dir.name)
                
                dataset_info["sessions"][subject_id] = sessions
        
        # Focus on sub-01 for detailed analysis
        sub01_path = self.dataset_path / "sub-01"
        if sub01_path.exists():
            print(f"Found {len(dataset_info['subjects'])} subjects in dataset")
            print(f"Focusing on sub-01 for detailed analysis")
            
            # Analyze sub-01 sessions
            sub01_sessions = dataset_info["sessions"]["sub-01"]
            print(f"Sub-01 sessions: {sub01_sessions}")
            
            # Analyze iEEG data structure
            ieeg_path = sub01_path / "ses-iemu" / "ieeg"
            if ieeg_path.exists():
                ieeg_files = list(ieeg_path.glob("*"))
                print(f"iEEG files found: {len(ieeg_files)}")
                
                # List all iEEG files
                for file in ieeg_files:
                    try:
                        # Handle symlinks (Git Annex files)
                        if file.is_symlink():
                            try:
                                # Try to get size from symlink target
                                target_size = file.resolve().stat().st_size
                                print(f"  - {file.name} (symlink, {target_size / 1024 / 1024:.1f} MB)")
                            except FileNotFoundError:
                                print(f"  - {file.name} (symlink, content not retrieved)")
                        else:
                            size_mb = file.stat().st_size / 1024 / 1024
                            print(f"  - {file.name} ({size_mb:.1f} MB)")
                    except (FileNotFoundError, OSError) as e:
                        print(f"  - {file.name} (error accessing file: {e})")
        
        self.results["dataset_structure"] = dataset_info
        return dataset_info
    
    def analyze_electrode_data(self):
        """Analyze electrode coordinates and channel information"""
        print("\n" + "=" * 60)
        print("PHASE 1.1: ELECTRODE DATA ANALYSIS")
        print("=" * 60)
        
        # Load electrode coordinates
        electrodes_file = self.dataset_path / "sub-01" / "ses-iemu" / "ieeg" / "sub-01_ses-iemu_acq-clinical_electrodes.tsv"
        
        if not electrodes_file.exists():
            raise FileNotFoundError(f"Electrodes file not found: {electrodes_file}")
        
        # Read electrode data
        try:
            electrodes_df = pd.read_csv(electrodes_file, sep='\t')
        except FileNotFoundError:
            print(f"Warning: Could not read electrode file: {electrodes_file}")
            print("This may be due to Git Annex content not being retrieved.")
            return None
        
        print(f"Total electrodes: {len(electrodes_df)}")
        print(f"Electrode columns: {list(electrodes_df.columns)}")
        
        # Analyze electrode coordinates
        coords = electrodes_df[['x', 'y', 'z']].values
        coord_stats = {
            "count": len(coords),
            "x_range": [coords[:, 0].min(), coords[:, 0].max()],
            "y_range": [coords[:, 1].min(), coords[:, 1].max()],
            "z_range": [coords[:, 2].min(), coords[:, 2].max()],
            "coordinate_space": "Unknown (needs investigation)"
        }
        
        print(f"Coordinate ranges:")
        print(f"  X: {coord_stats['x_range'][0]:.2f} to {coord_stats['x_range'][1]:.2f}")
        print(f"  Y: {coord_stats['y_range'][0]:.2f} to {coord_stats['y_range'][1]:.2f}")
        print(f"  Z: {coord_stats['z_range'][0]:.2f} to {coord_stats['z_range'][1]:.2f}")
        
        # Analyze electrode groups
        electrode_groups = {}
        for name in electrodes_df['name']:
            # Extract group prefix (e.g., 'AR' from 'AR1')
            group = ''.join([c for c in name if c.isalpha()])
            if group not in electrode_groups:
                electrode_groups[group] = []
            electrode_groups[group].append(name)
        
        print(f"\nElectrode groups found: {list(electrode_groups.keys())}")
        for group, electrodes in electrode_groups.items():
            print(f"  {group}: {len(electrodes)} electrodes")
        
        # Analyze electrode sizes
        if 'size' in electrodes_df.columns:
            size_stats = {
                "mean": electrodes_df['size'].mean(),
                "std": electrodes_df['size'].std(),
                "min": electrodes_df['size'].min(),
                "max": electrodes_df['size'].max()
            }
            print(f"\nElectrode size statistics:")
            print(f"  Mean: {size_stats['mean']:.3f} mm")
            print(f"  Std: {size_stats['std']:.3f} mm")
            print(f"  Range: {size_stats['min']:.3f} to {size_stats['max']:.3f} mm")
        
        electrode_analysis = {
            "total_electrodes": len(electrodes_df),
            "coordinate_stats": coord_stats,
            "groups": electrode_groups,
            "size_stats": size_stats if 'size' in electrodes_df.columns else None,
            "dataframe": electrodes_df
        }
        
        self.results["electrode_analysis"] = electrode_analysis
        return electrode_analysis
    
    def analyze_channel_data(self):
        """Analyze channel information and recording parameters"""
        print("\n" + "=" * 60)
        print("PHASE 1.1: CHANNEL DATA ANALYSIS")
        print("=" * 60)
        
        # Load channel information
        channels_file = self.dataset_path / "sub-01" / "ses-iemu" / "ieeg" / "sub-01_ses-iemu_task-film_acq-clinical_run-1_channels.tsv"
        
        if not channels_file.exists():
            raise FileNotFoundError(f"Channels file not found: {channels_file}")
        
        # Read channel data
        try:
            channels_df = pd.read_csv(channels_file, sep='\t')
        except FileNotFoundError:
            print(f"Warning: Could not read channels file: {channels_file}")
            print("This may be due to Git Annex content not being retrieved.")
            return None
        
        print(f"Total channels: {len(channels_df)}")
        print(f"Channel columns: {list(channels_df.columns)}")
        
        # Analyze channel types
        channel_types = channels_df['type'].value_counts()
        print(f"\nChannel types:")
        for channel_type, count in channel_types.items():
            print(f"  {channel_type}: {count}")
        
        # Analyze channel status
        if 'status' in channels_df.columns:
            status_counts = channels_df['status'].value_counts()
            print(f"\nChannel status:")
            for status, count in status_counts.items():
                print(f"  {status}: {count}")
        
        # Analyze sampling frequencies
        if 'sampling_frequency' in channels_df.columns:
            sampling_freqs = channels_df['sampling_frequency'].unique()
            print(f"\nSampling frequencies: {sampling_freqs}")
        
        # Analyze frequency bands
        if 'low_cutoff' in channels_df.columns and 'high_cutoff' in channels_df.columns:
            print(f"\nFrequency band analysis:")
            print(f"  Low cutoff range: {channels_df['low_cutoff'].min()} to {channels_df['low_cutoff'].max()}")
            print(f"  High cutoff range: {channels_df['high_cutoff'].min()} to {channels_df['high_cutoff'].max()}")
        
        channel_analysis = {
            "total_channels": len(channels_df),
            "channel_types": channel_types.to_dict(),
            "status_counts": status_counts.to_dict() if 'status' in channels_df.columns else None,
            "sampling_frequencies": sampling_freqs.tolist() if 'sampling_frequency' in channels_df.columns else None,
            "dataframe": channels_df
        }
        
        self.results["channel_analysis"] = channel_analysis
        return channel_analysis
    
    def analyze_recording_metadata(self):
        """Analyze recording metadata and parameters"""
        print("\n" + "=" * 60)
        print("PHASE 1.1: RECORDING METADATA ANALYSIS")
        print("=" * 60)
        
        # Load recording metadata
        metadata_file = self.dataset_path / "sub-01" / "ses-iemu" / "ieeg" / "sub-01_ses-iemu_task-film_acq-clinical_run-1_ieeg.json"
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        # Read metadata
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
        except FileNotFoundError:
            print(f"Warning: Could not read metadata file: {metadata_file}")
            print("This may be due to Git Annex content not being retrieved.")
            return None
        
        print("Recording metadata:")
        for key, value in metadata.items():
            print(f"  {key}: {value}")
        
        # Extract key parameters
        recording_params = {
            "sampling_frequency": metadata.get("SamplingFrequency", "Unknown"),
            "duration": metadata.get("RecordingDuration", "Unknown"),
            "task": metadata.get("TaskName", "Unknown"),
            "institution": metadata.get("InstitutionName", "Unknown"),
            "manufacturer": metadata.get("Manufacturer", "Unknown"),
            "seeg_channels": metadata.get("SEEGChannelCount", "Unknown"),
            "total_channels": sum([
                metadata.get("SEEGChannelCount", 0),
                metadata.get("EOGChannelCount", 0),
                metadata.get("ECGChannelCount", 0),
                metadata.get("EMGChannelCount", 0),
                metadata.get("MiscChannelCount", 0),
                metadata.get("TriggerChannelCount", 0)
            ])
        }
        
        print(f"\nKey recording parameters:")
        for key, value in recording_params.items():
            print(f"  {key}: {value}")
        
        self.results["recording_metadata"] = {
            "raw_metadata": metadata,
            "extracted_params": recording_params
        }
        return recording_params
    
    def analyze_mesh_data(self):
        """Analyze the macaque mesh format and coordinate system"""
        print("\n" + "=" * 60)
        print("PHASE 1.2: MESH DATA ANALYSIS")
        print("=" * 60)
        
        # Check if mesh exists
        if not self.mesh_path.exists():
            raise FileNotFoundError(f"Mesh directory not found: {self.mesh_path}")
        
        # Find mesh files
        mesh_files = list(self.mesh_path.rglob("*.gii"))
        print(f"Found {len(mesh_files)} mesh files:")
        
        mesh_analysis = {}
        
        for mesh_file in mesh_files:
            print(f"  - {mesh_file.name}")
            
            try:
                # Load mesh using nibabel
                mesh = nib.load(mesh_file)
                
                # Extract mesh information
                mesh_info = {
                    "file_path": str(mesh_file),
                    "file_size": mesh_file.stat().st_size / 1024 / 1024,  # MB
                    "n_vertices": mesh.darrays[0].data.shape[0] if len(mesh.darrays) > 0 else 0,
                    "n_faces": mesh.darrays[1].data.shape[0] if len(mesh.darrays) > 1 else 0,
                    "coordinate_space": "Unknown (needs investigation)",
                    "mesh_type": "Surface mesh"
                }
                
                print(f"    Vertices: {mesh_info['n_vertices']:,}")
                print(f"    Faces: {mesh_info['n_faces']:,}")
                print(f"    File size: {mesh_info['file_size']:.1f} MB")
                
                # Analyze vertex coordinates if available
                if len(mesh.darrays) > 0:
                    vertices = mesh.darrays[0].data
                    if vertices.ndim == 2 and vertices.shape[1] == 3:
                        coord_stats = {
                            "x_range": [vertices[:, 0].min(), vertices[:, 0].max()],
                            "y_range": [vertices[:, 1].min(), vertices[:, 1].max()],
                            "z_range": [vertices[:, 2].min(), vertices[:, 2].max()]
                        }
                        mesh_info["coordinate_stats"] = coord_stats
                        
                        print(f"    Coordinate ranges:")
                        print(f"      X: {coord_stats['x_range'][0]:.2f} to {coord_stats['x_range'][1]:.2f}")
                        print(f"      Y: {coord_stats['y_range'][0]:.2f} to {coord_stats['y_range'][1]:.2f}")
                        print(f"      Z: {coord_stats['z_range'][0]:.2f} to {coord_stats['z_range'][1]:.2f}")
                
                mesh_analysis[mesh_file.name] = mesh_info
                
            except Exception as e:
                print(f"    Error loading mesh: {e}")
                mesh_analysis[mesh_file.name] = {"error": str(e)}
        
        self.results["mesh_analysis"] = mesh_analysis
        return mesh_analysis
    
    def analyze_coordinate_systems(self):
        """Analyze coordinate system alignment between electrodes and mesh"""
        print("\n" + "=" * 60)
        print("PHASE 1.3: COORDINATE SYSTEM ALIGNMENT ANALYSIS")
        print("=" * 60)
        
        # Get electrode coordinates
        if "electrode_analysis" not in self.results:
            self.analyze_electrode_data()
        
        electrode_coords = self.results["electrode_analysis"]["dataframe"][['x', 'y', 'z']].values
        
        # Get mesh coordinates
        if "mesh_analysis" not in self.results:
            self.analyze_mesh_data()
        
        # Find the main mesh file (largest one)
        main_mesh = None
        max_vertices = 0
        for mesh_name, mesh_info in self.results["mesh_analysis"].items():
            if "n_vertices" in mesh_info and mesh_info["n_vertices"] > max_vertices:
                max_vertices = mesh_info["n_vertices"]
                main_mesh = mesh_name
        
        if main_mesh is None:
            print("No suitable mesh found for coordinate analysis")
            return None
        
        print(f"Using mesh: {main_mesh}")
        
        # Load mesh vertices
        mesh_file = None
        for mesh_path in self.mesh_path.rglob("*.gii"):
            if mesh_path.name == main_mesh:
                mesh_file = mesh_path
                break
        
        if mesh_file is None:
            print("Mesh file not found")
            return None
        
        try:
            mesh = nib.load(mesh_file)
            mesh_vertices = mesh.darrays[0].data
            
            print(f"Electrode coordinates shape: {electrode_coords.shape}")
            print(f"Mesh vertices shape: {mesh_vertices.shape}")
            
            # Analyze coordinate ranges
            print(f"\nElectrode coordinate ranges:")
            print(f"  X: {electrode_coords[:, 0].min():.2f} to {electrode_coords[:, 0].max():.2f}")
            print(f"  Y: {electrode_coords[:, 1].min():.2f} to {electrode_coords[:, 1].max():.2f}")
            print(f"  Z: {electrode_coords[:, 2].min():.2f} to {electrode_coords[:, 2].max():.2f}")
            
            print(f"\nMesh vertex ranges:")
            print(f"  X: {mesh_vertices[:, 0].min():.2f} to {mesh_vertices[:, 0].max():.2f}")
            print(f"  Y: {mesh_vertices[:, 1].min():.2f} to {mesh_vertices[:, 1].max():.2f}")
            print(f"  Z: {mesh_vertices[:, 2].min():.2f} to {mesh_vertices[:, 2].max():.2f}")
            
            # Calculate distances between electrode and mesh coordinate ranges
            electrode_center = np.mean(electrode_coords, axis=0)
            mesh_center = np.mean(mesh_vertices, axis=0)
            center_distance = np.linalg.norm(electrode_center - mesh_center)
            
            print(f"\nCoordinate system analysis:")
            print(f"  Electrode center: {electrode_center}")
            print(f"  Mesh center: {mesh_center}")
            print(f"  Center distance: {center_distance:.2f}")
            
            # Check if coordinate systems are aligned
            if center_distance > 100:  # Arbitrary threshold
                print("  WARNING: Large distance between coordinate centers - systems likely misaligned")
            else:
                print("  Coordinate systems appear relatively aligned")
            
            coordinate_analysis = {
                "electrode_coords": electrode_coords,
                "mesh_vertices": mesh_vertices,
                "electrode_center": electrode_center.tolist(),
                "mesh_center": mesh_center.tolist(),
                "center_distance": center_distance,
                "alignment_status": "misaligned" if center_distance > 100 else "aligned"
            }
            
            self.results["coordinate_analysis"] = coordinate_analysis
            return coordinate_analysis
            
        except Exception as e:
            print(f"Error analyzing coordinate systems: {e}")
            return None
    
    def validate_data_quality(self):
        """Validate data quality and identify preprocessing requirements"""
        print("\n" + "=" * 60)
        print("PHASE 1.4: DATA QUALITY VALIDATION")
        print("=" * 60)
        
        quality_issues = []
        preprocessing_requirements = []
        
        # Check electrode data quality
        if "electrode_analysis" in self.results:
            electrode_df = self.results["electrode_analysis"]["dataframe"]
            
            # Check for missing coordinates
            missing_coords = electrode_df[['x', 'y', 'z']].isnull().any(axis=1).sum()
            if missing_coords > 0:
                quality_issues.append(f"Missing coordinates in {missing_coords} electrodes")
            
            # Check for duplicate coordinates
            coords = electrode_df[['x', 'y', 'z']].values
            unique_coords = np.unique(coords, axis=0)
            if len(unique_coords) < len(coords):
                quality_issues.append(f"Duplicate coordinates found: {len(coords) - len(unique_coords)} duplicates")
            
            # Check coordinate ranges
            coord_ranges = {
                'x': [coords[:, 0].min(), coords[:, 0].max()],
                'y': [coords[:, 1].min(), coords[:, 1].max()],
                'z': [coords[:, 2].min(), coords[:, 2].max()]
            }
            
            for axis, (min_val, max_val) in coord_ranges.items():
                if abs(min_val) > 1000 or abs(max_val) > 1000:
                    quality_issues.append(f"Large coordinate values in {axis} axis: {min_val:.2f} to {max_val:.2f}")
        
        # Check channel data quality
        if "channel_analysis" in self.results:
            channel_df = self.results["channel_analysis"]["dataframe"]
            
            # Check for bad channels
            if 'status' in channel_df.columns:
                bad_channels = channel_df[channel_df['status'] == 'bad']
                if len(bad_channels) > 0:
                    quality_issues.append(f"Bad channels found: {len(bad_channels)}")
                    preprocessing_requirements.append("Exclude bad channels during preprocessing")
            
            # Check sampling frequency consistency
            if 'sampling_frequency' in channel_df.columns:
                unique_freqs = channel_df['sampling_frequency'].unique()
                if len(unique_freqs) > 1:
                    quality_issues.append(f"Inconsistent sampling frequencies: {unique_freqs}")
        
        # Check recording metadata
        if "recording_metadata" in self.results:
            metadata = self.results["recording_metadata"]["raw_metadata"]
            
            # Check recording duration
            duration = metadata.get("RecordingDuration", 0)
            if duration < 60:  # Less than 1 minute
                quality_issues.append(f"Short recording duration: {duration} seconds")
            elif duration > 3600:  # More than 1 hour
                quality_issues.append(f"Long recording duration: {duration} seconds")
                preprocessing_requirements.append("Consider temporal downsampling for long recordings")
            
            # Check sampling frequency
            sampling_freq = metadata.get("SamplingFrequency", 0)
            if sampling_freq < 1000:
                quality_issues.append(f"Low sampling frequency: {sampling_freq} Hz")
            elif sampling_freq > 5000:
                quality_issues.append(f"High sampling frequency: {sampling_freq} Hz")
                preprocessing_requirements.append("Consider frequency downsampling")
        
        # Check mesh data quality
        if "mesh_analysis" in self.results:
            for mesh_name, mesh_info in self.results["mesh_analysis"].items():
                if "error" in mesh_info:
                    quality_issues.append(f"Mesh loading error for {mesh_name}: {mesh_info['error']}")
                elif mesh_info.get("n_vertices", 0) < 1000:
                    quality_issues.append(f"Low vertex count in {mesh_name}: {mesh_info['n_vertices']}")
                elif mesh_info.get("n_vertices", 0) > 100000:
                    quality_issues.append(f"High vertex count in {mesh_name}: {mesh_info['n_vertices']}")
                    preprocessing_requirements.append("Consider mesh decimation for performance")
        
        # Check coordinate system alignment
        if "coordinate_analysis" in self.results:
            coord_analysis = self.results["coordinate_analysis"]
            if coord_analysis["alignment_status"] == "misaligned":
                quality_issues.append("Electrode and mesh coordinate systems are misaligned")
                preprocessing_requirements.append("Implement coordinate transformation pipeline")
        
        # Print results
        print("Data quality issues found:")
        if quality_issues:
            for issue in quality_issues:
                print(f"  - {issue}")
        else:
            print("  No major quality issues detected")
        
        print("\nPreprocessing requirements identified:")
        if preprocessing_requirements:
            for req in preprocessing_requirements:
                print(f"  - {req}")
        else:
            print("  No specific preprocessing requirements identified")
        
        quality_validation = {
            "issues": quality_issues,
            "preprocessing_requirements": preprocessing_requirements,
            "overall_quality": "good" if len(quality_issues) == 0 else "needs_attention"
        }
        
        self.results["quality_validation"] = quality_validation
        return quality_validation
    
    def generate_analysis_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "=" * 60)
        print("PHASE 1: COMPREHENSIVE ANALYSIS REPORT")
        print("=" * 60)
        
        # Create report directory
        report_dir = self.project_root / "analysis_reports"
        report_dir.mkdir(exist_ok=True)
        
        # Generate timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create summary report
        report = {
            "timestamp": timestamp,
            "project": "Neural Landscape Visualization",
            "phase": "Phase 1 - Data Analysis & Preprocessing Setup",
            "dataset": "ds003688-master",
            "subject": "sub-01",
            "mesh": "Macaque_Human_Homologs_M9_4mg8Z",
            "analysis_results": self.results
        }
        
        # Save report to JSON
        report_file = report_dir / f"phase1_analysis_report_{timestamp}.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Analysis report saved to: {report_file}")
        
        # Generate summary
        print("\n" + "=" * 60)
        print("PHASE 1 SUMMARY")
        print("=" * 60)
        
        if "dataset_structure" in self.results:
            ds_info = self.results["dataset_structure"]
            print(f"Dataset: {ds_info['dataset_path']}")
            print(f"Subjects: {len(ds_info['subjects'])}")
            print(f"Focus subject: sub-01")
        
        if "electrode_analysis" in self.results:
            elec_info = self.results["electrode_analysis"]
            print(f"Electrodes: {elec_info['total_electrodes']}")
            print(f"Electrode groups: {len(elec_info['groups'])}")
        
        if "channel_analysis" in self.results:
            chan_info = self.results["channel_analysis"]
            print(f"Channels: {chan_info['total_channels']}")
            print(f"Channel types: {len(chan_info['channel_types'])}")
        
        if "recording_metadata" in self.results:
            rec_info = self.results["recording_metadata"]["extracted_params"]
            print(f"Recording duration: {rec_info['duration']} seconds")
            print(f"Sampling frequency: {rec_info['sampling_frequency']} Hz")
            print(f"Task: {rec_info['task']}")
        
        if "mesh_analysis" in self.results:
            mesh_info = self.results["mesh_analysis"]
            print(f"Mesh files: {len(mesh_info)}")
            for mesh_name, mesh_data in mesh_info.items():
                if "n_vertices" in mesh_data:
                    print(f"  {mesh_name}: {mesh_data['n_vertices']:,} vertices")
        
        if "quality_validation" in self.results:
            quality = self.results["quality_validation"]
            print(f"Data quality: {quality['overall_quality']}")
            print(f"Issues found: {len(quality['issues'])}")
            print(f"Preprocessing requirements: {len(quality['preprocessing_requirements'])}")
        
        print(f"\nDetailed report saved to: {report_file}")
        print("Phase 1 analysis complete!")
        
        return report
    
    def run_phase1_analysis(self):
        """Run complete Phase 1 analysis"""
        print("Starting Phase 1: Data Analysis & Preprocessing Setup")
        print("=" * 60)
        
        try:
            # Run all analysis steps
            self.analyze_dataset_structure()
            self.analyze_electrode_data()
            self.analyze_channel_data()
            self.analyze_recording_metadata()
            self.analyze_mesh_data()
            self.analyze_coordinate_systems()
            self.validate_data_quality()
            
            # Generate comprehensive report
            report = self.generate_analysis_report()
            
            return report
            
        except Exception as e:
            print(f"Error during Phase 1 analysis: {e}")
            raise

def main():
    """Main function to run Phase 1 analysis"""
    analyzer = DataAnalyzer()
    report = analyzer.run_phase1_analysis()
    return report

if __name__ == "__main__":
    main()
