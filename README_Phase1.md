# Phase 1: Data Analysis & Preprocessing Setup

This document describes the implementation of Phase 1 from the detailed implementation plan for the Neural Landscape Visualization project.

## Overview

Phase 1 focuses on comprehensive data analysis and preprocessing setup for the neural landscape visualization project using:
- **Dataset**: ds003688 (iEEG recordings from human subjects)
- **Subject**: sub-01 (103 SEEG channels, 7-minute film task recording)
- **Mesh**: Macaque cortical surface mesh (S1200.R.pial_MSMAll.32k_fs_LR.surf.gii)

## Files Created

### 1. `.gitignore`
Comprehensive gitignore file for the project covering:
- Python files and virtual environments
- Node.js dependencies
- Large data files (EEG, MRI, mesh files)
- IDE and OS files
- Build outputs and temporary files

### 2. `requirements.txt`
Python dependencies for Phase 1:
- Core scientific computing (numpy, scipy, pandas)
- Neuroimaging tools (nibabel, mne, nilearn)
- Visualization (matplotlib, seaborn, plotly)
- Data processing (h5py, tables, openpyxl)

### 3. `phase1_setup.py`
Setup script that:
- Validates Python version (3.8+)
- Checks all required dependencies
- Creates directory structure
- Validates data paths and files
- Validates mesh files

### 4. `phase1_data_analysis.py`
Comprehensive data analysis script that performs:

#### 1.1 Dataset Structure Analysis
- Analyzes ds003688 dataset structure
- Identifies subjects and sessions
- Focuses on sub-01 for detailed analysis
- Lists all iEEG files and their sizes

#### 1.2 Electrode Data Analysis
- Loads electrode coordinates from TSV file
- Analyzes coordinate ranges and statistics
- Identifies electrode groups (AR, AHR, PHR, etc.)
- Validates electrode data quality

#### 1.3 Channel Data Analysis
- Loads channel information and parameters
- Analyzes channel types (SEEG, EOG, ECG, EMG)
- Identifies bad channels and status
- Validates sampling frequencies and frequency bands

#### 1.4 Recording Metadata Analysis
- Loads recording parameters from JSON
- Extracts key information (duration, sampling rate, task)
- Validates recording quality and parameters

#### 1.5 Mesh Data Analysis
- Loads and analyzes Gifti mesh files
- Extracts vertex and face counts
- Analyzes coordinate ranges
- Validates mesh quality

#### 1.6 Coordinate System Alignment Analysis
- Compares electrode and mesh coordinate systems
- Calculates distance between coordinate centers
- Identifies alignment issues
- Provides transformation recommendations

#### 1.7 Data Quality Validation
- Identifies data quality issues
- Lists preprocessing requirements
- Validates coordinate systems
- Provides quality assessment

## Usage

### 1. Setup Environment
```bash
# Install dependencies
pip install -r requirements.txt

# Run setup validation
python phase1_setup.py
```

### 2. Run Phase 1 Analysis
```bash
# Run comprehensive data analysis
python phase1_data_analysis.py
```

## Expected Outputs

### 1. Analysis Reports
- JSON report saved to `analysis_reports/phase1_analysis_report_TIMESTAMP.json`
- Comprehensive analysis of all data components
- Quality validation results
- Preprocessing requirements

### 2. Console Output
- Detailed analysis of dataset structure
- Electrode and channel information
- Recording parameters
- Mesh analysis results
- Coordinate system alignment assessment
- Data quality validation

### 3. Directory Structure
```
neural-landscape/
├── analysis_reports/          # Generated analysis reports
├── data/
│   ├── processed/            # Processed data files
│   ├── exported/             # Exported data files
│   └── temp/                 # Temporary files
├── scripts/                  # Analysis scripts
├── notebooks/                # Jupyter notebooks
├── tests/                    # Test files
└── docs/                     # Documentation
```

## Key Findings Expected

### Dataset Analysis
- 103 SEEG electrodes with 3D coordinates
- 7-minute film task recording (420 seconds)
- 2048 Hz sampling rate
- Multiple electrode groups (AR, AHR, PHR, ITR, MFR, FOR, MFL, ACR, AHL)

### Mesh Analysis
- Right hemisphere pial surface mesh
- 32k vertices in fs_LR space
- Gifti format (.gii)

### Coordinate System Issues
- Potential misalignment between electrode and mesh coordinates
- Need for coordinate transformation pipeline
- Validation of coordinate system compatibility

### Data Quality Assessment
- Identification of bad channels
- Validation of recording parameters
- Assessment of preprocessing requirements

## Next Steps

After Phase 1 completion, the project will proceed to:
- **Phase 2**: Data preprocessing pipeline
- **Phase 3**: Frontend development
- **Phase 4**: Advanced features
- **Phase 5**: Deployment and testing

## Troubleshooting

### Common Issues
1. **Missing dependencies**: Run `pip install -r requirements.txt`
2. **Missing data files**: Ensure dataset and mesh are properly downloaded
3. **Permission errors**: Check file permissions and paths
4. **Memory issues**: Large datasets may require significant RAM

### Validation
- All required files must be present
- Dependencies must be installed
- Data paths must be correct
- Mesh files must be valid Gifti format

## Dependencies

### Required Python Packages
- numpy>=1.21.0
- scipy>=1.7.0
- pandas>=1.3.0
- nibabel>=3.2.0
- mne>=1.0.0
- nilearn>=0.8.0
- matplotlib>=3.4.0
- seaborn>=0.11.0
- scikit-learn>=1.0.0
- h5py>=3.1.0

### System Requirements
- Python 3.8+
- Sufficient RAM for large datasets
- Valid data paths and files
- Proper file permissions

This Phase 1 implementation provides a solid foundation for the neural landscape visualization project, with comprehensive data analysis and validation of all components.
