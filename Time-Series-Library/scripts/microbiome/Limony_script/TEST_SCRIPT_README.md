# Test Script Guide

## Overview

The test script `test_Autoformer_Kingdom_Limony_Masked_CLR.sh` validates the configuration and environment before running the full training script.

## What the Test Script Does

The test script performs 7 validation steps:

1. **Environment Setup**: Loads modules and activates conda environment
2. **Working Directory**: Verifies correct working directory
3. **Data File Verification**: Checks that the dataset file exists and shows basic stats
4. **Data Loader Test**: Validates that the dataset can be loaded and feature counts are correct
5. **Model Availability**: Verifies that the Autoformer model can be imported
6. **Data Provider Test**: Tests the `Dataset_Limony_Masked` loader with CLR transformation
7. **Quick Training Test**: Runs 1 epoch with 1 iteration to verify the entire pipeline works

## Usage

### Submit as SBATCH Job (Recommended)

```bash
cd /project2/fsun_106/kw_893/Forecasting/Time-Series-Library/scripts/microbiome/Limony_script
sbatch test_Autoformer_Kingdom_Limony_Masked_CLR.sh
```

This will:
- Submit the test as a batch job
- Run all validation steps
- Execute a quick 1-epoch training test
- Report success/failure for each step in the log file
- Take approximately 5-10 minutes to complete

### Monitor the Test Job

```bash
# Check job status
squeue -u $USER

# View output in real-time (replace JOBID with actual job ID)
tail -f logs/TEST_Autoformer_Masked_CLR_JOBID.out

# Or view the entire log after completion
cat logs/TEST_Autoformer_Masked_CLR_*.out | tail -100
```

### SBATCH Resource Allocation

The test script uses minimal resources:
- **Time**: 30 minutes (vs 10 hours for full training)
- **Memory**: 16G (vs 30G for full training)
- **CPUs**: 4 (vs 8 for full training)
- **GPU**: 1× a40 (same as full training)

## Expected Output

### Successful Run

```
==========================================
Test Script for Autoformer Kingdom Limony Masked CLR
==========================================

[1/7] Loading modules and activating conda environment...
✓ Environment activated

[2/7] Setting working directory...
✓ Working directory: /project2/fsun_106/kw_893/Forecasting/Time-Series-Library

[3/7] Verifying data file exists...
✓ Data file found: /project2/fsun_106/kw_893/Forecasting/Data/limony/mts_preprocessed/Kingdom_table.csv
  File size: 131K
  Line count: 6981
  First few lines:
    date,Archaea,Bacteria,Eukaryota,Viruses
    2000-03-15,0.0,99.9900512361339,0.0,0.00994876386606605
    2000-03-16,0.0,99.9733955013495,0.0,0.0266044986504818

[4/7] Testing data loader...
  Dataset shape: (6980, 5)
  Columns: ['date', 'Archaea', 'Bacteria', 'Eukaryota', 'Viruses']
  Features: 4 (excluding date column)
  Expected enc_in/dec_in/c_out for Masked: 8
  ✓ Feature count matches: 8
✓ Data loader test passed

[5/7] Verifying model availability...
  ✓ Autoformer model found

[6/7] Testing data provider with Limony_Masked...
  ✓ Dataset loaded successfully
  Data shape: (5584, 8)
  Features: 8
  Timestamp shape: (5584, 4)
  Dataset length: 5552
  Sample shapes:
    seq_x: (30, 8)
    seq_y: (18, 8)
    seq_x_mark: (30, 4)
    seq_y_mark: (18, 4)
✓ Data provider test passed

[7/7] Running quick training test (1 epoch, 1 iteration)...
This will take a few minutes...
[... training output ...]
✓ Quick training test completed successfully!

==========================================
ALL TESTS PASSED!
==========================================

Configuration verified for:
  - Model: Autoformer
  - Dataset: Kingdom_table.csv (Limony_Masked with CLR)
  - Features: 8 (4 original + 4 mask)
  - Sequence length: 30
  - Prediction length: 3

You can now run the full training script:
  sbatch Autoformer_Kingdom_Limony_Masked_CLR.sh
```

## Troubleshooting

### Common Issues

#### 1. Data File Not Found
```
✗ ERROR: Data file not found: /path/to/file
```
**Solution**: Verify the dataset path exists:
```bash
ls -la /project2/fsun_106/kw_893/Forecasting/Data/limony/mts_preprocessed/Kingdom_table.csv
```

#### 2. Feature Count Mismatch
```
⚠ WARNING: Feature count mismatch!
  Expected (for Masked): 8
  In script: 16
```
**Solution**: The script expects 8 features (4 original + 4 mask) for Kingdom dataset. Check that:
- The correct dataset file is being used
- The `enc_in`, `dec_in`, and `c_out` values in the script match the expected features

#### 3. Module Load Failure
```
ERROR: Module 'conda' not found
```
**Solution**: You may be on a different system. Adjust module loading section:
```bash
# Check available modules
module avail
```

#### 4. Conda Environment Not Found
```
ERROR: conda activate tslib failed
```
**Solution**: Verify the conda environment exists:
```bash
conda env list
```

#### 5. CUDA/GPU Issues
```
RuntimeError: CUDA out of memory
```
**Solution**: The test uses batch_size=4 (smaller than the full script). If this still fails:
- Run on a node with more GPU memory
- Check if GPU is available: `nvidia-smi`

## Key Configuration Details

The test script validates these parameters from the original script:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model_name` | Autoformer | Time series forecasting model |
| `data` | Limony_Masked | Data loader with masking matrix |
| `use_clr` | 1 | CLR transformation enabled |
| `seq_len` | 30 | Input sequence length |
| `label_len` | 15 | Label sequence length |
| `pred_len` | 3 | Prediction length |
| `enc_in` | 8 | Encoder input size (4 features × 2 for mask) |
| `dec_in` | 8 | Decoder input size |
| `c_out` | 8 | Output size |
| `batch_size` | 4 (test) / 16 (full) | Batch size |
| `train_epochs` | 1 (test) / 300 (full) | Training epochs |
| `itr` | 1 (test) / 5 (full) | Number of iterations |

## Next Steps

After the test passes successfully:

1. **Review the test output** to ensure all checks passed
2. **Submit the full training job**:
   ```bash
   sbatch Autoformer_Kingdom_Limony_Masked_CLR.sh
   ```
3. **Monitor the job**:
   ```bash
   squeue -u $USER
   tail -f logs/Autoformer_Limony_Masked_CLR_<jobid>.out
   ```

## Creating Test Scripts for Other Configurations

To create a test script for another configuration, you can copy and modify:

```bash
# Copy the test script
cp test_Autoformer_Kingdom_Limony_Masked_CLR.sh test_<NewModel>_<Dataset>_<Config>.sh

# Edit the new script
nano test_<NewModel>_<Dataset>_<Config>.sh

# Key things to update:
# 1. Script title in echo statements
# 2. dataset_file_name (e.g., Class_table.csv, Phylum_table.csv)
# 3. model_name (e.g., DLinear, PatchTST, iTransformer)
# 4. enc_in, dec_in, c_out (match feature count × 2 for Masked, × 1 for NaN)
# 5. data loader type (Limony_Masked or Limony_NaN)
# 6. use_clr value (0 or 1)
```

## Additional Resources

- **Original Script**: `Autoformer_Kingdom_Limony_Masked_CLR.sh`
- **Data Loader Documentation**: `/project2/fsun_106/kw_893/Forecasting/Time-Series-Library/data_provider/MICRO_LOADER_README.md`
- **Model Documentation**: Check the Time-Series-Library documentation
