# Microbiome Time Series Data Loaders

## Overview
Created data loaders for microbiome time series datasets in `micro_loader.py`:
- **EastSound**: 2 loaders (NaN and Masked variants)
- **SPOT(2022b)**: 2 loaders (NaN and Masked variants) supporting 4 datasets
- **Limony**: 2 loaders (NaN and Masked variants) supporting 14 datasets

## Data Loaders

### EastSound Dataset

#### 1. Dataset_EastSound_NaN
Preserves NaN values exactly as they appear in the dataset.

**Usage:**
```python
from data_provider.micro_loader import Dataset_EastSound_NaN

dataset = Dataset_EastSound_NaN(
    args=args,
    root_path='Data/Metagenomics_Sci_Data',
    flag='train',  # or 'val', 'test'
    size=[seq_len, label_len, pred_len],
    features='M',  # 'M' for multivariate, 'S' for single
    scale=True,    # Apply StandardScaler
    use_clr=False  # Apply CLR transformation
)
```

#### 2. Dataset_EastSound_Masked
Concatenates original features with a masking matrix (doubles feature dimension).

**Usage:**
```python
from data_provider.micro_loader import Dataset_EastSound_Masked

dataset = Dataset_EastSound_Masked(
    args=args,
    root_path='Data/Metagenomics_Sci_Data',
    flag='train',
    size=[seq_len, label_len, pred_len],
    features='M',
    scale=True,
    use_clr=False
)
```

**Output format:**
- First half: Original features (13 features)
- Second half: Masking matrix (13 binary features, 1=valid, 0=NaN)
- Total: 26 features

### SPOT(2022b) Datasets

#### 3. Dataset_SPOT_NaN
Preserves NaN values for SPOT datasets.

**Usage:**
```python
from data_provider.micro_loader import Dataset_SPOT_NaN

dataset = Dataset_SPOT_NaN(
    args=args,
    root_path='Data/SPOT(2022b)/mts_preprocessed',
    flag='train',  # or 'val', 'test'
    size=[seq_len, label_len, pred_len],
    data_path='Eukaryotic18S.csv',  # or other SPOT datasets
    features='M',
    scale=True,
    freq='M',      # Monthly frequency for SPOT data
    use_clr=False
)
```

**Available SPOT datasets:**
- `Eukaryotic18S.csv` - 17 features, 163 time points
- `FreelivingProkaryotic16S.csv` - 8 features, 163 time points
- `ParticleAssociatedProkaryotic16S.csv` - 11 features, 163 time points
- `PhytoplanktonChloroplast16S.csv` - 9 features, 163 time points

#### 4. Dataset_SPOT_Masked
Concatenates SPOT data with masking matrix (doubles feature dimension).

**Usage:**
```python
from data_provider.micro_loader import Dataset_SPOT_Masked

dataset = Dataset_SPOT_Masked(
    args=args,
    root_path='Data/SPOT(2022b)/mts_preprocessed',
    flag='train',
    size=[seq_len, label_len, pred_len],
    data_path='FreelivingProkaryotic16S.csv',
    features='M',
    scale=True,
    freq='M',
    use_clr=False
)
```

### Limony Datasets

#### 5. Dataset_Limony_NaN
Preserves NaN values for Limony datasets.

**Usage:**
```python
from data_provider.micro_loader import Dataset_Limony_NaN

dataset = Dataset_Limony_NaN(
    args=args,
    root_path='Data/limony/mts_preprocessed',
    flag='train',  # or 'val', 'test'
    size=[seq_len, label_len, pred_len],
    data_path='Class_table.csv',  # or other Limony datasets
    features='M',
    scale=True,
    freq='D',      # Daily frequency for Limony data
    use_clr=False
)
```

**Available Limony datasets (7 taxonomic levels × 2 variants):**
- `Kingdom_table.csv` / `Kingdom_table_standard.csv` - 4 features
- `Phylum_table.csv` / `Phylum_table_standard.csv` - 39 features
- `Class_table.csv` / `Class_table_standard.csv` - 90 features
- `Order_table.csv` / `Order_table_standard.csv` - 205 features
- `Family_Lineage_table.csv` / `Family_Lineage_table_standard.csv` - 346 features
- `Genus_Clade_table.csv` / `Genus_Clade_table_standard.csv` - 575/574 features
- `Species_Tribe_table.csv` / `Species_Tribe_table_standard.csv` - 613/612 features

**Standard vs non-standard:** Standard versions have filtered time points (6576 vs 6980) and start from a later date (2001-04-23 vs 2000-03-15).

#### 6. Dataset_Limony_Masked
Concatenates Limony data with masking matrix (doubles feature dimension).

**Usage:**
```python
from data_provider.micro_loader import Dataset_Limony_Masked

dataset = Dataset_Limony_Masked(
    args=args,
    root_path='Data/limony/mts_preprocessed',
    flag='train',
    size=[seq_len, label_len, pred_len],
    data_path='Genus_Clade_table_standard.csv',
    features='M',
    scale=True,
    freq='D',
    use_clr=False
)
```

**Output format:**
- First half: Original features (varies by dataset)
- Second half: Masking matrix (binary features, 1=valid, 0=NaN)
- Total: 2× original features

## Data Characteristics

### EastSound Dataset
**File:** `Data/Metagenomics_Sci_Data/mts_preprocessed.csv`
- **Time points:** 132
- **Features:** 13 microbial classes
- **NaN values:** 52 total (4 complete rows with all NaN)
- **NaN pattern:** Rows 85, 87, 98, 99 have all features as NaN
- **Frequency:** 4-hour intervals

### SPOT(2022b) Datasets
**Directory:** `Data/SPOT(2022b)/mts_preprocessed/`

All SPOT datasets share:
- **Time points:** 163
- **Date range:** 2005-01-01 to 2018-07-01
- **NaN pattern:** Complete rows only
- **Frequency:** Monthly

Individual datasets:
- **Eukaryotic18S**: 17 features, 58 NaN rows
- **FreelivingProkaryotic16S**: 8 features, 27 NaN rows
- **ParticleAssociatedProkaryotic16S**: 11 features, 50 NaN rows
- **PhytoplanktonChloroplast16S**: 9 features, 50 NaN rows

### Limony Datasets
**Directory:** `Data/limony/mts_preprocessed/`

All Limony datasets share:
- **NaN pattern:** Complete rows only
- **Frequency:** Daily

Dataset variants:
- **Non-standard**: 6980 time points (2000-03-15 to 2019-04-24)
- **Standard**: 6576 time points (2001-04-23 to 2019-04-24, filtered)

Taxonomic levels (features vary by level):
- **Kingdom**: 4 features
- **Phylum**: 39 features
- **Class**: 90 features
- **Order**: 205 features
- **Family/Lineage**: 346 features
- **Genus/Clade**: 575/574 features (non-standard/standard)
- **Species/Tribe**: 613/612 features (non-standard/standard)

### Data Split (80/10/10)
- **Training:** 80% of data
- **Validation:** 10% of data
- **Testing:** 10% of data

## CLR Transformation

### What is CLR?
Centered Log-Ratio transformation for compositional data:
```
CLR(x) = log(x / geometric_mean(x))
```

### When to use `use_clr=True`?
- For microbiome compositional data
- When you want to account for the compositional nature
- Applied **per time point** (row-wise)

### NaN Handling
- NaN values are **preserved** throughout transformation
- Excluded from geometric mean calculation using `np.nanmean`
- Rows with all NaN remain all NaN after transformation
- No filling/imputation - mathematically correct approach

### Transformation Pipeline
When `use_clr=True` and `scale=True`:
1. Apply CLR transformation (NaN preserved)
2. Apply StandardScaler (NaN preserved)

## Key Features

All loaders support:
- ✓ NaN value preservation
- ✓ StandardScaler normalization
- ✓ Time encoding (hour, day, month, weekday)
- ✓ Data augmentation (when enabled)
- ✓ CLR transformation (optional)
- ✓ Train/val/test splits
- ✓ Inverse transform capability

## Example Use Cases

### EastSound Examples

#### Case 1: Standard forecasting with NaN
```python
dataset = Dataset_EastSound_NaN(
    args=args,
    root_path='Data/Metagenomics_Sci_Data',
    flag='train',
    size=[96, 48, 24],
    use_clr=False
)
```

#### Case 2: Compositional data with CLR
```python
dataset = Dataset_EastSound_NaN(
    args=args,
    root_path='Data/Metagenomics_Sci_Data',
    flag='train',
    size=[96, 48, 24],
    use_clr=True  # Apply CLR transformation
)
```

### SPOT(2022b) Examples

#### Case 3: SPOT Eukaryotic data with CLR
```python
dataset = Dataset_SPOT_NaN(
    args=args,
    root_path='Data/SPOT(2022b)/mts_preprocessed',
    flag='train',
    size=[24, 12, 6],  # Shorter sequences for monthly data
    data_path='Eukaryotic18S.csv',
    freq='M',  # Monthly frequency
    use_clr=True
)
# 17 features, CLR-transformed
```

#### Case 4: SPOT with masking
```python
dataset = Dataset_SPOT_Masked(
    args=args,
    root_path='Data/SPOT(2022b)/mts_preprocessed',
    flag='train',
    size=[24, 12, 6],
    data_path='FreelivingProkaryotic16S.csv',
    freq='M',
    use_clr=False
)
# 16 features: 8 original + 8 mask
```

### Limony Examples

#### Case 5: Limony Class-level data with CLR
```python
dataset = Dataset_Limony_NaN(
    args=args,
    root_path='Data/limony/mts_preprocessed',
    flag='train',
    size=[168, 84, 42],  # Weekly sequences
    data_path='Class_table_standard.csv',
    freq='D',  # Daily frequency
    use_clr=True
)
# 90 features, CLR-transformed
```

#### Case 6: Limony Genus-level with masking
```python
dataset = Dataset_Limony_Masked(
    args=args,
    root_path='Data/limony/mts_preprocessed',
    flag='train',
    size=[168, 84, 42],
    data_path='Genus_Clade_table.csv',
    freq='D',
    use_clr=False
)
# 1150 features: 575 original + 575 mask
```

#### Case 7: Loop through all Limony taxonomic levels
```python
limony_datasets = [
    'Kingdom_table_standard.csv',
    'Phylum_table_standard.csv',
    'Class_table_standard.csv',
    'Order_table_standard.csv',
    'Family_Lineage_table_standard.csv',
    'Genus_Clade_table_standard.csv',
    'Species_Tribe_table_standard.csv'
]

for ds_name in limony_datasets:
    dataset = Dataset_Limony_NaN(
        args=args,
        root_path='Data/limony/mts_preprocessed',
        flag='train',
        size=[168, 84, 42],
        data_path=ds_name,
        freq='D',
        use_clr=True
    )
    print(f"{ds_name}: {dataset.data_x.shape}")
```

## Summary

**File:** `Regular-Multivariate-Time-Series-Models/data_provider/micro_loader.py`

**Total Data Loaders:** 6
1. `Dataset_EastSound_NaN` - EastSound with NaN preservation
2. `Dataset_EastSound_Masked` - EastSound with masking matrix
3. `Dataset_SPOT_NaN` - SPOT datasets with NaN preservation
4. `Dataset_SPOT_Masked` - SPOT datasets with masking matrix
5. `Dataset_Limony_NaN` - Limony datasets with NaN preservation
6. `Dataset_Limony_Masked` - Limony datasets with masking matrix

**Total Datasets Supported:** 19
- EastSound: 1 dataset (13 features)
- SPOT: 4 datasets (8-17 features each)
- Limony: 14 datasets (4-613 features each, 7 taxonomic levels × 2 variants)

All loaders support CLR transformation and maintain NaN values throughout the data pipeline.
