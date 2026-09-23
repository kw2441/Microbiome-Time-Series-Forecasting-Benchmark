#!/usr/bin/env python3
"""
Script to split Limony_script batch files into separate jobs for each dataset/CLR configuration.
This allows for parallel execution and optimized resource allocation.
"""

import os
import re
from pathlib import Path

import os

# Site paths come from the environment so the code is not tied to one cluster.
#   BENCHMARK_ROOT -- directory containing Regular-Multivariate-Time-Series-Models/ and Irregular-Multivariate-Time-Series-Models/
#   DATA_ROOT      -- directory holding the microbiome datasets (not distributed)
_BENCHMARK_ROOT = os.environ.get("BENCHMARK_ROOT", os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
_DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(_BENCHMARK_ROOT, "Data"))

# Define optimized resources for different model types
RESOURCE_CONFIGS = {
    # Zero-shot models (inference only, faster)
    'zero_shot': {
        'time': '4:00:00',
        'mem': '16G',
        'cpus': '4'
    },
    # Training models (standard)
    'training': {
        'time': '10:00:00',
        'mem': '30G',
        'cpus': '8'
    }
}

# Models that use zero-shot forecasting
ZERO_SHOT_MODELS = ['Chronos2', 'Moirai', 'TiRex', 'TimesFM']

def get_resource_config(model_name):
    """Determine resource configuration based on model type."""
    if model_name in ZERO_SHOT_MODELS:
        return RESOURCE_CONFIGS['zero_shot']
    else:
        return RESOURCE_CONFIGS['training']

def extract_model_name(filepath):
    """Extract model name from filepath."""
    filename = os.path.basename(filepath)
    return filename.replace('_Kingdom.sh', '')

def parse_script(filepath):
    """Parse the original script and extract relevant sections."""
    with open(filepath, 'r') as f:
        content = f.read()

    model_name = extract_model_name(filepath)

    # Extract header section (up to parameters)
    header_match = re.search(r'(#!/bin/bash.*?)# Script parameters', content, re.DOTALL)
    header = header_match.group(1) if header_match else ""

    # Extract common parameters
    params_match = re.search(r'# Script parameters\n(.*?)\n\n# Limony_NaN with CLR', content, re.DOTALL)
    common_params = params_match.group(1) if params_match else ""

    # Extract each configuration
    configs = []

    # Pattern to match each configuration block
    pattern = r'# (Limony_(?:NaN|Masked))(?: with CLR| without CLR)?\n(.*?)(?=\n# Limony_|\Z)'
    matches = re.findall(pattern, content, re.DOTALL)

    for i, (dataset_type, script_content) in enumerate(matches):
        # Determine if CLR is used based on use_clr parameter
        use_clr_match = re.search(r'--use_clr\s+([01])', script_content)
        use_clr = use_clr_match.group(1) if use_clr_match else '0'

        clr_suffix = '_CLR' if use_clr == '1' else ''
        config_name = f"{dataset_type}{clr_suffix}"

        configs.append({
            'name': config_name,
            'dataset': dataset_type,
            'use_clr': use_clr,
            'script_content': script_content.strip()
        })

    return model_name, header, common_params, configs

def create_split_script(model_name, config, header, common_params, output_dir, resources):
    """Create a single split script for a specific configuration."""
    dataset = config['dataset']
    use_clr = config['use_clr']
    clr_text = 'CLR' if use_clr == '1' else 'NoCLR'

    script_name = f"{model_name}_Kingdom_{dataset}_{clr_text}.sh"
    output_path = output_dir / script_name

    # Create new SBATCH header with optimized resources
    sbatch_header = f"""#!/bin/bash
#SBATCH --job-name={model_name}_{dataset}_{clr_text}
#SBATCH --output=$BENCHMARK_ROOT/Regular-Multivariate-Time-Series-Models/scripts/microbiome/Limony_script/logs/{model_name}_{dataset}_{clr_text}_%j.out
#SBATCH --error=$BENCHMARK_ROOT/Regular-Multivariate-Time-Series-Models/scripts/microbiome/Limony_script/logs/{model_name}_{dataset}_{clr_text}_%j.err
#SBATCH --time={resources['time']}
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={resources['cpus']}
#SBATCH --mem={resources['mem']}
#SBATCH --gpus-per-task=a40:1


# Load conda module and activate environment
module purge
module load gcc/13.3.0
module load cuda/12.6.3
module load nvhpc/24.5
module load conda
eval "$(conda shell.bash hook)"
conda activate tslib

# Set working directory
cd $BENCHMARK_ROOT/Regular-Multivariate-Time-Series-Models

# Create logs directory if it doesn't exist
mkdir -p $BENCHMARK_ROOT/Regular-Multivariate-Time-Series-Models/scripts/microbiome/Limony_script/logs

# Script parameters
{common_params}

# {dataset} {'with' if use_clr == '1' else 'without'} CLR
{config['script_content']}
"""

    with open(output_path, 'w') as f:
        f.write(sbatch_header)

    # Make executable
    os.chmod(output_path, 0o755)

    return script_name

def create_submission_script(split_scripts, output_dir):
    """Create a master script to submit all jobs."""
    script_path = output_dir / "submit_all_jobs.sh"

    content = """#!/bin/bash
# Master script to submit all split jobs

echo "Submitting all Limony Kingdom analysis jobs..."
echo ""

"""

    # Group by model
    models = {}
    for script in split_scripts:
        model = script.split('_Kingdom_')[0]
        if model not in models:
            models[model] = []
        models[model].append(script)

    for model in sorted(models.keys()):
        content += f"# {model} model\n"
        for script in sorted(models[model]):
            content += f"sbatch {script}\n"
        content += "\n"

    content += 'echo ""\necho "All jobs submitted. Check status with: squeue -u $USER"\n'

    with open(script_path, 'w') as f:
        f.write(content)

    os.chmod(script_path, 0o755)
    print(f"Created master submission script: {script_path}")

def main():
    # Directory containing original scripts
    script_dir = Path(_BENCHMARK_ROOT + '/Regular-Multivariate-Time-Series-Models/scripts/microbiome/Limony_script')

    # Find all Kingdom scripts
    original_scripts = sorted(script_dir.glob('*_Kingdom.sh'))

    if not original_scripts:
        print("No *_Kingdom.sh scripts found!")
        return

    print(f"Found {len(original_scripts)} scripts to split")

    all_split_scripts = []

    for script_path in original_scripts:
        print(f"\nProcessing: {script_path.name}")

        model_name, header, common_params, configs = parse_script(script_path)
        resources = get_resource_config(model_name)

        print(f"  Model: {model_name}")
        print(f"  Resources: {resources['time']}, {resources['mem']}, {resources['cpus']} CPUs")
        print(f"  Configurations found: {len(configs)}")

        for config in configs:
            script_name = create_split_script(
                model_name, config, header, common_params, script_dir, resources
            )
            all_split_scripts.append(script_name)
            print(f"    Created: {script_name}")

    print(f"\n{'='*60}")
    print(f"Total split scripts created: {len(all_split_scripts)}")

    # Create master submission script
    create_submission_script(all_split_scripts, script_dir)

    print(f"\nAll scripts created in: {script_dir}")
    print("\nTo submit all jobs, run:")
    print(f"  cd {script_dir}")
    print(f"  ./submit_all_jobs.sh")

if __name__ == '__main__':
    main()
