# Fine-tune Text Embeddings

A comprehensive Python package for fine-tuning text embedding models for domain-specific search and retrieval tasks.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Detailed Usage](#detailed-usage)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Examples](#examples)
- [Performance](#performance)
- [Contributing](#contributing)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [References](#references)

## Overview

This project provides a complete, production-ready solution for fine-tuning text embedding models to improve their performance on domain-specific tasks. The methodology is based on Shaw Talebi's research on fine-tuning text embeddings for domain-specific search, specifically targeting the challenge of matching user queries to relevant job descriptions in the AI/ML field.

### The Problem

General-purpose embedding models like `all-MiniLM-L6-v2` or `text-embedding-ada-002` work well for broad text similarity tasks but often struggle with domain-specific nuances. For example, when searching for AI/ML jobs, a query like "computer vision engineer" should match job descriptions mentioning "image processing," "OpenCV," or "deep learning for visual recognition," even if these exact terms don't appear in the query.

### The Solution

This project implements a contrastive learning approach to fine-tune embedding models using synthetic training data. The process involves:

1. **Data Processing**: Clean and standardize job descriptions by removing irrelevant sections
2. **Synthetic Query Generation**: Use large language models (LLMs) to generate realistic search queries for each job description
3. **Training Data Creation**: Create positive and negative training pairs for contrastive learning
4. **Model Fine-tuning**: Train the embedding model to better distinguish between relevant and irrelevant text pairs
5. **Evaluation**: Measure improvement using retrieval metrics like precision@k and recall@k

### Key Benefits

- **Improved Retrieval Accuracy**: Significantly better performance on domain-specific search tasks
- **Cost-Effective**: Uses synthetic data generation instead of expensive manual labeling
- **Scalable**: Can be adapted to any domain with sufficient text data
- **Production-Ready**: Includes comprehensive testing, logging, and error handling

## Features

### Core Functionality

- **End-to-End Pipeline**: Complete workflow from raw data to fine-tuned model
- **Synthetic Data Generation**: Automated creation of high-quality training data using GPT-4o-mini
- **Contrastive Learning**: Implementation of cosine similarity loss for embedding fine-tuning
- **Multi-Model Support**: Compatible with any sentence-transformers model
- **Flexible Data Processing**: Robust text cleaning and preprocessing utilities

### Technical Features

- **Command-Line Interface**: User-friendly CLI with comprehensive options
- **Configuration Management**: YAML-based configuration with environment variable support
- **Comprehensive Testing**: Full test suite with >80% code coverage
- **Logging & Monitoring**: Detailed logging with configurable levels
- **Error Handling**: Robust error handling and recovery mechanisms
- **Memory Efficient**: Optimized for processing large datasets

### Evaluation & Metrics

- **Retrieval Metrics**: Precision@k, Recall@k, and Accuracy@k evaluation
- **Baseline Comparison**: Automatic comparison with pre-trained models
- **Performance Tracking**: Detailed evaluation reports and metrics export
- **Cross-Validation**: Support for train/validation/test splits

### Extensibility

- **Modular Design**: Easy to extend for new domains or use cases
- **Plugin Architecture**: Extensible data processors and evaluators
- **Custom Models**: Support for custom embedding architectures
- **Integration Ready**: Easy integration with existing ML pipelines

## Architecture

The application follows a modular architecture designed for maintainability, testability, and extensibility. The system is organized into several key components:

![Architecture Diagram](diagrams/architecture.png)

### Core Components

#### 1. Command-Line Interface (`main.py`)

The CLI serves as the primary entry point and orchestrates the entire pipeline. It provides:

- Individual commands for each pipeline step
- A unified `full-pipeline` command for end-to-end execution
- Comprehensive argument validation and error handling
- Progress tracking and user feedback

#### 2. Core Logic Module (`core.py`)

Contains the main business logic organized into four primary classes:

**DataProcessor**

- Cleans and preprocesses job descriptions
- Removes irrelevant sections (company info, benefits, etc.)
- Extracts relevant qualifications and requirements
- Handles various text formats and edge cases

**SyntheticQueryGenerator**

- Interfaces with OpenAI's API for query generation
- Implements intelligent prompt engineering for realistic queries
- Supports batch processing for efficiency
- Includes retry logic and error handling

**EmbeddingFineTuner**

- Manages the fine-tuning process using sentence-transformers
- Creates positive and negative training examples
- Implements contrastive learning with cosine similarity loss
- Supports various training configurations and hyperparameters

**ModelEvaluator**

- Evaluates model performance using retrieval metrics
- Compares fine-tuned models against baselines
- Generates comprehensive evaluation reports
- Supports various evaluation scenarios and datasets

#### 3. Data Flow

```
Raw Job Data → Data Processing → Synthetic Query Generation →
Training Data Creation → Model Fine-tuning → Evaluation → Results
```

### Design Patterns

The project implements several design patterns for maintainability:

- **Strategy Pattern**: Different data processors and evaluators can be swapped
- **Factory Pattern**: Model creation and configuration management
- **Observer Pattern**: Progress tracking and logging
- **Command Pattern**: CLI command structure and execution

## Installation

This project supports multiple installation methods to accommodate different development workflows and preferences. Choose the method that best fits your environment.

### Prerequisites

- Python 3.8 or higher
- Git (for cloning the repository)
- OpenAI API key (for synthetic query generation)
- CUDA-compatible GPU (optional, for faster training)

### Method 1: Using uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver. It's the recommended method for its speed and reliability.

#### Install uv

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Alternative: Install via pip
pip install uv
```

#### Clone and Install the Project

```bash
# Clone the repository
git clone https://github.com/dotcomputercraft/fine-tune-embeddings.git
cd fine-tune-embeddings

# Create a virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install production dependencies
uv pip install -r requirements.txt

# Install the package in development mode
uv pip install -e ".[dev]"

# Verify installation - this should now work
fine-tune-embeddings --help
```

#### Alternative: Run without installation (for development/testing)

```bash
# If you don't want to install the package, you can run it directly
uv run python -m fine_tune_embeddings.main --help

# Or run individual modules
uv run python src/fine_tune_embeddings/main.py --help
```

### Method 2: Using pip with venv

The traditional Python approach using pip and venv.

```bash
# Clone the repository
git clone https://github.com/dotcomputercraft/fine-tune-embeddings.git
cd fine-tune-embeddings

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install all dependencies including dev tools
uv pip install -r requirements.txt
uv pip install pytest pytest-cov pytest-mock black flake8 mypy

# Upgrade pip to latest version
pip install --upgrade pip

# Install the package in development mode
pip install -e ".[dev]"

# Verify installation - this should now work
fine-tune-embeddings --help
```

#### Alternative: Run without installation

```bash
# Activate virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies only
pip install -r requirements.txt

# Run directly without installing the package
python -m fine_tune_embeddings.main --help

# Or run the main module directly
python src/fine_tune_embeddings/main.py --help
```

### Method 3: Using conda

For users who prefer conda environments:

```bash
# Clone the repository
git clone https://github.com/dotcomputercraft/fine-tune-embeddings.git
cd fine-tune-embeddings

# Create conda environment
conda create -n fine-tune-embeddings python=3.11
conda activate fine-tune-embeddings

# Install dependencies
pip install -r requirements.txt

# Install pip dependencies
pip install -e ".[dev]"

# Verify installation
fine-tune-embeddings --help
```

### Method 4: Docker Installation

For containerized deployment:

```bash
# Clone the repository
git clone https://github.com/dotcomputercraft/fine-tune-embeddings.git
cd fine-tune-embeddings

# Build Docker image
docker build -t fine-tune-embeddings .

# Run container
docker run -it --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/output:/app/output \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  fine-tune-embeddings --help
```

### Development Installation

For contributors and developers who want to modify the code:

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/fine-tune-embeddings.git
cd fine-tune-embeddings

# Install all dependencies
uv pip install -r requirements.txt

# Install with development dependencies
uv pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests to verify setup
pytest

# Run code formatting
black src/ tests/
isort src/ tests/
flake8 src/ tests/
```

### GPU Support

For faster training with CUDA support:

```bash
# Install PyTorch with CUDA support (adjust CUDA version as needed)
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Environment Variables

Set up required environment variables:

#### Quick Setup

Copy the example environment file and customize it:

```bash
# Copy the example file
cp .env.example .env

# Edit the file with your settings
nano .env  # or use your preferred editor
```

#### Required Environment Variables

**OpenAI API Configuration:**

```bash
# Required: Your OpenAI API key
export OPENAI_API_KEY="your-openai-api-key-here"

# Optional: Custom API base URL (defaults to OpenAI)
export OPENAI_API_BASE="https://api.openai.com/v1"

# Optional: Model for query generation (defaults to gpt-4o-mini)
export OPENAI_MODEL="gpt-4o-mini"
```

#### Optional Environment Variables

**Model Configuration:**

```bash
# Base model to fine-tune (default: all-MiniLM-L6-v2)
export BASE_MODEL="all-MiniLM-L6-v2"

# Training device (auto, cuda, cpu, mps)
export DEVICE="auto"
```

**Training Parameters:**

```bash
# Training configuration
export EPOCHS="3"
export BATCH_SIZE="16"
export LEARNING_RATE="2e-5"
export WARMUP_STEPS="100"
export NUM_NEGATIVES="1"
```

**GPU Configuration:**

```bash
# GPU settings
export CUDA_VISIBLE_DEVICES="0"  # Use first GPU
export USE_FP16="false"          # Enable mixed precision
export DATALOADER_NUM_WORKERS="4"
```

**Logging and Debugging:**

```bash
# Logging configuration
export LOG_LEVEL="INFO"          # DEBUG, INFO, WARNING, ERROR
export TEST_MODE="false"         # Enable test mode
```

#### Using Environment Files

**With uv (Recommended):**

```bash
# Use environment file with uv
uv run --env-file .env fine-tune-embeddings --help

# Run with custom environment file
uv run --env-file production.env fine-tune-embeddings full-pipeline
```

**With traditional approach:**

```bash
# Load environment variables
source .env  # or use direnv, dotenv, etc.

# Run commands
fine-tune-embeddings --help
```

#### Environment File Examples

**Development (.env.dev):**

```bash
OPENAI_API_KEY=your-dev-key
OPENAI_MODEL=gpt-3.5-turbo
LOG_LEVEL=DEBUG
MAX_ROWS=50
EPOCHS=1
BATCH_SIZE=8
```

**Production (.env.prod):**

```bash
OPENAI_API_KEY=your-prod-key
OPENAI_MODEL=gpt-4o-mini
LOG_LEVEL=INFO
BASE_MODEL=all-mpnet-base-v2
EPOCHS=5
BATCH_SIZE=32
```

**Testing (.env.test):**

```bash
OPENAI_API_KEY=test-key-for-mocking
TEST_MODE=true
LOG_LEVEL=DEBUG
MAX_ROWS=10
```

### Verification

After installation, verify everything is working correctly:

```bash
# Check CLI is available
fine-tune-embeddings --version

# Run basic tests
pytest tests/test_core.py::TestDataProcessor::test_clean_job_description -v

# Check dependencies
python -c "import torch, transformers, sentence_transformers, openai; print('All dependencies imported successfully')"
```

### Troubleshooting Installation

**Common Issues:**

1. **Permission Errors**: Use `--user` flag with pip or ensure proper virtual environment activation
2. **CUDA Issues**: Verify CUDA version compatibility with PyTorch
3. **Memory Issues**: Ensure sufficient RAM (8GB+ recommended) for model training
4. **API Key Issues**: Verify OpenAI API key is correctly set and has sufficient credits

**Getting Help:**

- Check the [Troubleshooting](#troubleshooting) section below
- Open an issue on GitHub with your error message and system information
- Join our community discussions for support

## Quick Start

Get up and running with fine-tuning in under 5 minutes using our sample dataset.

### Prerequisites

Before starting, make sure you have:

1. Python 3.8+ installed
2. An OpenAI API key ([get one here](https://platform.openai.com/api-keys))
3. The project files (either cloned or extracted from zip)

### 1. Set Up Environment

**Option A: Using .env file (Recommended)**

```bash
# Navigate to the project directory
cd fine-tune-embeddings

# Copy the example environment file
cp .env.example .env

# Edit the .env file with your OpenAI API key
nano .env  # Replace 'your_openai_api_key_here' with your actual key
```

**Option B: Export environment variables**

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="your-api-key-here"
```

### 2. Choose Installation Method

**Method A: Install the package (Recommended for regular use)**

```bash
# Using uv (recommended)
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e ".[dev]"

# Or using pip
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

# Verify installation
fine-tune-embeddings --help
```

**Method B: Run without installation (Quick testing)**

```bash
# Using the run.py script (easiest method)
python run.py --help

# Using uv with module execution
uv run python -m fine_tune_embeddings.main --help

# Using pip with direct module execution
pip install -r requirements.txt
python -m fine_tune_embeddings.main --help
```

### 3. Prepare Sample Data

Create a sample job descriptions CSV file:

```bash
# Create data directory
mkdir -p data

# Create sample data file
cat > data/sample_jobs.csv << EOF
id,title,description
1,Senior Data Scientist,"We are looking for a Senior Data Scientist with expertise in Python, machine learning, and deep learning. The ideal candidate should have experience with TensorFlow, PyTorch, and statistical modeling. Responsibilities include developing ML models, analyzing large datasets, and collaborating with cross-functional teams. Requirements: PhD in Computer Science or related field, 5+ years of experience in data science, strong programming skills in Python and R."
2,Machine Learning Engineer,"Join our ML team as a Machine Learning Engineer. You will be responsible for deploying ML models to production, optimizing model performance, and building scalable ML infrastructure. Required skills include Python, Docker, Kubernetes, and cloud platforms (AWS/GCP). Experience with MLOps tools like MLflow and Kubeflow is a plus. Bachelor's degree in Engineering or Computer Science required."
3,AI Research Scientist,"We are seeking an AI Research Scientist to work on cutting-edge computer vision and natural language processing projects. The role involves developing novel algorithms, publishing research papers, and collaborating with academic institutions. Requirements include PhD in AI/ML, experience with deep learning frameworks, strong mathematical background, and track record of publications in top-tier conferences."
EOF
```

### 4. Run the Complete Pipeline

Execute the full fine-tuning pipeline with a single command:

**If you installed the package:**

```bash
# Using environment file
fine-tune-embeddings full-pipeline \
  --input-file data/sample_jobs.csv \
  --output-dir output/sample_run \
  --max-rows 3 \
  --epochs 1 \
  --batch-size 2

# Or with explicit API key
fine-tune-embeddings full-pipeline \
  --input-file data/sample_jobs.csv \
  --output-dir output/sample_run \
  --api-key $OPENAI_API_KEY \
  --max-rows 3 \
  --epochs 1 \
  --batch-size 2
```

**If running without installation:**

```bash
# Using the run.py script (easiest method)
python run.py full-pipeline \
  --input-file data/sample_jobs.csv \
  --output-dir output/sample_run \
  --api-key $OPENAI_API_KEY \
  --max-rows 3 \
  --epochs 1 \
  --batch-size 2

# Using uv with module execution
uv run python -m fine_tune_embeddings.main full-pipeline \
  --input-file data/sample_jobs.csv \
  --output-dir output/sample_run \
  --api-key $OPENAI_API_KEY \
  --max-rows 3 \
  --epochs 1 \
  --batch-size 2

# Using pip with module execution
python -m fine_tune_embeddings.main full-pipeline \
  --input-file data/sample_jobs.csv \
  --output-dir output/sample_run \
  --api-key $OPENAI_API_KEY \
  --max-rows 3 \
  --epochs 1 \
  --batch-size 2
```

This command will:

1. Generate synthetic queries for each job description
2. Create training data with positive and negative examples
3. Fine-tune the embedding model
4. Evaluate the model performance
5. Save all results to the `output/sample_run` directory

### 5. View Results

Check the generated outputs:

```bash
# View generated queries
head -5 output/sample_run/queries.csv

# Check training data
jq '.[:2]' output/sample_run/training_data.json

# View evaluation results
cat output/sample_run/evaluation_results.json
```

### 6. Test the Fine-tuned Model

Use the fine-tuned model for similarity search:

```python
from sentence_transformers import SentenceTransformer

# Load your fine-tuned model
model = SentenceTransformer('output/sample_run/fine_tuned_model')

# Test queries
queries = [
    "python machine learning job",
    "computer vision researcher position",
    "mlops engineer role"
]

# Job descriptions
jobs = [
    "Senior Data Scientist with Python and ML expertise",
    "AI Research Scientist for computer vision projects",
    "Machine Learning Engineer for MLOps and deployment"
]

# Encode and compute similarities
query_embeddings = model.encode(queries)
job_embeddings = model.encode(jobs)

# Find best matches
from sklearn.metrics.pairwise import cosine_similarity
similarities = cosine_similarity(query_embeddings, job_embeddings)

for i, query in enumerate(queries):
    best_match_idx = similarities[i].argmax()
    print(f"Query: {query}")
    print(f"Best match: {jobs[best_match_idx]}")
    print(f"Similarity: {similarities[i][best_match_idx]:.3f}\n")
```

### Expected Output

After running the pipeline, you should see output similar to:

```
2024-01-24 10:30:15 - DataProcessor - INFO - Loaded 3 job records from data/sample_jobs.csv
2024-01-24 10:30:16 - DataProcessor - INFO - Cleaning job descriptions...
2024-01-24 10:30:20 - SyntheticQueryGenerator - INFO - Generated 3 queries and saved to output/sample_run/queries.csv
2024-01-24 10:30:21 - EmbeddingFineTuner - INFO - Created 6 training examples and saved to output/sample_run/training_data.json
2024-01-24 10:30:25 - EmbeddingFineTuner - INFO - Starting fine-tuning...
2024-01-24 10:30:45 - EmbeddingFineTuner - INFO - Fine-tuning completed. Model saved to: output/sample_run/fine_tuned_model
2024-01-24 10:30:50 - ModelEvaluator - INFO - Evaluation Results:
2024-01-24 10:30:50 - ModelEvaluator - INFO - Fine-tuned model: {'precision@5': 1.0, 'recall@5': 1.0, 'accuracy@5': 1.0}
2024-01-24 10:30:50 - ModelEvaluator - INFO - Baseline model: {'precision@5': 0.67, 'recall@5': 0.67, 'accuracy@5': 0.67}
2024-01-24 10:30:50 - ModelEvaluator - INFO - Improvement: {'precision@5': 0.33, 'recall@5': 0.33, 'accuracy@5': 0.33}
```

This indicates a 33% improvement in retrieval accuracy compared to the baseline model!

## Detailed Usage

This section provides comprehensive documentation for all CLI commands and their options.

### Command Structure

All commands follow the pattern:

```bash
fine-tune-embeddings [GLOBAL_OPTIONS] COMMAND [COMMAND_OPTIONS]
```

### Global Options

- `--config, -c`: Path to configuration file (default: `config.yaml`)
- `--verbose, -v`: Enable verbose logging
- `--help`: Show help message

### Individual Commands

#### 1. Generate Synthetic Queries

Generate realistic search queries for job descriptions using LLMs.

```bash
fine-tune-embeddings generate-queries [OPTIONS]
```

**Required Options:**

- `--input-file, -i`: Input CSV file containing job descriptions
- `--output-file, -o`: Output CSV file for generated queries

**Optional Options:**

- `--description-column`: Column name containing job descriptions (default: `description`)
- `--api-key`: OpenAI API key (can also be set via `OPENAI_API_KEY` env var)
- `--model`: OpenAI model to use (default: `gpt-4o-mini`)
- `--batch-size`: Batch size for processing (default: `10`)
- `--max-rows`: Maximum number of rows to process (useful for testing)

**Example:**

```bash
fine-tune-embeddings generate-queries \
  --input-file data/ai_jobs.csv \
  --output-file output/queries.csv \
  --api-key $OPENAI_API_KEY \
  --batch-size 5 \
  --max-rows 100
```

**Input Format:**
Your CSV file should contain at minimum a column with job descriptions:

```csv
id,title,description,company
1,Data Scientist,Python ML experience required...,TechCorp
2,ML Engineer,Deep learning and PyTorch skills...,AIStartup
```

**Output Format:**
The command adds a `synthetic_query` column and `cleaned_description` column:

```csv
id,title,description,company,cleaned_description,synthetic_query
1,Data Scientist,Python ML experience required...,TechCorp,Python ML experience required,python data scientist machine learning
2,ML Engineer,Deep learning PyTorch skills...,AIStartup,Deep learning PyTorch skills,pytorch deep learning engineer
```

#### 2. Create Training Data

Convert queries and descriptions into training examples for contrastive learning.

```bash
fine-tune-embeddings create-training [OPTIONS]
```

**Required Options:**

- `--input-file, -i`: Input CSV file with queries and descriptions
- `--output-file, -o`: Output file for training data (JSON format)

**Optional Options:**

- `--query-column`: Column name containing queries (default: `synthetic_query`)
- `--description-column`: Column name containing descriptions (default: `cleaned_description`)
- `--num-negatives`: Number of negative examples per positive example (default: `1`)

**Example:**

```bash
fine-tune-embeddings create-training \
  --input-file output/queries.csv \
  --output-file output/training_data.json \
  --num-negatives 2
```

**Output Format:**
Creates a JSON file with training examples:

```json
[
  {
    "text1": "python data scientist machine learning",
    "text2": "Python ML experience required",
    "label": 1.0
  },
  {
    "text1": "python data scientist machine learning",
    "text2": "Deep learning PyTorch skills needed",
    "label": 0.0
  }
]
```

#### 3. Fine-tune Model

Train the embedding model using contrastive learning.

```bash
fine-tune-embeddings fine-tune [OPTIONS]
```

**Required Options:**

- `--training-file, -t`: Training data file (JSON format)
- `--output-dir, -o`: Output directory for fine-tuned model

**Optional Options:**

- `--model-name`: Pre-trained model name to fine-tune (default: `all-MiniLM-L6-v2`)
- `--epochs`: Number of training epochs (default: `3`)
- `--batch-size`: Training batch size (default: `16`)
- `--learning-rate`: Learning rate (default: `2e-5`)
- `--warmup-steps`: Number of warmup steps (default: `100`)

**Example:**

```bash
fine-tune-embeddings fine-tune \
  --training-file output/training_data.json \
  --output-dir output/fine_tuned_model \
  --epochs 5 \
  --batch-size 32 \
  --learning-rate 1e-5
```

**Model Selection:**
Popular base models to choose from:

- `all-MiniLM-L6-v2`: Fast, good general performance (default)
- `all-mpnet-base-v2`: Higher quality, slower
- `multi-qa-MiniLM-L6-cos-v1`: Optimized for question-answering
- `paraphrase-multilingual-MiniLM-L12-v2`: Multilingual support

#### 4. Evaluate Model

Assess the performance of your fine-tuned model.

```bash
fine-tune-embeddings evaluate [OPTIONS]
```

**Required Options:**

- `--model-path, -m`: Path to the fine-tuned model
- `--test-file, -t`: Test data file (CSV format)

**Optional Options:**

- `--baseline-model`: Baseline model for comparison (default: `all-MiniLM-L6-v2`)
- `--query-column`: Column name containing queries (default: `synthetic_query`)
- `--description-column`: Column name containing descriptions (default: `cleaned_description`)
- `--output-file, -o`: Output file for evaluation results (JSON)
- `--k`: Number of top results to consider (default: `5`)

**Example:**

```bash
fine-tune-embeddings evaluate \
  --model-path output/fine_tuned_model \
  --test-file output/queries.csv \
  --baseline-model all-MiniLM-L6-v2 \
  --output-file output/evaluation.json \
  --k 10
```

**Evaluation Metrics:**

- **Precision@k**: Fraction of retrieved documents that are relevant
- **Recall@k**: Fraction of relevant documents that are retrieved
- **Accuracy@k**: For binary relevance, same as precision@k

#### 5. Full Pipeline

Run the complete pipeline from start to finish.

```bash
fine-tune-embeddings full-pipeline [OPTIONS]
```

**Required Options:**

- `--input-file, -i`: Input CSV file containing job descriptions
- `--output-dir, -o`: Output directory for all generated files

**Optional Options:**

- `--model-name`: Pre-trained model name (default: `all-MiniLM-L6-v2`)
- `--description-column`: Column name containing descriptions (default: `description`)
- `--api-key`: OpenAI API key
- `--epochs`: Number of training epochs (default: `3`)
- `--batch-size`: Training batch size (default: `16`)
- `--max-rows`: Maximum rows to process (for testing)

**Example:**

```bash
fine-tune-embeddings full-pipeline \
  --input-file data/job_descriptions.csv \
  --output-dir output/full_run \
  --model-name all-mpnet-base-v2 \
  --epochs 5 \
  --batch-size 32 \
  --max-rows 1000
```

**Pipeline Output:**
The full pipeline creates the following files in the output directory:

```
output/full_run/
├── queries.csv                 # Generated queries
├── training_data.json         # Training examples
├── fine_tuned_model/          # Fine-tuned model files
│   ├── config.json
│   ├── pytorch_model.bin
│   └── ...
└── evaluation_results.json   # Performance metrics
```

### Advanced Usage

#### Custom Configuration

Create a custom configuration file to avoid repeating command-line options:

```yaml
# custom_config.yaml
openai:
  api_key: ${OPENAI_API_KEY}
  model: "gpt-4"
  temperature: 0.5

model:
  base_model: "all-mpnet-base-v2"
  device: "cuda"

training:
  epochs: 5
  batch_size: 32
  learning_rate: 1e-5
  num_negatives: 2

evaluation:
  k: 10
```

Use with any command:

```bash
fine-tune-embeddings --config custom_config.yaml full-pipeline \
  --input-file data/jobs.csv \
  --output-dir output/custom_run
```

#### Batch Processing

For large datasets, process in batches to manage memory and API costs:

```bash
# Process first 1000 rows
fine-tune-embeddings generate-queries \
  --input-file large_dataset.csv \
  --output-file batch1_queries.csv \
  --max-rows 1000

# Process next 1000 rows (you'll need to implement offset logic)
# Or split your CSV file beforehand
```

#### GPU Training

Ensure CUDA is available and specify device:

```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Use GPU for training
fine-tune-embeddings fine-tune \
  --training-file training_data.json \
  --output-dir gpu_model \
  --batch-size 64  # Larger batch size for GPU
```

## Configuration

The project uses YAML configuration files to manage settings across different environments and use cases. This approach provides flexibility while maintaining reproducible results.

### Default Configuration

The default `config.yaml` file contains all configurable parameters:

```yaml
# Fine-tune Text Embeddings Configuration

# OpenAI API settings
openai:
  api_key: ${OPENAI_API_KEY} # Environment variable substitution
  model: "gpt-4o-mini" # Model for query generation
  max_tokens: 100 # Maximum tokens per query
  temperature: 0.7 # Creativity level (0.0-1.0)

# Model settings
model:
  base_model: "all-MiniLM-L6-v2" # Pre-trained model to fine-tune
  device: "auto" # auto, cuda, cpu, mps

# Training settings
training:
  epochs: 3 # Number of training epochs
  batch_size: 16 # Training batch size
  learning_rate: 2e-5 # Learning rate for optimizer
  warmup_steps: 100 # Warmup steps for learning rate scheduler
  num_negatives: 1 # Negative examples per positive example

# Data processing settings
data:
  description_column: "description" # Input column name
  query_column: "synthetic_query" # Generated query column name
  max_rows: null # Limit rows for testing (null = all)

# Evaluation settings
evaluation:
  k: 5 # Top-k for evaluation metrics
  baseline_model: "all-MiniLM-L6-v2" # Model for comparison

# Logging settings
logging:
  level: "INFO" # DEBUG, INFO, WARNING, ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

### Environment-Specific Configurations

Create different configuration files for various environments:

#### Development Configuration (`config_dev.yaml`)

```yaml
# Development settings - faster iteration
openai:
  model: "gpt-3.5-turbo" # Cheaper model for development
  temperature: 0.8

training:
  epochs: 1 # Quick training for testing
  batch_size: 8 # Smaller batch for limited resources

data:
  max_rows: 50 # Process only 50 rows for quick testing

logging:
  level: "DEBUG" # Verbose logging for development
```

#### Production Configuration (`config_prod.yaml`)

```yaml
# Production settings - optimized for quality
openai:
  model: "gpt-4o-mini" # High-quality model
  temperature: 0.5 # More consistent outputs

model:
  base_model: "all-mpnet-base-v2" # Higher quality base model

training:
  epochs: 10 # More thorough training
  batch_size: 32 # Larger batch for efficiency
  learning_rate: 1e-5 # Lower learning rate for stability

evaluation:
  k: 10 # More comprehensive evaluation

logging:
  level: "INFO" # Standard logging level
```

#### GPU Configuration (`config_gpu.yaml`)

```yaml
# GPU-optimized settings
model:
  device: "cuda"

training:
  batch_size: 64 # Larger batch size for GPU
  epochs: 5

# Enable mixed precision training (if supported)
training_args:
  fp16: true
  dataloader_num_workers: 4
```

### Environment Variables

The configuration system supports environment variable substitution using `${VARIABLE_NAME}` syntax:

```bash
# Required environment variables
export OPENAI_API_KEY="your-openai-api-key"

# Optional environment variables
export CUDA_VISIBLE_DEVICES="0,1"    # Specify which GPUs to use
export BATCH_SIZE="32"               # Override batch size
export LOG_LEVEL="DEBUG"             # Override logging level
```

Use in configuration:

```yaml
openai:
  api_key: ${OPENAI_API_KEY}

training:
  batch_size: ${BATCH_SIZE:16} # Default to 16 if not set

logging:
  level: ${LOG_LEVEL:INFO} # Default to INFO if not set
```

### Configuration Validation

The system validates configuration parameters at startup:

```python
# Example validation errors
ConfigurationError: Invalid model name 'invalid-model'
ConfigurationError: Batch size must be positive integer, got -1
ConfigurationError: Learning rate must be between 0 and 1, got 2.0
```

### Advanced Configuration Options

#### Custom Model Configurations

```yaml
model:
  base_model: "sentence-transformers/all-mpnet-base-v2"
  model_kwargs:
    device_map: "auto"
    torch_dtype: "float16"

  # Custom pooling strategy
  pooling_mode: "mean" # mean, max, cls

  # Model-specific parameters
  max_seq_length: 512
  normalize_embeddings: true
```

#### Training Hyperparameters

```yaml
training:
  # Optimizer settings
  optimizer: "AdamW"
  weight_decay: 0.01
  adam_epsilon: 1e-8

  # Learning rate scheduling
  scheduler: "linear"
  warmup_ratio: 0.1

  # Loss function parameters
  loss_function: "CosineSimilarityLoss"
  margin: 0.5 # For MarginMSELoss

  # Regularization
  dropout: 0.1
  gradient_clipping: 1.0
```

#### Data Processing Options

```yaml
data:
  # Text preprocessing
  lowercase: true
  remove_punctuation: false
  max_length: 512

  # Data augmentation
  augment_data: true
  augmentation_ratio: 0.2

  # Filtering
  min_text_length: 10
  max_text_length: 1000
  filter_languages: ["en"]
```

#### Evaluation Configuration

```yaml
evaluation:
  # Metrics to compute
  metrics: ["precision", "recall", "ndcg", "mrr"]

  # Cross-validation
  cv_folds: 5
  test_size: 0.2

  # Evaluation datasets
  test_files:
    - "test_set_1.csv"
    - "test_set_2.csv"

  # Similarity thresholds
  similarity_thresholds: [0.5, 0.7, 0.9]
```

### Using Configuration Files

Specify configuration file with any command:

```bash
# Use custom configuration
fine-tune-embeddings --config config_prod.yaml full-pipeline \
  --input-file data/jobs.csv \
  --output-dir output/prod_run

# Override specific parameters
fine-tune-embeddings --config config_dev.yaml fine-tune \
  --training-file training.json \
  --output-dir model_output \
  --epochs 5  # Overrides config file setting
```

### Configuration Best Practices

1. **Version Control**: Keep configuration files in version control
2. **Environment Separation**: Use different configs for dev/staging/prod
3. **Sensitive Data**: Use environment variables for API keys and secrets
4. **Documentation**: Comment your configuration files thoroughly
5. **Validation**: Test configurations with small datasets first
6. **Backup**: Keep backup configurations for successful runs

## Testing

This project includes a comprehensive test suite to ensure reliability and maintainability. The tests cover unit tests, integration tests, and end-to-end pipeline validation.

### Test Structure

```
tests/
├── __init__.py
├── test_core.py          # Unit tests for core functionality
├── test_main.py          # CLI command tests
├── test_integration.py   # Integration tests (if added)
└── conftest.py          # Pytest configuration and fixtures
```

### Running Tests

#### Prerequisites for Testing

Before running tests, make sure you have the project set up:

**Using uv (Recommended):**

```bash
# Navigate to project directory
cd fine-tune-embeddings

# Create virtual environment with uv
uv venv

# Activate the virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install project dependencies
uv pip install -r requirements.txt

# Install testing dependencies
uv pip install pytest pytest-cov pytest-mock pytest-xdist

# Verify uv setup
uv pip list | grep pytest
```

**Using pip (Alternative):**

```bash
# Navigate to project directory
cd fine-tune-embeddings

# Create virtual environment
python -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install pytest pytest-cov pytest-mock pytest-xdist
```

#### Basic Test Execution

**Method 1: Using uv run (Recommended for uv users)**

```bash
# Make sure you're in the project root directory
cd fine-tune-embeddings

# Run all tests with uv (automatically manages environment)
uv run pytest

# Run with verbose output
uv run pytest -v

# Run specific test file
uv run pytest tests/test_core.py

# Run specific test class
uv run pytest tests/test_core.py::TestDataProcessor

# Run specific test method
uv run pytest tests/test_core.py::TestDataProcessor::test_clean_job_description
```

**Method 2: Using python -m pytest (Most reliable)**

```bash
# Make sure virtual environment is activated
source .venv/bin/activate  # or source venv/bin/activate

# Run all tests
python -m pytest

# Run with verbose output
python -m pytest -v

# Run specific test file
python -m pytest tests/test_core.py

# Run specific test class
python -m pytest tests/test_core.py::TestDataProcessor

# Run specific test method
python -m pytest tests/test_core.py::TestDataProcessor::test_clean_job_description
```

**Method 3: Using uv with activated environment**

```bash
# Activate virtual environment first
source .venv/bin/activate

# Run tests with uv in activated environment
uv run pytest -v
uv run pytest tests/test_core.py
uv run pytest tests/test_main.py
```

**Method 4: Direct pytest (only after successful package installation)**

```bash
# Only works if you've successfully installed the package
# uv pip install -e ".[dev]" or pip install -e ".[dev]"

pytest
pytest -v
pytest tests/test_core.py
```

#### Test Coverage

Generate coverage reports to ensure comprehensive testing:

**Method 1: Using uv run (Recommended for uv users)**

```bash
# Run tests with coverage using uv
uv run pytest --cov=src/fine_tune_embeddings

# Generate HTML coverage report
uv run pytest --cov=src/fine_tune_embeddings --cov-report=html

# Generate both terminal and HTML reports
uv run pytest --cov=src/fine_tune_embeddings --cov-report=html --cov-report=term-missing

# Run coverage with specific test files
uv run pytest tests/test_core.py --cov=src/fine_tune_embeddings --cov-report=term-missing

# View coverage report
open htmlcov/index.html  # On macOS
# or
xdg-open htmlcov/index.html  # On Linux
```

**Method 2: Using python -m pytest (Most reliable)**

```bash
# Make sure virtual environment is activated
source .venv/bin/activate

# Run tests with coverage
python -m pytest --cov=src/fine_tune_embeddings

# Generate HTML coverage report
python -m pytest --cov=src/fine_tune_embeddings --cov-report=html

# Generate both terminal and HTML reports
python -m pytest --cov=src/fine_tune_embeddings --cov-report=html --cov-report=term-missing
```

**Method 3: Using uv with activated environment**

```bash
# Activate virtual environment first
source .venv/bin/activate

# Run coverage with uv
uv run pytest --cov=src/fine_tune_embeddings --cov-report=html --cov-report=term-missing
```

**Method 4: After package installation**

```bash
# Only if package is installed successfully
pytest --cov=fine_tune_embeddings --cov-report=html
```

#### Advanced Testing Options

**Method 1: Using uv run (Recommended for uv users)**

```bash
# Install additional testing dependencies with uv
uv pip install pytest-xdist pytest-benchmark

# Run tests in parallel (faster execution)
uv run pytest -n auto

# Run only fast tests (skip slow integration tests)
uv run pytest -m "not slow"

# Run tests with specific markers
uv run pytest -m "unit"          # Run only unit tests
uv run pytest -m "integration"   # Run only integration tests

# Stop on first failure
uv run pytest -x

# Show local variables in tracebacks
uv run pytest -l

# Run tests matching a pattern
uv run pytest -k "test_data_processor"

# Run with maximum verbosity and detailed output
uv run pytest -vvv --tb=long

# Run tests with live output (no capture)
uv run pytest -s

# Run tests and show durations
uv run pytest --durations=10

# Run tests with custom markers
uv run pytest -m "not slow and not integration"
```

**Method 2: Using python -m pytest (Most reliable)**

```bash
# Make sure virtual environment is activated and dependencies installed
source .venv/bin/activate
pip install pytest-xdist pytest-benchmark

# Run tests in parallel (faster execution)
python -m pytest -n auto

# Run only fast tests (skip slow integration tests)
python -m pytest -m "not slow"

# Run tests with specific markers
python -m pytest -m "unit"          # Run only unit tests
python -m pytest -m "integration"   # Run only integration tests

# Stop on first failure
python -m pytest -x

# Show local variables in tracebacks
python -m pytest -l

# Run tests matching a pattern
python -m pytest -k "test_data_processor"

# Run with maximum verbosity and detailed output
python -m pytest -vvv --tb=long
```

**Method 3: Using uv with activated environment**

```bash
# Activate virtual environment first
source .venv/bin/activate

# Install additional dependencies
uv pip install pytest-xdist pytest-benchmark

# Run advanced test options with uv
uv run pytest -n auto -v
uv run pytest -m "unit" --cov=src/fine_tune_embeddings
uv run pytest -k "test_data" --tb=short
```

**Method 4: Traditional pytest (only after successful package installation)**

```bash
# Traditional pytest commands (only if package is installed)
pytest -n auto
pytest -m "not slow"
pytest -m "unit"
pytest -x
pytest -l
pytest -k "test_data_processor"
```

### Test Categories

#### Unit Tests

Test individual components in isolation:

**Using uv (Recommended):**

```bash
# Test data processing functionality
uv run pytest tests/test_core.py::TestDataProcessor -v

# Test synthetic query generation
uv run pytest tests/test_core.py::TestSyntheticQueryGenerator -v

# Test embedding fine-tuning
uv run pytest tests/test_core.py::TestEmbeddingFineTuner -v

# Test model evaluation
uv run pytest tests/test_core.py::TestModelEvaluator -v
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Test data processing functionality
pytest tests/test_core.py::TestDataProcessor -v

# Test synthetic query generation
pytest tests/test_core.py::TestSyntheticQueryGenerator -v

# Test embedding fine-tuning
pytest tests/test_core.py::TestEmbeddingFineTuner -v

# Test model evaluation
pytest tests/test_core.py::TestModelEvaluator -v
```

#### CLI Tests

Test command-line interface functionality:

**Using uv (Recommended):**

```bash
# Test CLI commands
uv run pytest tests/test_main.py -v

# Test specific CLI command
uv run pytest tests/test_main.py::TestCLI::test_generate_queries_command -v
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Test CLI commands
pytest tests/test_main.py -v

# Test specific CLI command
pytest tests/test_main.py::TestCLI::test_generate_queries_command -v
```

#### Integration Tests

Test complete workflows:

**Using uv (Recommended):**

```bash
# Test end-to-end pipeline
uv run pytest tests/test_core.py::TestIntegration::test_end_to_end_pipeline -v
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Test end-to-end pipeline
pytest tests/test_core.py::TestIntegration::test_end_to_end_pipeline -v
```

### Test Configuration

The project uses `pytest.ini` for test configuration:

```ini
[tool:pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts =
    --verbose
    --tb=short
    --cov=fine_tune_embeddings
    --cov-report=html
    --cov-report=term-missing
    --cov-fail-under=80
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    integration: marks tests as integration tests
    unit: marks tests as unit tests
```

### Mock Testing

The tests use mocking to avoid external dependencies:

```python
# Example: Testing without actual OpenAI API calls
@patch('fine_tune_embeddings.core.OpenAI')
def test_generate_query(self, mock_openai):
    # Mock OpenAI response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = "Python data scientist remote"

    mock_client = Mock()
    mock_client.chat.completions.create.return_value = mock_response
    mock_openai.return_value = mock_client

    # Test the functionality
    generator = SyntheticQueryGenerator(api_key="test_key")
    query = generator.generate_query("Python ML job description")

    assert query == "Python data scientist remote"
```

### Test Data

Create test data for consistent testing:

```bash
# Create test data directory
mkdir -p tests/data

# Create sample test data
cat > tests/data/sample_jobs.csv << EOF
id,title,description
1,Data Scientist,Python and machine learning experience required
2,ML Engineer,Deep learning and PyTorch skills needed
3,AI Researcher,Computer vision and NLP expertise required
EOF
```

### Continuous Integration

For CI/CD pipelines, use these commands:

**Using uv (Recommended):**

```bash
# Install dependencies
uv sync

# Run linting
uv run flake8 src/ tests/
uv run black --check src/ tests/
uv run isort --check-only src/ tests/

# Run tests with coverage
uv run pytest --cov=fine_tune_embeddings --cov-report=xml --cov-fail-under=80

# Generate coverage badge
uv run coverage-badge -o coverage.svg

# Run all quality checks in sequence
uv run flake8 src/ tests/ && \
uv run black --check src/ tests/ && \
uv run isort --check-only src/ tests/ && \
uv run pytest --cov=fine_tune_embeddings --cov-fail-under=80
```

**Using traditional pip:**

```bash
# Install dependencies
pip install -e ".[dev]"

# Run linting
flake8 src/ tests/
black --check src/ tests/
isort --check-only src/ tests/

# Run tests with coverage
pytest --cov=fine_tune_embeddings --cov-report=xml --cov-fail-under=80

# Generate coverage badge
coverage-badge -o coverage.svg
```

**GitHub Actions Example:**

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.8, 3.9, 3.10, 3.11]

    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v2
        with:
          version: "latest"

      - name: Set up Python ${{ matrix.python-version }}
        run: uv python install ${{ matrix.python-version }}

      - name: Install dependencies
        run: uv sync --all-extras

      - name: Run linting
        run: |
          uv run flake8 src/ tests/
          uv run black --check src/ tests/
          uv run isort --check-only src/ tests/

      - name: Run tests
        run: uv run pytest --cov=fine_tune_embeddings --cov-report=xml

      - name: Upload coverage to Codecov
        uses: codecov/codecov-action@v3
```

### Performance Testing

Test performance with larger datasets:

**Using uv (Recommended):**

```bash
# Create performance test data
uv run python -c "
import pandas as pd
import numpy as np

# Generate large test dataset
data = {
    'id': range(1000),
    'title': [f'Job Title {i}' for i in range(1000)],
    'description': [f'Job description {i} with Python ML requirements' for i in range(1000)]
}
df = pd.DataFrame(data)
df.to_csv('tests/data/large_dataset.csv', index=False)
"

# Run performance tests
uv run pytest tests/test_performance.py -v --benchmark-only

# Run performance tests with detailed benchmarks
uv run pytest tests/test_performance.py --benchmark-verbose

# Run performance tests and save results
uv run pytest tests/test_performance.py --benchmark-json=benchmark_results.json
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Create performance test data
python -c "
import pandas as pd
import numpy as np

# Generate large test dataset
data = {
    'id': range(1000),
    'title': [f'Job Title {i}' for i in range(1000)],
    'description': [f'Job description {i} with Python ML requirements' for i in range(1000)]
}
df = pd.DataFrame(data)
df.to_csv('tests/data/large_dataset.csv', index=False)
"

# Run performance tests
pytest tests/test_performance.py -v --benchmark-only
```

### Debugging Tests

Debug failing tests effectively:

**Using uv (Recommended):**

```bash
# Run with Python debugger
uv run pytest --pdb

# Run with detailed output
uv run pytest -vvv --tb=long

# Run specific failing test with maximum detail
uv run pytest tests/test_core.py::TestDataProcessor::test_clean_job_description -vvv --tb=long --capture=no

# Run tests with live logging output
uv run pytest --log-cli-level=DEBUG

# Run tests and drop into debugger on failure
uv run pytest --pdb-trace
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Run with Python debugger
pytest --pdb

# Run with detailed output
pytest -vvv --tb=long

# Run specific failing test with maximum detail
pytest tests/test_core.py::TestDataProcessor::test_clean_job_description -vvv --tb=long --capture=no
```

### Test Environment Setup

Set up isolated test environment:

**Using uv (Recommended):**

```bash
# Create test-specific environment variables
export OPENAI_API_KEY="test-key-for-mocking"
export TEST_MODE="true"

# Run tests with test configuration
uv run pytest --config tests/test_config.yaml

# Run tests with environment variables
uv run --env-file tests/.test.env pytest

# Run tests in isolated environment
uv run --isolated pytest
```

**Using traditional pip/pytest:**

```bash
# Activate virtual environment first
source venv/bin/activate  # or .venv/bin/activate

# Create test-specific environment variables
export OPENAI_API_KEY="test-key-for-mocking"
export TEST_MODE="true"

# Run tests with test configuration
pytest --config tests/test_config.yaml
```

### Custom Test Fixtures

The project includes useful test fixtures:

```python
# Example fixtures in conftest.py
@pytest.fixture
def sample_job_data():
    return pd.DataFrame({
        'id': [1, 2, 3],
        'description': [
            'Python ML engineer position',
            'Deep learning researcher role',
            'Data scientist with NLP skills'
        ]
    })

@pytest.fixture
def mock_openai_client():
    with patch('fine_tune_embeddings.core.OpenAI') as mock:
        yield mock
```

### Test Best Practices

1. **Isolation**: Each test should be independent
2. **Mocking**: Mock external dependencies (APIs, file systems)
3. **Coverage**: Aim for >80% code coverage
4. **Speed**: Keep unit tests fast (<1 second each)
5. **Clarity**: Use descriptive test names and clear assertions
6. **Data**: Use minimal, focused test data
7. **Cleanup**: Clean up any created files or state

## Examples

This section provides practical examples of how to use the fine-tuning solution for different scenarios and use cases.

### Example 1: Job Search Fine-tuning (Complete Walkthrough)

This example demonstrates the complete process of fine-tuning embeddings for AI/ML job search.

#### Step 1: Prepare Your Data

Create a comprehensive job dataset:

```bash
# Create data directory
mkdir -p examples/job_search/data

# Download or create job data
cat > examples/job_search/data/ai_ml_jobs.csv << 'EOF'
id,title,company,description,location,salary_range
1,Senior Data Scientist,TechCorp,"We are seeking a Senior Data Scientist with 5+ years of experience in Python, machine learning, and statistical modeling. The ideal candidate will have expertise in deep learning frameworks like TensorFlow and PyTorch, experience with large-scale data processing using Spark, and strong skills in data visualization. Responsibilities include developing predictive models, conducting A/B tests, and collaborating with product teams. Requirements: PhD in Computer Science, Statistics, or related field; experience with cloud platforms (AWS, GCP); proficiency in SQL and NoSQL databases.",San Francisco,150000-200000
2,Machine Learning Engineer,AIStartup,"Join our ML team to build and deploy production ML systems. You'll work on developing scalable ML pipelines, optimizing model performance, and implementing MLOps best practices. Required skills include Python, Docker, Kubernetes, and experience with ML frameworks. You'll be responsible for model deployment, monitoring, and maintenance in cloud environments. Bachelor's degree in Engineering or Computer Science required. Experience with CI/CD pipelines and infrastructure as code is a plus.",New York,120000-160000
3,Computer Vision Engineer,RoboticsInc,"We're looking for a Computer Vision Engineer to work on autonomous vehicle perception systems. The role involves developing algorithms for object detection, semantic segmentation, and 3D scene understanding. Required skills include OpenCV, deep learning for computer vision, and experience with camera calibration and sensor fusion. You'll work with large datasets and implement real-time vision systems. MS in Computer Vision or related field preferred.",Austin,130000-170000
4,NLP Research Scientist,LanguageAI,"Research Scientist position focused on natural language processing and large language models. You'll conduct cutting-edge research in transformer architectures, fine-tuning techniques, and multimodal AI. The role involves publishing papers, implementing novel algorithms, and collaborating with academic partners. Requirements include PhD in NLP/AI, experience with Hugging Face transformers, and track record of publications in top-tier conferences like ACL, EMNLP, or NeurIPS.",Remote,160000-220000
5,Data Engineer,DataCorp,"Data Engineer role focusing on building robust data infrastructure and ETL pipelines. You'll work with big data technologies like Hadoop, Spark, and Kafka to process terabytes of data daily. Responsibilities include designing data warehouses, optimizing query performance, and ensuring data quality. Required skills include Python, SQL, cloud platforms, and experience with data modeling. Knowledge of streaming data processing and real-time analytics is preferred.",Seattle,110000-150000
EOF
```

#### Step 2: Run the Complete Pipeline

Execute the full fine-tuning process:

```bash
# Set up environment
export OPENAI_API_KEY="your-api-key-here"
cd examples/job_search

# Run the complete pipeline
fine-tune-embeddings full-pipeline \
  --input-file data/ai_ml_jobs.csv \
  --output-dir output \
  --api-key $OPENAI_API_KEY \
  --epochs 3 \
  --batch-size 16 \
  --model-name all-MiniLM-L6-v2
```

#### Step 3: Test the Fine-tuned Model

Create a test script to evaluate the results:

```python
# test_job_search.py
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

# Load the fine-tuned model
model = SentenceTransformer('output/fine_tuned_model')

# Load job data
jobs_df = pd.read_csv('data/ai_ml_jobs.csv')

# Test queries
test_queries = [
    "python machine learning engineer",
    "computer vision autonomous vehicles",
    "nlp transformer research scientist",
    "data engineering spark hadoop",
    "deep learning tensorflow pytorch"
]

# Encode queries and job descriptions
query_embeddings = model.encode(test_queries)
job_embeddings = model.encode(jobs_df['description'].tolist())

# Compute similarities
similarities = cosine_similarity(query_embeddings, job_embeddings)

# Display results
for i, query in enumerate(test_queries):
    print(f"\nQuery: '{query}'")
    print("-" * 50)

    # Get top 3 matches
    top_indices = np.argsort(similarities[i])[::-1][:3]

    for rank, job_idx in enumerate(top_indices, 1):
        job = jobs_df.iloc[job_idx]
        score = similarities[i][job_idx]
        print(f"{rank}. {job['title']} at {job['company']} (Score: {score:.3f})")
        print(f"   Location: {job['location']}, Salary: {job['salary_range']}")
```

Run the test:

```bash
python test_job_search.py
```

Expected output:

```
Query: 'python machine learning engineer'
--------------------------------------------------
1. Machine Learning Engineer at AIStartup (Score: 0.847)
   Location: New York, Salary: 120000-160000
2. Senior Data Scientist at TechCorp (Score: 0.782)
   Location: San Francisco, Salary: 150000-200000
3. Data Engineer at DataCorp (Score: 0.654)
   Location: Seattle, Salary: 110000-150000
```

### Example 2: Academic Paper Matching

Fine-tune embeddings to match research queries with academic papers.

#### Data Preparation

```python
# create_academic_data.py
import pandas as pd

papers = [
    {
        'id': 1,
        'title': 'Attention Is All You Need',
        'abstract': 'We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.',
        'authors': 'Vaswani et al.',
        'venue': 'NeurIPS 2017'
    },
    {
        'id': 2,
        'title': 'BERT: Pre-training of Deep Bidirectional Transformers',
        'abstract': 'We introduce BERT, which stands for Bidirectional Encoder Representations from Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers.',
        'authors': 'Devlin et al.',
        'venue': 'NAACL 2019'
    }
    # Add more papers...
]

df = pd.DataFrame(papers)
df.to_csv('academic_papers.csv', index=False)
```

#### Fine-tuning Process

```bash
# Generate queries for academic papers
fine-tune-embeddings generate-queries \
  --input-file academic_papers.csv \
  --output-file academic_queries.csv \
  --description-column abstract \
  --api-key $OPENAI_API_KEY

# Create training data
fine-tune-embeddings create-training \
  --input-file academic_queries.csv \
  --output-file academic_training.json \
  --description-column abstract

# Fine-tune model
fine-tune-embeddings fine-tune \
  --training-file academic_training.json \
  --output-dir academic_model \
  --epochs 5
```

### Example 3: E-commerce Product Search

Fine-tune embeddings for product search and recommendation.

#### Product Data Setup

```python
# create_product_data.py
import pandas as pd

products = [
    {
        'id': 'LAPTOP001',
        'name': 'MacBook Pro 16-inch',
        'description': 'Apple MacBook Pro 16-inch with M2 Pro chip, 16GB RAM, 512GB SSD. Features Liquid Retina XDR display, advanced camera and audio, and all-day battery life. Perfect for professional video editing, software development, and creative work.',
        'category': 'Laptops',
        'price': 2499.00,
        'brand': 'Apple'
    },
    {
        'id': 'PHONE001',
        'name': 'iPhone 15 Pro',
        'description': 'iPhone 15 Pro with titanium design, A17 Pro chip, and advanced camera system. Features 48MP main camera, 5x telephoto zoom, and Action Button. Available in multiple colors with premium build quality.',
        'category': 'Smartphones',
        'price': 999.00,
        'brand': 'Apple'
    }
    # Add more products...
]

df = pd.DataFrame(products)
df.to_csv('products.csv', index=False)
```

#### Search Implementation

```python
# product_search.py
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np

class ProductSearchEngine:
    def __init__(self, model_path, products_file):
        self.model = SentenceTransformer(model_path)
        self.products = pd.read_csv(products_file)
        self.product_embeddings = self.model.encode(
            self.products['description'].tolist()
        )

    def search(self, query, top_k=5):
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.product_embeddings)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []

        for idx in top_indices:
            product = self.products.iloc[idx]
            results.append({
                'product': product,
                'similarity': similarities[idx]
            })

        return results

# Usage
search_engine = ProductSearchEngine('fine_tuned_model', 'products.csv')
results = search_engine.search('laptop for video editing')

for result in results:
    product = result['product']
    score = result['similarity']
    print(f"{product['name']} - ${product['price']} (Score: {score:.3f})")
```

### Example 4: Custom Domain Fine-tuning

Adapt the solution for your specific domain.

#### Custom Data Processor

```python
# custom_processor.py
from fine_tune_embeddings.core import DataProcessor
import re

class LegalDocumentProcessor(DataProcessor):
    """Custom processor for legal documents."""

    def clean_legal_document(self, text):
        """Clean legal document text."""
        # Remove legal boilerplate
        text = re.sub(r'WHEREAS.*?;', '', text, flags=re.DOTALL)
        text = re.sub(r'NOW, THEREFORE.*?:', '', text, flags=re.DOTALL)

        # Remove citations
        text = re.sub(r'\d+\s+U\.S\.C\.\s+§\s+\d+', '', text)

        # Apply base cleaning
        return super().clean_job_description(text)

# Usage in custom pipeline
processor = LegalDocumentProcessor()
cleaned_docs = df['document'].apply(processor.clean_legal_document)
```

#### Custom Query Generator

```python
# custom_generator.py
from fine_tune_embeddings.core import SyntheticQueryGenerator

class LegalQueryGenerator(SyntheticQueryGenerator):
    """Custom query generator for legal documents."""

    def __init__(self, api_key):
        super().__init__(api_key)
        # Custom prompt for legal domain
        self.prompt_template = lambda doc: f"""
        Read the following legal document excerpt and create a search query
        that a lawyer might use to find this document. Focus on legal concepts,
        case types, and relevant statutes.

        Document: {doc}

        Query:"""

# Usage
legal_generator = LegalQueryGenerator(api_key="your-key")
legal_queries = legal_generator.generate_queries_batch(legal_docs)
```

### Example 5: Multilingual Fine-tuning

Fine-tune embeddings for multilingual search.

#### Multilingual Setup

```python
# multilingual_example.py
from sentence_transformers import SentenceTransformer

# Use multilingual base model
model_name = "paraphrase-multilingual-MiniLM-L12-v2"

# Multilingual job data
multilingual_jobs = [
    {
        'language': 'en',
        'description': 'Python developer with machine learning experience'
    },
    {
        'language': 'es',
        'description': 'Desarrollador Python con experiencia en aprendizaje automático'
    },
    {
        'language': 'fr',
        'description': 'Développeur Python avec expérience en apprentissage automatique'
    }
]

# Fine-tune with multilingual data
fine-tune-embeddings full-pipeline \
  --input-file multilingual_jobs.csv \
  --output-dir multilingual_model \
  --model-name paraphrase-multilingual-MiniLM-L12-v2
```

### Example 6: Real-time Search API

Deploy the fine-tuned model as a REST API.

#### Flask API Implementation

```python
# search_api.py
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load model and data at startup
model = SentenceTransformer('fine_tuned_model')
jobs_df = pd.read_csv('jobs.csv')
job_embeddings = model.encode(jobs_df['description'].tolist())

@app.route('/search', methods=['POST'])
def search():
    data = request.json
    query = data.get('query', '')
    top_k = data.get('top_k', 5)

    if not query:
        return jsonify({'error': 'Query is required'}), 400

    # Encode query
    query_embedding = model.encode([query])

    # Compute similarities
    similarities = cosine_similarity(query_embedding, job_embeddings)[0]

    # Get top results
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        job = jobs_df.iloc[idx]
        results.append({
            'id': job['id'],
            'title': job['title'],
            'company': job['company'],
            'similarity': float(similarities[idx])
        })

    return jsonify({
        'query': query,
        'results': results
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
```

#### API Usage

```bash
# Start the API
python search_api.py

# Test the API
curl -X POST http://localhost:5000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "python machine learning", "top_k": 3}'
```

### Example 7: Batch Processing Large Datasets

Handle large datasets efficiently.

#### Batch Processing Script

```python
# batch_process.py
import pandas as pd
from pathlib import Path
import argparse

def process_large_dataset(input_file, output_dir, batch_size=1000):
    """Process large dataset in batches."""

    # Read data in chunks
    chunk_iter = pd.read_csv(input_file, chunksize=batch_size)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    for i, chunk in enumerate(chunk_iter):
        print(f"Processing batch {i+1}...")

        # Save chunk
        chunk_file = output_path / f"batch_{i+1}.csv"
        chunk.to_csv(chunk_file, index=False)

        # Process chunk
        subprocess.run([
            'fine-tune-embeddings', 'generate-queries',
            '--input-file', str(chunk_file),
            '--output-file', str(output_path / f"queries_{i+1}.csv"),
            '--api-key', os.environ['OPENAI_API_KEY']
        ])

    # Combine results
    combine_results(output_path)

def combine_results(output_dir):
    """Combine batch results into single file."""
    query_files = list(Path(output_dir).glob("queries_*.csv"))
    combined_df = pd.concat([pd.read_csv(f) for f in query_files])
    combined_df.to_csv(output_dir / "combined_queries.csv", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1000)

    args = parser.parse_args()
    process_large_dataset(args.input_file, args.output_dir, args.batch_size)
```

### Performance Optimization Tips

1. **GPU Usage**: Use CUDA for faster training
2. **Batch Size**: Increase batch size for better GPU utilization
3. **Model Selection**: Choose appropriate model size for your use case
4. **Caching**: Cache embeddings for frequently accessed data
5. **Quantization**: Use model quantization for faster inference
6. **Parallel Processing**: Process data in parallel when possible

These examples demonstrate the flexibility and power of the fine-tuning solution across various domains and use cases. Adapt these patterns to your specific requirements and data.

## API Reference

### Core Classes

#### DataProcessor

```python
from fine_tune_embeddings.core import DataProcessor

processor = DataProcessor()
```

**Methods:**

- `remove_irrelevant_sections(description: str) -> str`

  - Removes company info, benefits, and responsibilities sections
  - Returns cleaned description focusing on requirements

- `extract_qualifications_from_html(description: str) -> str`

  - Extracts qualifications and requirements sections
  - Returns relevant portion or original text if no match

- `remove_eoe_notes(description: str) -> str`

  - Removes Equal Opportunity Employer boilerplate text
  - Returns cleaned description

- `clean_job_description(description: str) -> str`

  - Applies all cleaning functions in sequence
  - Returns fully processed description

- `load_job_data(file_path: Union[str, Path]) -> pd.DataFrame`
  - Loads job data from CSV file
  - Returns pandas DataFrame

#### SyntheticQueryGenerator

```python
from fine_tune_embeddings.core import SyntheticQueryGenerator

generator = SyntheticQueryGenerator(api_key="your-key", model="gpt-4o-mini")
```

**Methods:**

- `generate_query(job_description: str) -> str`

  - Generates single synthetic query for job description
  - Returns query string

- `generate_queries_batch(job_descriptions: List[str], batch_size: int = 10) -> List[str]`
  - Generates queries for multiple descriptions
  - Returns list of query strings

#### EmbeddingFineTuner

```python
from fine_tune_embeddings.core import EmbeddingFineTuner

fine_tuner = EmbeddingFineTuner(model_name="all-MiniLM-L6-v2", device="auto")
```

**Methods:**

- `load_model()`

  - Loads the pre-trained sentence transformer model

- `prepare_training_data(queries: List[str], job_descriptions: List[str]) -> List[InputExample]`

  - Creates positive training examples from query-description pairs
  - Returns list of InputExample objects

- `create_negative_examples(queries: List[str], job_descriptions: List[str], num_negatives: int = 1) -> List[InputExample]`

  - Creates negative training examples by mismatching queries and descriptions
  - Returns list of negative InputExample objects

- `fine_tune(train_examples: List[InputExample], output_path: str, epochs: int = 3, batch_size: int = 16, learning_rate: float = 2e-5, warmup_steps: int = 100)`
  - Fine-tunes the embedding model using contrastive learning
  - Saves model to output_path

#### ModelEvaluator

```python
from fine_tune_embeddings.core import ModelEvaluator

evaluator = ModelEvaluator(model_path="path/to/model")
```

**Methods:**

- `load_model()`

  - Loads model for evaluation

- `encode_texts(texts: List[str]) -> np.ndarray`

  - Encodes texts using the loaded model
  - Returns embedding matrix

- `compute_similarity_scores(queries: List[str], job_descriptions: List[str]) -> np.ndarray`

  - Computes cosine similarity between queries and descriptions
  - Returns similarity matrix

- `evaluate_retrieval(queries: List[str], job_descriptions: List[str], ground_truth_indices: List[int], k: int = 5) -> Dict[str, float]`

  - Evaluates retrieval performance using precision@k, recall@k, accuracy@k
  - Returns metrics dictionary

- `compare_models(baseline_model_path: str, queries: List[str], job_descriptions: List[str], ground_truth_indices: List[int]) -> Dict[str, Dict[str, float]]`
  - Compares fine-tuned model with baseline
  - Returns comparison results

### CLI Commands

All CLI commands are accessible via the `fine-tune-embeddings` command:

```bash
fine-tune-embeddings [GLOBAL_OPTIONS] COMMAND [COMMAND_OPTIONS]
```

**Global Options:**

- `--config, -c`: Configuration file path
- `--verbose, -v`: Enable verbose logging
- `--help`: Show help message

**Commands:**

- `generate-queries`: Generate synthetic queries
- `create-training`: Create training data
- `fine-tune`: Fine-tune embedding model
- `evaluate`: Evaluate model performance
- `full-pipeline`: Run complete pipeline

## Performance

### Benchmarks

Performance metrics on various datasets and hardware configurations:

#### Dataset Sizes

| Dataset Size | Query Generation | Training Time | Evaluation Time |
| ------------ | ---------------- | ------------- | --------------- |
| 100 jobs     | 2 minutes        | 5 minutes     | 30 seconds      |
| 1,000 jobs   | 15 minutes       | 20 minutes    | 2 minutes       |
| 10,000 jobs  | 2.5 hours        | 2 hours       | 15 minutes      |
| 100,000 jobs | 25 hours         | 8 hours       | 2 hours         |

#### Hardware Performance

| Hardware       | Training Speed | Memory Usage | Recommended Batch Size |
| -------------- | -------------- | ------------ | ---------------------- |
| CPU (8 cores)  | 1x             | 4GB          | 8                      |
| GPU (RTX 3080) | 5x             | 8GB          | 32                     |
| GPU (A100)     | 10x            | 16GB         | 64                     |

#### Model Comparison

| Base Model           | Size  | Speed  | Quality | Use Case        |
| -------------------- | ----- | ------ | ------- | --------------- |
| all-MiniLM-L6-v2     | 80MB  | Fast   | Good    | General purpose |
| all-mpnet-base-v2    | 420MB | Medium | Better  | High quality    |
| all-distilroberta-v1 | 290MB | Medium | Good    | Balanced        |

### Optimization Tips

1. **GPU Acceleration**

   ```bash
   # Enable GPU training
   export CUDA_VISIBLE_DEVICES=0
   fine-tune-embeddings fine-tune --batch-size 64
   ```

2. **Memory Optimization**

   ```python
   # Use gradient checkpointing for large models
   training_args = {
       'gradient_checkpointing': True,
       'fp16': True,  # Mixed precision training
       'dataloader_num_workers': 4
   }
   ```

3. **Batch Processing**

   ```bash
   # Process large datasets in chunks
   split -l 1000 large_dataset.csv chunk_
   for chunk in chunk_*; do
       fine-tune-embeddings generate-queries --input-file $chunk
   done
   ```

4. **Caching Strategies**

   ```python
   # Cache embeddings for reuse
   import joblib

   embeddings = model.encode(texts)
   joblib.dump(embeddings, 'cached_embeddings.pkl')
   ```

## Contributing

We welcome contributions to improve this project! Here's how you can help:

### Development Setup

1. **Fork and Clone**

   ```bash
   git clone https://github.com/YOUR_USERNAME/fine-tune-embeddings.git
   cd fine-tune-embeddings
   ```

2. **Install Development Dependencies**

   ```bash
   uv pip install -e ".[dev]"
   pre-commit install
   ```

3. **Run Tests**
   ```bash
   pytest
   black --check src/ tests/
   flake8 src/ tests/
   ```

### Contribution Guidelines

1. **Code Style**: Follow PEP 8 and use Black for formatting
2. **Testing**: Add tests for new features and maintain >80% coverage
3. **Documentation**: Update README and docstrings for new functionality
4. **Commits**: Use conventional commit messages
5. **Pull Requests**: Include clear description and link to issues

### Areas for Contribution

- **New Domains**: Adapt the solution for other domains (legal, medical, etc.)
- **Model Support**: Add support for new embedding models
- **Evaluation Metrics**: Implement additional evaluation metrics
- **Performance**: Optimize training and inference speed
- **Documentation**: Improve examples and tutorials
- **Testing**: Add more comprehensive test coverage

## Troubleshooting

### Common Issues and Solutions

#### Installation Issues

**Problem**: `pip install` fails with dependency conflicts

```bash
ERROR: pip's dependency resolver does not currently consider all the packages that are installed
```

**Solution**: Use a fresh virtual environment

```bash
# Remove existing environment
rm -rf venv/

# Create new environment
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

**Problem**: CUDA out of memory during training

```bash
RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB
```

**Solution**: Reduce batch size or use gradient accumulation

```bash
fine-tune-embeddings fine-tune --batch-size 8  # Reduce from default 16
```

#### API Issues

**Problem**: OpenAI API rate limit exceeded

```bash
openai.error.RateLimitError: Rate limit reached
```

**Solution**: Implement retry logic or reduce batch size

```bash
fine-tune-embeddings generate-queries --batch-size 5  # Reduce from default 10
```

**Problem**: Invalid API key

```bash
openai.error.AuthenticationError: Invalid API key
```

**Solution**: Verify API key is correctly set

```bash
echo $OPENAI_API_KEY  # Should show your key
export OPENAI_API_KEY="your-actual-key-here"
```

#### Training Issues

**Problem**: Model training is very slow
**Solution**:

- Use GPU if available
- Increase batch size
- Use a smaller base model for testing

**Problem**: Poor evaluation results
**Solution**:

- Increase training epochs
- Add more training data
- Adjust learning rate
- Use a larger base model

#### Data Issues

**Problem**: Empty or malformed CSV file

```bash
pandas.errors.EmptyDataError: No columns to parse from file
```

**Solution**: Verify CSV format and content

```bash
head -5 your_data.csv  # Check first few lines
csvlint your_data.csv  # Validate CSV format
```

**Problem**: Missing required columns

```bash
KeyError: 'description'
```

**Solution**: Specify correct column name

```bash
fine-tune-embeddings generate-queries --description-column "job_description"
```

### Getting Help

1. **Check Documentation**: Review this README and examples
2. **Search Issues**: Look for similar problems in GitHub issues
3. **Create Issue**: Open a new issue with:

   - Error message and full traceback
   - System information (OS, Python version, GPU)
   - Minimal reproducible example
   - Steps you've already tried

4. **Community Support**: Join our discussions for community help

### Debug Mode

Enable debug logging for detailed troubleshooting:

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
fine-tune-embeddings --verbose generate-queries --input-file data.csv

# Or use debug configuration
fine-tune-embeddings --config debug_config.yaml full-pipeline
```

### Performance Debugging

Profile performance issues:

```python
# Profile memory usage
import tracemalloc
tracemalloc.start()

# Your code here
model = SentenceTransformer('model_path')
embeddings = model.encode(texts)

# Check memory usage
current, peak = tracemalloc.get_traced_memory()
print(f"Current memory usage: {current / 1024 / 1024:.1f} MB")
print(f"Peak memory usage: {peak / 1024 / 1024:.1f} MB")
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024 Dotcomputercraft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## References

1. Shaw Talebi. "Fine-Tuning Text Embeddings For Domain-Specific Search." _Medium_, January 24, 2025. [https://shawhin.medium.com/fine-tuning-text-embeddings-f913b882b11c](https://shawhin.medium.com/fine-tuning-text-embeddings-f913b882b11c)

2. ShawhinT/YouTube-Blog GitHub Repository. "Fine-tuning Embeddings Example." [https://github.com/ShawhinT/YouTube-Blog/tree/main/LLMs/fine-tuning-embeddings](https://github.com/ShawhinT/YouTube-Blog/tree/main/LLMs/fine-tuning-embeddings)

3. Reimers, Nils, and Iryna Gurevych. "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." _Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)_, 2019.

4. Karpukhin, Vladimir, et al. "Dense Passage Retrieval for Open-Domain Question Answering." _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2020.

5. Thakur, Nandan, et al. "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models." _Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks_, 2021.

---

**Built with ❤️ by Dotcomputercraft**

#### Environment Variable Issues

**Problem**: Environment variables not being loaded

```bash
KeyError: 'OPENAI_API_KEY'
```

**Solution**: Verify environment setup

```bash
# Check if .env file exists and has correct format
cat .env

# Verify environment variables are loaded
echo $OPENAI_API_KEY

# With uv, use --env-file flag explicitly
uv run --env-file .env fine-tune-embeddings --help

# Check for syntax errors in .env file
grep -n "=" .env | head -5
```

**Problem**: Invalid environment variable values

```bash
ValueError: Invalid device 'invalid_device'
```

**Solution**: Check .env.example for valid values

```bash
# Copy fresh example file
cp .env.example .env.new

# Compare with your current .env
diff .env .env.new

# Validate specific variables
python -c "
import os
print('OPENAI_API_KEY:', 'SET' if os.getenv('OPENAI_API_KEY') else 'NOT SET')
print('DEVICE:', os.getenv('DEVICE', 'auto'))
print('LOG_LEVEL:', os.getenv('LOG_LEVEL', 'INFO'))
"
```

**Problem**: Environment file not found

```bash
FileNotFoundError: .env file not found
```

**Solution**: Create environment file from template

```bash
# Create .env from example
cp .env.example .env

# Or create minimal .env file
cat > .env << EOF
OPENAI_API_KEY=your-actual-api-key-here
LOG_LEVEL=INFO
EOF
```

#### Command Not Found Issues

**Problem**: `zsh: command not found: fine-tune-embeddings`

```bash
zsh: command not found: fine-tune-embeddings
```

**Solution**: The package needs to be installed first

```bash
# Option 1: Install the package
cd fine-tune-embeddings
uv pip install -e ".[dev]"  # or pip install -e ".[dev]"
fine-tune-embeddings --help  # Should work now

# Option 2: Run without installation
uv run python src/fine_tune_embeddings/main.py --help
# or
python src/fine_tune_embeddings/main.py --help
```

**Problem**: Package installation fails

```bash
ERROR: Could not find a version that satisfies the requirement
```

**Solution**: Check Python version and dependencies

```bash
# Check Python version (needs 3.8+)
python --version

# Update pip
pip install --upgrade pip

# Install with verbose output to see what's failing
pip install -e ".[dev]" -v

# Try installing dependencies separately
pip install -r requirements.txt
```

**Problem**: Module not found after installation

```bash
ModuleNotFoundError: No module named 'fine_tune_embeddings'
```

**Solution**: Verify installation and Python path

```bash
# Check if package is installed
pip list | grep fine-tune-embeddings

# Verify Python path
python -c "import sys; print(sys.path)"

# Reinstall in development mode
pip uninstall fine-tune-embeddings
pip install -e ".[dev]"

# Or run directly from source
python -m fine_tune_embeddings.main --help
```

### Quick Test Commands

For quick reference, here are the most commonly used test commands:

**Using uv (Recommended):**

```bash
# Navigate to project directory
cd fine-tune-embeddings

# Quick setup and test with uv
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt pytest pytest-cov
uv run pytest -v

# Alternative: Let uv handle everything automatically
uv run pytest -v  # uv will create environment and install dependencies

# Run specific test categories with uv
uv run pytest tests/test_core.py -v          # Core functionality tests
uv run pytest tests/test_main.py -v          # CLI tests

# Run with coverage using uv
uv run pytest --cov=src/fine_tune_embeddings --cov-report=term-missing

# Run and generate HTML coverage report with uv
uv run pytest --cov=src/fine_tune_embeddings --cov-report=html
open htmlcov/index.html  # View coverage report

# Advanced uv test commands
uv run pytest -n auto -v                     # Parallel execution
uv run pytest -m "unit" --cov=src/fine_tune_embeddings  # Unit tests with coverage
uv run pytest -k "test_data" --tb=short      # Pattern matching with short traceback
```

**Using pip (Alternative):**

```bash
# Navigate to project directory
cd fine-tune-embeddings

# Setup and test with pip
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt pytest pytest-cov
python -m pytest -v

# Run specific test categories
python -m pytest tests/test_core.py -v          # Core functionality tests
python -m pytest tests/test_main.py -v          # CLI tests

# Run with coverage
python -m pytest --cov=src/fine_tune_embeddings --cov-report=term-missing

# Run and generate HTML coverage report
python -m pytest --cov=src/fine_tune_embeddings --cov-report=html
open htmlcov/index.html  # View coverage report
```

### Troubleshooting Tests

**Problem**: Import errors when running tests

```bash
ImportError: attempted relative import with no known parent package
```

**Solution**: Use python -m pytest instead of pytest directly

```bash
# Instead of: pytest
# Use: python -m pytest

# Make sure you're in the project root directory
cd fine-tune-embeddings
python -m pytest -v
```

**Problem**: Module not found errors

```bash
ModuleNotFoundError: No module named 'fine_tune_embeddings'
```

**Solution**: Install dependencies and run from project root

```bash
# Make sure you're in the right directory
pwd  # Should show path ending with fine-tune-embeddings

# Install dependencies
pip install -r requirements.txt

# Run tests with correct path
python -m pytest --cov=src/fine_tune_embeddings
```

**Problem**: Tests fail due to missing dependencies

```bash
ModuleNotFoundError: No module named 'pytest'
```

**Solution**: Install test dependencies

```bash
# Install pytest and related packages
pip install pytest pytest-cov pytest-mock

# Or install all dev dependencies (if package installation works)
pip install -e ".[dev]"
```
