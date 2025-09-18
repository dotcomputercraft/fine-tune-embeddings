
#!/usr/bin/env python3
"""
Fine-tune Text Embeddings CLI

A command-line interface for fine-tuning text embeddings for domain-specific tasks.
Based on the methodology from Shaw Talebi's work on fine-tuning embeddings for job search.

Usage:
    python -m fine_tune_embeddings.main [COMMAND] [OPTIONS]

Commands:
    generate-queries    Generate synthetic queries from job descriptions
    create-training     Create training data from queries and descriptions
    fine-tune          Fine-tune the embedding model
    evaluate           Evaluate model performance
    full-pipeline      Run the complete fine-tuning pipeline
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import click
import pandas as pd
import yaml

# Handle both direct execution and module execution
try:
    from .core import (
        DataProcessor,
        SyntheticQueryGenerator,
        EmbeddingFineTuner,
        ModelEvaluator,
    )
except ImportError:
    # If relative import fails, try absolute import
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from core import (
        DataProcessor,
        SyntheticQueryGenerator,
        EmbeddingFineTuner,
        ModelEvaluator,
    )

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return {}


@click.group()
@click.option('--config', '-c', default='config.yaml', 
              help='Path to configuration file')
@click.option('--verbose', '-v', is_flag=True, 
              help='Enable verbose logging')
@click.pass_context
def cli(ctx, config, verbose):
    """Fine-tune Text Embeddings CLI"""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    ctx.ensure_object(dict)
    if os.path.exists(config):
        ctx.obj['config'] = load_config(config)
    else:
        ctx.obj['config'] = {}
        logger.warning(f"Config file {config} not found, using defaults")


@cli.command()
@click.option('--input-file', '-i', required=True,
              help='Input CSV file containing job descriptions')
@click.option('--output-file', '-o', required=True,
              help='Output CSV file for generated queries')
@click.option('--description-column', default='description',
              help='Column name containing job descriptions')
@click.option('--api-key', envvar='OPENAI_API_KEY',
              help='OpenAI API key (can also be set via OPENAI_API_KEY env var)')
@click.option('--model', default='gpt-4o-mini',
              help='OpenAI model to use for query generation')
@click.option('--batch-size', default=10, type=int,
              help='Batch size for processing')
@click.option('--max-rows', type=int,
              help='Maximum number of rows to process (for testing)')
@click.pass_context
def generate_queries(ctx, input_file, output_file, description_column, 
                    api_key, model, batch_size, max_rows):
    """Generate synthetic queries from job descriptions."""
    logger.info("Starting synthetic query generation...")
    
    try:
        # Load data
        processor = DataProcessor()
        df = processor.load_job_data(input_file)
        
        if max_rows:
            df = df.head(max_rows)
            logger.info(f"Processing first {max_rows} rows")
        
        # Clean job descriptions
        processor = DataProcessor()
        df_copy = df.copy()  # Create a copy to avoid SettingWithCopyWarning
        df_copy.loc[:, 'cleaned_description'] = df_copy[description_column].apply(
            processor.clean_job_description
        )
        
        # Generate synthetic queries
        generator = SyntheticQueryGenerator(api_key=api_key, model=model)
        
        logger.info(f"Generating synthetic queries for {len(df_copy)} job descriptions...")
        queries = []
        for desc in df_copy['cleaned_description']:
            query = generator.generate_query(desc)
            queries.append(query)
        
        df_copy.loc[:, 'synthetic_query'] = queries
        
        # Save results
        df_copy.to_csv(output_file, index=False)
        
        logger.info(f"Generated {len(queries)} queries and saved to {output_file}")
        
    except Exception as e:
        logger.error(f"Error in query generation: {e}")
        sys.exit(1)


@cli.command()
@click.option('--input-file', '-i', required=True,
              help='Input CSV file with queries and descriptions')
@click.option('--output-file', '-o', required=True,
              help='Output file for training data (JSON)')
@click.option('--query-column', default='synthetic_query',
              help='Column name containing queries')
@click.option('--description-column', default='cleaned_description',
              help='Column name containing job descriptions')
@click.option('--num-negatives', default=1, type=int,
              help='Number of negative examples per positive example')
@click.pass_context
def create_training(ctx, input_file, output_file, query_column, 
                   description_column, num_negatives):
    """Create training data from queries and descriptions."""
    logger.info("Creating training data...")
    
    try:
        # Load data
        df = pd.read_csv(input_file)
        
        # Extract queries and descriptions
        queries = df[query_column].dropna().tolist()
        descriptions = df[description_column].dropna().tolist()
        
        # Ensure equal length
        min_length = min(len(queries), len(descriptions))
        queries = queries[:min_length]
        descriptions = descriptions[:min_length]
        
        # Create training examples
        fine_tuner = EmbeddingFineTuner()
        
        # Positive examples
        positive_examples = fine_tuner.prepare_training_data(queries, descriptions)
        
        # Negative examples
        negative_examples = fine_tuner.create_negative_examples(
            queries, descriptions, num_negatives
        )
        
        # Combine all examples
        all_examples = positive_examples + negative_examples
        
        # Convert to serializable format
        training_data = []
        for example in all_examples:
            training_data.append({
                'text1': example.texts[0],
                'text2': example.texts[1],
                'label': example.label
            })
        
        # Save training data
        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Created {len(training_data)} training examples and saved to {output_file}")
        
    except Exception as e:
        logger.error(f"Error creating training data: {e}")
        sys.exit(1)


@cli.command()
@click.option('--training-file', '-t', required=True,
              help='Training data file (JSON)')
@click.option('--model-name', default='all-MiniLM-L6-v2',
              help='Pre-trained model name to fine-tune')
@click.option('--output-dir', '-o', required=True,
              help='Output directory for fine-tuned model')
@click.option('--epochs', default=3, type=int,
              help='Number of training epochs')
@click.option('--batch-size', default=16, type=int,
              help='Training batch size')
@click.option('--learning-rate', default=2e-5, type=float,
              help='Learning rate')
@click.option('--warmup-steps', default=100, type=int,
              help='Number of warmup steps')
@click.pass_context
def fine_tune(ctx, training_file, model_name, output_dir, epochs, 
              batch_size, learning_rate, warmup_steps):
    """Fine-tune the embedding model."""
    logger.info("Starting model fine-tuning...")
    
    try:
        # Load training data
        with open(training_file, 'r') as f:
            training_data = json.load(f)
        
        # Convert to InputExample format
        from sentence_transformers import InputExample
        train_examples = []
        for item in training_data:
            example = InputExample(
                texts=[item['text1'], item['text2']],
                label=float(item['label'])
            )
            train_examples.append(example)
        
        # Initialize fine-tuner
        fine_tuner = EmbeddingFineTuner(model_name=model_name)
        
        # Fine-tune the model
        fine_tuner.fine_tune(
            train_examples=train_examples,
            output_path=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps
        )
        
        logger.info(f"Fine-tuning completed. Model saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error in fine-tuning: {e}")
        sys.exit(1)


@cli.command()
@click.option('--model-path', '-m', required=True,
              help='Path to the fine-tuned model')
@click.option('--test-file', '-t', required=True,
              help='Test data file (CSV)')
@click.option('--baseline-model', default='all-MiniLM-L6-v2',
              help='Baseline model for comparison')
@click.option('--query-column', default='synthetic_query',
              help='Column name containing queries')
@click.option('--description-column', default='cleaned_description',
              help='Column name containing job descriptions')
@click.option('--output-file', '-o',
              help='Output file for evaluation results (JSON)')
@click.option('--k', default=5, type=int,
              help='Number of top results to consider for evaluation')
@click.pass_context
def evaluate(ctx, model_path, test_file, baseline_model, query_column,
             description_column, output_file, k):
    """Evaluate model performance."""
    logger.info("Starting model evaluation...")
    
    try:
        # Load test data
        df = pd.read_csv(test_file)
        queries = df[query_column].dropna().tolist()
        descriptions = df[description_column].dropna().tolist()
        
        # Create ground truth indices (assuming each query matches its corresponding description)
        ground_truth_indices = list(range(len(queries)))
        
        # Evaluate fine-tuned model
        evaluator = ModelEvaluator(model_path)
        
        if baseline_model:
            # Compare with baseline
            comparison = evaluator.compare_models(
                baseline_model_path=baseline_model,
                queries=queries,
                job_descriptions=descriptions,
                ground_truth_indices=ground_truth_indices
            )
            
            logger.info("Evaluation Results:")
            logger.info(f"Fine-tuned model: {comparison['fine_tuned']}")
            logger.info(f"Baseline model: {comparison['baseline']}")
            logger.info(f"Improvement: {comparison['improvement']}")
            
            if output_file:
                with open(output_file, 'w') as f:
                    json.dump(comparison, f, indent=2)
                logger.info(f"Results saved to {output_file}")
        else:
            # Evaluate only fine-tuned model
            metrics = evaluator.evaluate_retrieval(
                queries, descriptions, ground_truth_indices, k=k
            )
            
            logger.info(f"Evaluation Results: {metrics}")
            
            if output_file:
                with open(output_file, 'w') as f:
                    json.dump(metrics, f, indent=2)
                logger.info(f"Results saved to {output_file}")
        
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        sys.exit(1)


@cli.command()
@click.option('--input-file', '-i', required=True,
              help='Input CSV file containing job descriptions')
@click.option('--output-dir', '-o', required=True,
              help='Output directory for all generated files')
@click.option('--model-name', default='all-MiniLM-L6-v2',
              help='Pre-trained model name to fine-tune')
@click.option('--description-column', default='description',
              help='Column name containing job descriptions')
@click.option('--api-key', envvar='OPENAI_API_KEY',
              help='OpenAI API key')
@click.option('--epochs', default=3, type=int,
              help='Number of training epochs')
@click.option('--batch-size', default=16, type=int,
              help='Training batch size')
@click.option('--max-rows', type=int,
              help='Maximum number of rows to process (for testing)')
@click.pass_context
def full_pipeline(ctx, input_file, output_dir, model_name, description_column,
                 api_key, epochs, batch_size, max_rows):
    """Run the complete fine-tuning pipeline."""
    logger.info("Starting full fine-tuning pipeline...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        # Step 1: Generate queries
        queries_file = output_path / "queries.csv"
        ctx.invoke(generate_queries,
                  input_file=input_file,
                  output_file=str(queries_file),
                  description_column=description_column,
                  api_key=api_key,
                  max_rows=max_rows)
        
        # Step 2: Create training data
        training_file = output_path / "training_data.json"
        ctx.invoke(create_training,
                  input_file=str(queries_file),
                  output_file=str(training_file))
        
        # Step 3: Fine-tune model
        model_dir = output_path / "fine_tuned_model"
        ctx.invoke(fine_tune,
                  training_file=str(training_file),
                  model_name=model_name,
                  output_dir=str(model_dir),
                  epochs=epochs,
                  batch_size=batch_size)
        
        # Step 4: Evaluate model
        eval_file = output_path / "evaluation_results.json"
        ctx.invoke(evaluate,
                  model_path=str(model_dir),
                  test_file=str(queries_file),
                  output_file=str(eval_file))
        
        logger.info(f"Full pipeline completed! Results saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error in full pipeline: {e}")
        sys.exit(1)


if __name__ == '__main__':
    cli()

