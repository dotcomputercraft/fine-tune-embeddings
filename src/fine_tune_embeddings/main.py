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

import click

# Try to import pandas, fall back to None if not available
try:
    import pandas as pd
except ImportError:
    pd = None

# Handle both relative and absolute imports
try:
    from .core import (
        DataProcessor,
        SyntheticQueryGenerator,
        EmbeddingFineTuner,
        ModelEvaluator
    )
except ImportError:
    # Fallback for direct execution
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from fine_tune_embeddings.core import (
        DataProcessor,
        SyntheticQueryGenerator,
        EmbeddingFineTuner,
        ModelEvaluator
    )

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version='1.0.0')
def cli():
    """Fine-tune Text Embeddings CLI."""
    pass


@cli.command()
@click.option('--input-file', '-i', required=True,
              help='Input CSV file containing job descriptions')
@click.option('--output-file', '-o', required=True,
              help='Output CSV file for generated queries')
@click.option('--description-column', default='description',
              help='Column name containing job descriptions')
@click.option('--api-key', required=True,
              help='OpenAI API key for query generation')
@click.option('--model', default='gpt-4o-mini',
              help='OpenAI model to use for query generation')
@click.option('--max-rows', type=int,
              help='Maximum number of rows to process')
@click.pass_context
def generate_queries(ctx, input_file, output_file, description_column, 
                    api_key, model, max_rows):
    """Generate synthetic queries from job descriptions."""
    logger.info("Starting query generation...")
    
    if pd is None:
        logger.error("pandas is required but not installed. Please install it with: pip install pandas")
        sys.exit(1)
    
    try:
        # Load data
        df = pd.read_csv(input_file)
        logger.info(f"Loaded {len(df)} job descriptions from {input_file}")
        
        # Limit rows if specified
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
@click.option('--queries-file', '-q', required=True,
              help='CSV file containing synthetic queries')
@click.option('--output-file', '-o', required=True,
              help='Output JSON file for training data')
@click.option('--query-column', default='synthetic_query',
              help='Column name containing synthetic queries')
@click.option('--description-column', default='cleaned_description',
              help='Column name containing job descriptions')
@click.pass_context
def create_training(ctx, queries_file, output_file, query_column, description_column):
    """Create training data from queries and descriptions."""
    logger.info("Creating training data...")
    
    if pd is None:
        logger.error("pandas is required but not installed. Please install it with: pip install pandas")
        sys.exit(1)
    
    try:
        # Load queries and descriptions
        df = pd.read_csv(queries_file)
        
        # Create training pairs
        training_data = []
        for _, row in df.iterrows():
            training_data.append({
                'query': row[query_column],
                'positive': row[description_column],
                'negative': ''  # Will be populated during training
            })
        
        # Save training data
        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Created {len(training_data)} training pairs and saved to {output_file}")
        
    except Exception as e:
        logger.error(f"Error in training data creation: {e}")
        sys.exit(1)


@cli.command()
@click.option('--training-file', '-t', required=True,
              help='JSON file containing training data')
@click.option('--output-dir', '-o', required=True,
              help='Output directory for fine-tuned model')
@click.option('--model-name', default='all-MiniLM-L6-v2',
              help='Base model name to fine-tune')
@click.option('--epochs', default=3, type=int,
              help='Number of training epochs')
@click.option('--batch-size', default=16, type=int,
              help='Training batch size')
@click.option('--learning-rate', default=2e-5, type=float,
              help='Learning rate for training')
@click.pass_context
def fine_tune(ctx, training_file, output_dir, model_name, epochs, batch_size, learning_rate):
    """Fine-tune the embedding model."""
    logger.info("Starting model fine-tuning...")
    
    try:
        # Load training data
        with open(training_file, 'r') as f:
            training_data = json.load(f)
        
        # Initialize fine-tuner
        fine_tuner = EmbeddingFineTuner(
            model_name=model_name
        )
        
        # Prepare training examples from the training data
        queries = [item['query'] for item in training_data]
        descriptions = [item['positive'] for item in training_data]
        train_examples = fine_tuner.prepare_training_data(queries, descriptions)
        
        # Fine-tune model
        fine_tuner.fine_tune(
            train_examples=train_examples,
            output_path=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate
        )
        
        logger.info(f"Fine-tuning completed. Model saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error in fine-tuning: {e}")
        sys.exit(1)


@cli.command()
@click.option('--model-path', '-m', required=True,
              help='Path to the fine-tuned model')
@click.option('--test-file', '-t', required=True,
              help='CSV file containing test queries and descriptions')
@click.option('--baseline-model',
              help='Path to baseline model for comparison')
@click.option('--query-column', default='synthetic_query',
              help='Column name containing test queries')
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
    
    if pd is None:
        logger.error("pandas is required but not installed. Please install it with: pip install pandas")
        sys.exit(1)
    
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
              help='Base model name to fine-tune')
@click.option('--description-column', default='description',
              help='Column name containing job descriptions')
@click.option('--api-key', required=True,
              help='OpenAI API key for query generation')
@click.option('--model', default='gpt-4o-mini',
              help='OpenAI model to use for query generation')
@click.option('--max-rows', type=int,
              help='Maximum number of rows to process')
@click.option('--epochs', default=3, type=int,
              help='Number of training epochs')
@click.option('--batch-size', default=16, type=int,
              help='Training batch size')
@click.option('--learning-rate', default=2e-5, type=float,
              help='Learning rate for training')
@click.pass_context
def full_pipeline(ctx, input_file, output_dir, model_name, description_column,
                 api_key, model, max_rows, epochs, batch_size, learning_rate):
    """Run the complete fine-tuning pipeline."""
    logger.info("Starting full pipeline...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Define intermediate file paths
    queries_file = os.path.join(output_dir, 'synthetic_queries.csv')
    training_file = os.path.join(output_dir, 'training_data.json')
    model_dir = os.path.join(output_dir, 'fine_tuned_model')
    results_file = os.path.join(output_dir, 'evaluation_results.json')
    
    try:
        # Step 1: Generate queries
        logger.info("Step 1: Generating synthetic queries...")
        ctx.invoke(generate_queries,
                  input_file=input_file,
                  output_file=queries_file,
                  description_column=description_column,
                  api_key=api_key,
                  model=model,
                  max_rows=max_rows)
        
        # Step 2: Create training data
        logger.info("Step 2: Creating training data...")
        ctx.invoke(create_training,
                  queries_file=queries_file,
                  output_file=training_file)
        
        # Step 3: Fine-tune model
        logger.info("Step 3: Fine-tuning model...")
        ctx.invoke(fine_tune,
                  training_file=training_file,
                  output_dir=model_dir,
                  model_name=model_name,
                  epochs=epochs,
                  batch_size=batch_size,
                  learning_rate=learning_rate)
        
        # Step 4: Evaluate model
        logger.info("Step 4: Evaluating model...")
        ctx.invoke(evaluate,
                  model_path=model_dir,
                  test_file=queries_file,
                  output_file=results_file)
        
        logger.info(f"Pipeline completed successfully! Results saved in {output_dir}")
        
    except Exception as e:
        logger.error(f"Error in pipeline: {e}")
        sys.exit(1)


if __name__ == '__main__':
    cli()

