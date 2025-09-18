"""
Test suite for the CLI functionality.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from fine_tune_embeddings.main import cli


class TestCLI(unittest.TestCase):
    """Test cases for CLI functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.runner = CliRunner()
    
    def test_cli_help(self):
        """Test CLI help command."""
        result = self.runner.invoke(cli, ['--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Fine-tune Text Embeddings CLI', result.output)
    
    def test_generate_queries_help(self):
        """Test generate-queries command help."""
        result = self.runner.invoke(cli, ['generate-queries', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Generate synthetic queries', result.output)
    
    def test_create_training_help(self):
        """Test create-training command help."""
        result = self.runner.invoke(cli, ['create-training', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Create training data', result.output)
    
    def test_fine_tune_help(self):
        """Test fine-tune command help."""
        result = self.runner.invoke(cli, ['fine-tune', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Fine-tune the embedding model', result.output)
    
    def test_evaluate_help(self):
        """Test evaluate command help."""
        result = self.runner.invoke(cli, ['evaluate', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Evaluate model performance', result.output)
    
    def test_full_pipeline_help(self):
        """Test full-pipeline command help."""
        result = self.runner.invoke(cli, ['full-pipeline', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Run the complete fine-tuning pipeline', result.output)
    
    @patch('fine_tune_embeddings.main.DataProcessor')
    @patch('fine_tune_embeddings.main.SyntheticQueryGenerator')
    def test_generate_queries_command(self, mock_generator_class, mock_processor_class):
        """Test the generate-queries command."""
        # Create temporary input file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("id,description\n")
            f.write("1,Python developer needed\n")
            f.write("2,ML engineer required\n")
            input_file = f.name
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            output_file = f.name
        
        try:
            # Mock the processor
            mock_processor = Mock()
            mock_processor.clean_job_description.side_effect = lambda x: x.lower()
            mock_processor_class.return_value = mock_processor
            
            # Mock the generator
            mock_generator = Mock()
            mock_generator.generate_query.side_effect = ['python job', 'ml job']
            mock_generator_class.return_value = mock_generator
            
            # Run the command
            result = self.runner.invoke(cli, [
                'generate-queries',
                '--input-file', input_file,
                '--output-file', output_file,
                '--api-key', 'test_key',
                '--max-rows', '2'
            ])
            
            # Print result output for debugging if test fails
            if result.exit_code != 0:
                print(f"Command output: {result.output}")
                print(f"Exception: {result.exception}")
            
            # Check that the command succeeded
            self.assertEqual(result.exit_code, 0)
            
            # Verify mocks were called correctly
            mock_processor_class.assert_called_once()
            mock_generator_class.assert_called_once_with(api_key='test_key', model='gpt-4o-mini')
            
            # Verify generate_query was called for each description
            self.assertEqual(mock_generator.generate_query.call_count, 2)
            
        finally:
            # Clean up temporary files
            os.unlink(input_file)
            os.unlink(output_file)
    
    def test_create_training_command(self):
        """Test the create-training command."""
        # Create temporary input file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("synthetic_query,cleaned_description\n")
            f.write("python job,python developer needed\n")
            f.write("ml job,ml engineer required\n")
            input_file = f.name
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            output_file = f.name
        
        try:
            # Run the command
            result = self.runner.invoke(cli, [
                'create-training',
                '--input-file', input_file,
                '--output-file', output_file,
                '--num-negatives', '1'
            ])
            
            # Check that the command succeeded
            self.assertEqual(result.exit_code, 0)
            
            # Verify output file was created and contains data
            self.assertTrue(os.path.exists(output_file))
            with open(output_file, 'r') as f:
                training_data = json.load(f)
            
            # Should have positive and negative examples
            self.assertGreater(len(training_data), 2)
            
        finally:
            # Clean up temporary files
            os.unlink(input_file)
            os.unlink(output_file)
    
    @patch('fine_tune_embeddings.main.EmbeddingFineTuner')
    def test_fine_tune_command(self, mock_fine_tuner_class):
        """Test the fine-tune command."""
        # Create temporary training data file
        training_data = [
            {'text1': 'query1', 'text2': 'desc1', 'label': 1.0},
            {'text1': 'query2', 'text2': 'desc2', 'label': 1.0},
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(training_data, f)
            training_file = f.name
        
        try:
            # Mock the fine-tuner
            mock_fine_tuner = Mock()
            mock_fine_tuner_class.return_value = mock_fine_tuner
            
            # Run the command
            with tempfile.TemporaryDirectory() as output_dir:
                result = self.runner.invoke(cli, [
                    'fine-tune',
                    '--training-file', training_file,
                    '--output-dir', output_dir,
                    '--epochs', '1',
                    '--batch-size', '2'
                ])
                
                # Check that the command succeeded
                self.assertEqual(result.exit_code, 0)
                
                # Verify fine-tuner was called
                mock_fine_tuner.fine_tune.assert_called_once()
                
        finally:
            # Clean up temporary files
            os.unlink(training_file)
    
    @patch('fine_tune_embeddings.main.ModelEvaluator')
    def test_evaluate_command(self, mock_evaluator_class):
        """Test the evaluate command."""
        # Create temporary test data file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("synthetic_query,cleaned_description\n")
            f.write("python job,python developer needed\n")
            f.write("ml job,ml engineer required\n")
            test_file = f.name
        
        try:
            # Mock the evaluator instance and its methods
            mock_evaluator = Mock()
            mock_metrics = {'precision@5': 0.8, 'recall@5': 0.8, 'accuracy@5': 0.8}
            mock_evaluator.evaluate_retrieval.return_value = mock_metrics
            mock_evaluator_class.return_value = mock_evaluator
            
            # Run the command
            with tempfile.TemporaryDirectory() as temp_dir:
                output_file = os.path.join(temp_dir, 'results.json')
                result = self.runner.invoke(cli, [
                    'evaluate',
                    '--model-path', 'test_model',
                    '--test-file', test_file,
                    '--output-file', output_file,
                    '--k', '5'
                ])
                
                # Print result output for debugging if test fails
                if result.exit_code != 0:
                    print(f"Command output: {result.output}")
                    print(f"Exception: {result.exception}")
                    if result.exception:
                        import traceback
                        traceback.print_exception(type(result.exception), result.exception, result.exception.__traceback__)
                
                # Check that the command succeeded
                self.assertEqual(result.exit_code, 0)
                
                # Verify evaluator was called correctly
                mock_evaluator_class.assert_called_once_with('test_model')
                mock_evaluator.evaluate_retrieval.assert_called_once()
                
                # Verify output file was created and contains expected data
                self.assertTrue(os.path.exists(output_file))
                with open(output_file, 'r') as f:
                    results = json.load(f)
                    self.assertEqual(results, mock_metrics)
                
        finally:
            # Clean up temporary files
            os.unlink(test_file)
    
    def test_missing_required_arguments(self):
        """Test error handling for missing required arguments."""
        # Test generate-queries without required arguments
        result = self.runner.invoke(cli, ['generate-queries'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('Missing option', result.output)
        
        # Test create-training without required arguments
        result = self.runner.invoke(cli, ['create-training'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('Missing option', result.output)
        
        # Test fine-tune without required arguments
        result = self.runner.invoke(cli, ['fine-tune'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('Missing option', result.output)
        
        # Test evaluate without required arguments
        result = self.runner.invoke(cli, ['evaluate'])
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn('Missing option', result.output)


if __name__ == '__main__':
    unittest.main()

