"""
Tests for the main CLI module.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from click.testing import CliRunner

from fine_tune_embeddings.main import cli


class TestCLI(unittest.TestCase):
    """Test cases for CLI commands."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.runner = CliRunner()
    
    def test_cli_help(self):
        """Test the main CLI help command."""
        result = self.runner.invoke(cli, ['--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Fine-tune Text Embeddings CLI', result.output)
    
    def test_generate_queries_help(self):
        """Test the generate-queries help command."""
        result = self.runner.invoke(cli, ['generate-queries', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Generate synthetic queries', result.output)
    
    def test_create_training_help(self):
        """Test the create-training help command."""
        result = self.runner.invoke(cli, ['create-training', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Create training data', result.output)
    
    def test_fine_tune_help(self):
        """Test the fine-tune help command."""
        result = self.runner.invoke(cli, ['fine-tune', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Fine-tune the embedding model', result.output)
    
    def test_evaluate_help(self):
        """Test the evaluate help command."""
        result = self.runner.invoke(cli, ['evaluate', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Evaluate model performance', result.output)
    
    def test_full_pipeline_help(self):
        """Test the full-pipeline help command."""
        result = self.runner.invoke(cli, ['full-pipeline', '--help'])
        self.assertEqual(result.exit_code, 0)
        self.assertIn('Run the complete fine-tuning pipeline', result.output)
    
    @patch('fine_tune_embeddings.main.DataProcessor')
    @patch('fine_tune_embeddings.main.SyntheticQueryGenerator')
    @patch('fine_tune_embeddings.main.pd')
    def test_generate_queries_command(self, mock_pd, mock_generator_class, mock_processor_class):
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
            # Mock pandas DataFrame
            mock_df = Mock()
            mock_df.__len__ = Mock(return_value=2)
            mock_df.head.return_value = mock_df
            mock_df.copy.return_value = mock_df
            
            # Mock column access and apply method
            mock_column = Mock()
            mock_column.apply = Mock(return_value=['cleaned desc 1', 'cleaned desc 2'])
            mock_df.__getitem__ = Mock(return_value=mock_column)
            
            # Mock loc for item assignment
            mock_loc = Mock()
            mock_loc.__setitem__ = Mock()  # Allow item assignment
            mock_df.loc = mock_loc
            
            # Mock to_csv method
            mock_df.to_csv = Mock()
            
            # Make the cleaned_description column iterable for the loop
            mock_df.__getitem__.return_value.__iter__ = Mock(return_value=iter(['cleaned desc 1', 'cleaned desc 2']))
            
            mock_pd.read_csv.return_value = mock_df
            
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
    
    @patch('fine_tune_embeddings.main.pd')
    def test_create_training_command(self, mock_pd):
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
            # Mock pandas DataFrame
            mock_df = Mock()
            mock_df.iterrows.return_value = [
                (0, {'synthetic_query': 'python job', 'cleaned_description': 'python developer needed'}),
                (1, {'synthetic_query': 'ml job', 'cleaned_description': 'ml engineer required'})
            ]
            mock_pd.read_csv.return_value = mock_df
            
            # Run the command
            result = self.runner.invoke(cli, [
                'create-training',
                '--queries-file', input_file,
                '--output-file', output_file
            ])
            
            # Print result output for debugging if test fails
            if result.exit_code != 0:
                print(f"Command output: {result.output}")
                print(f"Exception: {result.exception}")
            
            # Check that the command succeeded
            self.assertEqual(result.exit_code, 0)
            
            # Verify output file was created and contains expected data
            self.assertTrue(os.path.exists(output_file))
            with open(output_file, 'r') as f:
                training_data = json.load(f)
                self.assertEqual(len(training_data), 2)
                self.assertEqual(training_data[0]['query'], 'python job')
                self.assertEqual(training_data[0]['positive'], 'python developer needed')
                
        finally:
            # Clean up temporary files
            os.unlink(input_file)
            os.unlink(output_file)
    
    @patch('fine_tune_embeddings.main.EmbeddingFineTuner')
    def test_fine_tune_command(self, mock_fine_tuner_class):
        """Test the fine-tune command."""
        # Create temporary training data file
        training_data = [
            {'query': 'python job', 'positive': 'python developer needed', 'negative': ''},
            {'query': 'ml job', 'positive': 'ml engineer required', 'negative': ''}
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(training_data, f)
            training_file = f.name
        
        try:
            # Mock the fine-tuner
            mock_fine_tuner = Mock()
            mock_fine_tuner_class.return_value = mock_fine_tuner
            
            # Run the command
            with tempfile.TemporaryDirectory() as temp_dir:
                result = self.runner.invoke(cli, [
                    'fine-tune',
                    '--training-file', training_file,
                    '--output-dir', temp_dir,
                    '--epochs', '1'
                ])
                
                # Check that the command succeeded
                self.assertEqual(result.exit_code, 0)
                
                # Verify fine-tuner was called correctly
                mock_fine_tuner_class.assert_called_once()
                mock_fine_tuner.fine_tune.assert_called_once()
                
        finally:
            # Clean up temporary files
            os.unlink(training_file)
    
    @patch('fine_tune_embeddings.main.ModelEvaluator')
    @patch('fine_tune_embeddings.main.pd')
    def test_evaluate_command(self, mock_pd, mock_evaluator_class):
        """Test the evaluate command."""
        # Create temporary test data file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("synthetic_query,cleaned_description\n")
            f.write("python job,python developer needed\n")
            f.write("ml job,ml engineer required\n")
            test_file = f.name
        
        try:
            # Mock pandas DataFrame
            mock_df = Mock()
            mock_queries = Mock()
            mock_queries.dropna.return_value.tolist.return_value = ['python job', 'ml job']
            mock_descriptions = Mock()
            mock_descriptions.dropna.return_value.tolist.return_value = ['python developer needed', 'ml engineer required']
            
            mock_df.__getitem__ = Mock(side_effect=lambda col: mock_queries if col == 'synthetic_query' else mock_descriptions)
            mock_pd.read_csv.return_value = mock_df
            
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
        """Test that missing required arguments are handled properly."""
        # Test generate-queries without required arguments
        result = self.runner.invoke(cli, ['generate-queries'])
        self.assertNotEqual(result.exit_code, 0)
        
        # Test create-training without required arguments
        result = self.runner.invoke(cli, ['create-training'])
        self.assertNotEqual(result.exit_code, 0)
        
        # Test fine-tune without required arguments
        result = self.runner.invoke(cli, ['fine-tune'])
        self.assertNotEqual(result.exit_code, 0)
        
        # Test evaluate without required arguments
        result = self.runner.invoke(cli, ['evaluate'])
        self.assertNotEqual(result.exit_code, 0)


if __name__ == '__main__':
    unittest.main()

