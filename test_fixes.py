#!/usr/bin/env python3
"""
Simple test script to verify the test fixes work without heavy dependencies.
"""

import sys
import os
import tempfile
import json
from unittest.mock import Mock, patch, MagicMock
from click.testing import CliRunner

# Add src to path
sys.path.insert(0, 'src')

# Mock ALL heavy dependencies before importing
mock_modules = [
    'torch', 'sentence_transformers', 'transformers', 'datasets', 
    'sklearn', 'sklearn.metrics', 'sklearn.metrics.pairwise', 'tqdm',
    'openai', 'numpy', 'pandas'
]

for module in mock_modules:
    sys.modules[module] = Mock()

# Mock pandas specifically to handle DataFrame operations
mock_pandas = Mock()
mock_df = Mock()
mock_df.copy.return_value = mock_df
mock_df.__getitem__ = Mock(return_value=Mock())
mock_df.head.return_value = mock_df
mock_df.dropna.return_value = Mock()
mock_df.dropna.return_value.tolist.return_value = ['query1', 'query2']
mock_df.to_csv = Mock()
mock_pandas.read_csv.return_value = mock_df
mock_pandas.DataFrame = Mock(return_value=mock_df)
sys.modules['pandas'] = mock_pandas

# Now import our modules
from fine_tune_embeddings.main import cli

def test_evaluate_command_mock():
    """Test the evaluate command with proper mocking."""
    runner = CliRunner()
    
    # Create temporary test data file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        f.write("synthetic_query,cleaned_description\n")
        f.write("python job,python developer needed\n")
        f.write("ml job,ml engineer required\n")
        test_file = f.name
    
    try:
        with patch('fine_tune_embeddings.main.ModelEvaluator') as mock_evaluator_class:
            # Mock the evaluator instance and its methods
            mock_evaluator = Mock()
            mock_metrics = {'precision@5': 0.8, 'recall@5': 0.8, 'accuracy@5': 0.8}
            mock_evaluator.evaluate_retrieval.return_value = mock_metrics
            mock_evaluator_class.return_value = mock_evaluator
            
            # Run the command
            with tempfile.TemporaryDirectory() as temp_dir:
                output_file = os.path.join(temp_dir, 'results.json')
                result = runner.invoke(cli, [
                    'evaluate',
                    '--model-path', 'test_model',
                    '--test-file', test_file,
                    '--output-file', output_file,
                    '--k', '5'
                ])
                
                print(f"Exit code: {result.exit_code}")
                if result.exit_code != 0:
                    print(f"Output: {result.output}")
                    print(f"Exception: {result.exception}")
                
                # Check results
                if result.exit_code == 0:
                    print("✓ Evaluate command test PASSED")
                    return True
                else:
                    print("✗ Evaluate command test FAILED")
                    return False
                    
    finally:
        os.unlink(test_file)

def test_generate_queries_command_mock():
    """Test the generate-queries command with proper mocking."""
    runner = CliRunner()
    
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
        with patch('fine_tune_embeddings.main.DataProcessor') as mock_processor_class, \
             patch('fine_tune_embeddings.main.SyntheticQueryGenerator') as mock_generator_class:
            
            # Mock the processor
            mock_processor = Mock()
            mock_processor.clean_job_description.side_effect = lambda x: x.lower()
            mock_processor_class.return_value = mock_processor
            
            # Mock the generator
            mock_generator = Mock()
            mock_generator.generate_query.side_effect = ['python job', 'ml job']
            mock_generator_class.return_value = mock_generator
            
            # Run the command
            result = runner.invoke(cli, [
                'generate-queries',
                '--input-file', input_file,
                '--output-file', output_file,
                '--api-key', 'test_key',
                '--max-rows', '2'
            ])
            
            print(f"Exit code: {result.exit_code}")
            if result.exit_code != 0:
                print(f"Output: {result.output}")
                print(f"Exception: {result.exception}")
            
            # Check results
            if result.exit_code == 0:
                print("✓ Generate queries command test PASSED")
                return True
            else:
                print("✗ Generate queries command test FAILED")
                return False
                
    finally:
        os.unlink(input_file)
        os.unlink(output_file)

if __name__ == '__main__':
    print("Testing fixed commands...")
    
    test1_passed = test_evaluate_command_mock()
    test2_passed = test_generate_queries_command_mock()
    
    if test1_passed and test2_passed:
        print("\n🎉 All tests PASSED!")
        sys.exit(0)
    else:
        print("\n❌ Some tests FAILED!")
        sys.exit(1)
