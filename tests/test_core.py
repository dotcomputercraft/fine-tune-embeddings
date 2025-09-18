
"""
Test suite for the core fine-tuning functionality.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

# Try to import heavy dependencies, skip tests if not available
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    np = None
    NUMPY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False

try:
    import pytest
    PYTEST_AVAILABLE = True
except ImportError:
    pytest = None
    PYTEST_AVAILABLE = False

try:
    from sentence_transformers import InputExample
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    InputExample = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from fine_tune_embeddings.core import (
    DataProcessor,
    SyntheticQueryGenerator,
    EmbeddingFineTuner,
    ModelEvaluator,
)


class TestDataProcessor(unittest.TestCase):
    """Test cases for DataProcessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = DataProcessor()
    
    def test_remove_irrelevant_sections(self):
        """Test removal of irrelevant sections from job descriptions."""
        description = """
        About the Company: We are a great company.
        Responsibilities: You will do many things.
        Qualifications: You need Python skills.
        Perks & Benefits: Great benefits package.
        """
        
        cleaned = self.processor.remove_irrelevant_sections(description)
        
        # Should remove About the Company, Responsibilities, and Perks & Benefits
        self.assertNotIn("About the Company", cleaned)
        self.assertNotIn("Responsibilities", cleaned)
        self.assertNotIn("Perks & Benefits", cleaned)
        self.assertIn("Qualifications", cleaned)
    
    def test_extract_qualifications_from_html(self):
        """Test extraction of qualifications section."""
        description = """
        Some intro text.
        Qualifications: Python, Machine Learning, 5+ years experience.
        Other text.
        """
        
        result = self.processor.extract_qualifications_from_html(description)
        
        self.assertIn("Qualifications", result)
        self.assertIn("Python", result)
        self.assertIn("Machine Learning", result)
    
    def test_remove_eoe_notes(self):
        """Test removal of EOE notes."""
        description = """
        Job requirements here.
        We are an equal opportunity employer.
        EOE/M/F/D/V
        """
        
        cleaned = self.processor.remove_eoe_notes(description)
        
        self.assertNotIn("equal opportunity employer", cleaned)
        self.assertNotIn("EOE", cleaned)
        self.assertIn("Job requirements", cleaned)
    
    def test_clean_job_description(self):
        """Test the complete cleaning pipeline."""
        description = """
        About the Company: We are awesome.
        Responsibilities: Do stuff.
        Qualifications: Python, ML experience required.
        We are an equal opportunity employer.
        """
        
        cleaned = self.processor.clean_job_description(description)
        
        # Should only contain qualifications
        self.assertIn("Qualifications", cleaned)
        self.assertIn("Python", cleaned)
        self.assertNotIn("About the Company", cleaned)
        self.assertNotIn("equal opportunity employer", cleaned)
    
    def test_load_job_data(self):
        """Test loading job data from CSV."""
        # Create temporary CSV file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("id,title,description\n")
            f.write("1,Data Scientist,Python ML experience required\n")
            f.write("2,Engineer,Java development skills needed\n")
            temp_file = f.name
        
        try:
            df = self.processor.load_job_data(temp_file)
            
            self.assertEqual(len(df), 2)
            self.assertIn('description', df.columns)
            self.assertIn('Python', df.iloc[0]['description'])
        finally:
            os.unlink(temp_file)


class TestSyntheticQueryGenerator(unittest.TestCase):
    """Test cases for SyntheticQueryGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = SyntheticQueryGenerator(api_key="test_key")
    
    @patch('fine_tune_embeddings.core.OpenAI')
    def test_generate_query(self, mock_openai):
        """Test synthetic query generation."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Python data scientist remote"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        # Create new generator to use mocked client
        generator = SyntheticQueryGenerator(api_key="test_key")
        
        job_description = "We need a Python developer with ML experience."
        query = generator.generate_query(job_description)
        
        self.assertEqual(query, "Python data scientist remote")
        mock_client.chat.completions.create.assert_called_once()
    
    @patch('fine_tune_embeddings.core.OpenAI')
    def test_generate_queries_batch(self, mock_openai):
        """Test batch query generation."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test query"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        generator = SyntheticQueryGenerator(api_key="test_key")
        
        descriptions = ["Job 1", "Job 2", "Job 3"]
        queries = generator.generate_queries_batch(descriptions, batch_size=2)
        
        self.assertEqual(len(queries), 3)
        self.assertEqual(queries[0], "Test query")


class TestEmbeddingFineTuner(unittest.TestCase):
    """Test cases for EmbeddingFineTuner class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.fine_tuner = EmbeddingFineTuner(model_name="all-MiniLM-L6-v2")
    
    def test_prepare_training_data(self):
        """Test preparation of training data."""
        queries = ["Python developer", "ML engineer"]
        descriptions = ["Python skills required", "Machine learning experience"]
        
        examples = self.fine_tuner.prepare_training_data(queries, descriptions)
        
        self.assertEqual(len(examples), 2)
        self.assertIsInstance(examples[0], InputExample)
        self.assertEqual(examples[0].label, 1.0)
        self.assertEqual(examples[0].texts[0], "Python developer")
    
    def test_prepare_training_data_length_mismatch(self):
        """Test error handling for mismatched lengths."""
        queries = ["Python developer"]
        descriptions = ["Python skills", "ML skills"]
        
        with self.assertRaises(ValueError):
            self.fine_tuner.prepare_training_data(queries, descriptions)
    
    def test_create_negative_examples(self):
        """Test creation of negative training examples."""
        queries = ["Python developer", "ML engineer"]
        descriptions = ["Python skills required", "Machine learning experience"]
        
        negative_examples = self.fine_tuner.create_negative_examples(
            queries, descriptions, num_negatives=1
        )
        
        self.assertEqual(len(negative_examples), 2)
        self.assertIsInstance(negative_examples[0], InputExample)
        self.assertEqual(negative_examples[0].label, 0.0)
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_load_model(self, mock_sentence_transformer):
        """Test model loading."""
        mock_model = Mock()
        mock_sentence_transformer.return_value = mock_model
        
        self.fine_tuner.load_model()
        
        self.assertEqual(self.fine_tuner.model, mock_model)
        mock_sentence_transformer.assert_called_once_with(
            "all-MiniLM-L6-v2", device=self.fine_tuner.device
        )
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_fine_tune(self, mock_sentence_transformer):
        """Test the fine-tuning process."""
        # Mock the model
        mock_model = Mock()
        mock_sentence_transformer.return_value = mock_model
        
        # Create sample training examples
        train_examples = [
            InputExample(texts=["query1", "desc1"], label=1.0),
            InputExample(texts=["query2", "desc2"], label=1.0),
        ]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            self.fine_tuner.fine_tune(
                train_examples=train_examples,
                output_path=temp_dir,
                epochs=1,
                batch_size=2
            )
            
            # Verify model.fit was called
            mock_model.fit.assert_called_once()


class TestModelEvaluator(unittest.TestCase):
    """Test cases for ModelEvaluator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = ModelEvaluator(model_path="test_model")
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_load_model(self, mock_sentence_transformer):
        """Test model loading for evaluation."""
        mock_model = Mock()
        mock_sentence_transformer.return_value = mock_model
        
        self.evaluator.load_model()
        
        self.assertEqual(self.evaluator.model, mock_model)
        mock_sentence_transformer.assert_called_once_with("test_model")
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_encode_texts(self, mock_sentence_transformer):
        """Test text encoding."""
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2], [0.3, 0.4]])
        mock_sentence_transformer.return_value = mock_model
        
        texts = ["text1", "text2"]
        embeddings = self.evaluator.encode_texts(texts)
        
        self.assertEqual(embeddings.shape, (2, 2))
        mock_model.encode.assert_called_once_with(texts, show_progress_bar=True)
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_compute_similarity_scores(self, mock_sentence_transformer):
        """Test similarity score computation."""
        mock_model = Mock()
        # Mock embeddings for queries and descriptions
        mock_model.encode.side_effect = [
            np.array([[1.0, 0.0], [0.0, 1.0]]),  # Query embeddings
            np.array([[1.0, 0.0], [0.0, 1.0]])   # Description embeddings
        ]
        mock_sentence_transformer.return_value = mock_model
        
        queries = ["query1", "query2"]
        descriptions = ["desc1", "desc2"]
        
        similarity_matrix = self.evaluator.compute_similarity_scores(queries, descriptions)
        
        self.assertEqual(similarity_matrix.shape, (2, 2))
        # Perfect match should have similarity 1.0
        self.assertAlmostEqual(similarity_matrix[0, 0], 1.0, places=5)
    
    @patch('fine_tune_embeddings.core.SentenceTransformer')
    def test_evaluate_retrieval(self, mock_sentence_transformer):
        """Test retrieval evaluation metrics."""
        mock_model = Mock()
        # Create similarity matrix where each query matches its corresponding description
        similarity_matrix = np.array([
            [1.0, 0.5],  # Query 0 most similar to description 0
            [0.3, 0.9]   # Query 1 most similar to description 1
        ])
        
        # Mock the compute_similarity_scores method
        with patch.object(self.evaluator, 'compute_similarity_scores', 
                         return_value=similarity_matrix):
            
            queries = ["query1", "query2"]
            descriptions = ["desc1", "desc2"]
            ground_truth_indices = [0, 1]  # Each query matches its index
            
            metrics = self.evaluator.evaluate_retrieval(
                queries, descriptions, ground_truth_indices, k=1
            )
            
            # Both queries should find their correct match in top-1
            self.assertEqual(metrics['precision@1'], 1.0)
            self.assertEqual(metrics['recall@1'], 1.0)
            self.assertEqual(metrics['accuracy@1'], 1.0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def test_end_to_end_pipeline(self):
        """Test the complete pipeline with mock data."""
        # Create sample data
        sample_data = {
            'id': [1, 2],
            'title': ['Data Scientist', 'ML Engineer'],
            'description': [
                'Python and machine learning experience required',
                'Deep learning and PyTorch skills needed'
            ]
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Save sample data
            csv_file = Path(temp_dir) / "jobs.csv"
            df = pd.DataFrame(sample_data)
            df.to_csv(csv_file, index=False)
            
            # Test data processing
            processor = DataProcessor()
            loaded_df = processor.load_job_data(csv_file)
            
            self.assertEqual(len(loaded_df), 2)
            self.assertIn('description', loaded_df.columns)
            
            # Test data cleaning
            cleaned_descriptions = loaded_df['description'].apply(
                processor.clean_job_description
            )
            
            self.assertEqual(len(cleaned_descriptions), 2)
            
            # Test training data preparation (without actual fine-tuning)
            fine_tuner = EmbeddingFineTuner()
            
            # Mock queries for testing
            mock_queries = ["Python ML job", "PyTorch deep learning"]
            
            training_examples = fine_tuner.prepare_training_data(
                mock_queries, cleaned_descriptions.tolist()
            )
            
            self.assertEqual(len(training_examples), 2)
            self.assertIsInstance(training_examples[0], InputExample)


if __name__ == '__main__':
    unittest.main()

