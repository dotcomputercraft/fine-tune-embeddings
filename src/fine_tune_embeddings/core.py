
"""
Core module for fine-tuning text embeddings.

This module contains the main classes and functions for:
- Processing data and generating synthetic queries
- Fine-tuning embedding models
- Evaluating model performance
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Try to import heavy dependencies, fall back to None if not available
try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import torch
except ImportError:
    torch = None

try:
    from datasets import Dataset
except ImportError:
    Dataset = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
except ImportError:
    SentenceTransformer = None
    InputExample = None
    losses = None
    EmbeddingSimilarityEvaluator = None

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    cosine_similarity = None

try:
    from torch.utils.data import DataLoader
except ImportError:
    DataLoader = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    from transformers import AutoTokenizer, AutoModel
except ImportError:
    AutoTokenizer = None
    AutoModel = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Handles data processing tasks for job descriptions and text cleaning.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def remove_irrelevant_sections(self, description: str) -> str:
        """
        Removes irrelevant sections such as "About the Company," "Perks & Benefits,"
        and "Responsibilities" from a job description.
        
        Args:
            description (str): The job description as a string.
            
        Returns:
            str: The cleaned job description with irrelevant sections removed.
        """
        # Define regex patterns for sections to remove
        patterns = [
            r"(About the Company:|Our Mission:).*?(?=(Qualifications|Requirements|Skills|Experience|$))",
            r"(Perks & Benefits:|What We Offer:).*?(?=(Qualifications|Requirements|Skills|Experience|$))",
            r"(Responsibilities:).*?(?=(Qualifications|Requirements|Skills|Experience|$))"
        ]
        
        # Remove each pattern
        for pattern in patterns:
            description = re.sub(pattern, "", description, flags=re.IGNORECASE | re.DOTALL)
        
        return description.strip()
    
    def extract_qualifications_from_html(self, description: str) -> str:
        """
        Extracts sections of a job description that begin with keywords like
        "Qualifications," "Requirements," "Skills," or "Experience."
        
        Args:
            description (str): The job description as a string.
            
        Returns:
            str: The relevant section containing qualifications, or the original
                 description if no match is found.
        """
        # Search for sections starting with relevant keywords
        match = re.search(
            r"(Qualifications|Requirements|Skills|Experience).*",
            description,
            flags=re.IGNORECASE | re.DOTALL,
        )
        
        if match:
            # Extract the matched section
            relevant_section = match.group(0)
            return relevant_section
        
        return description
    
    def remove_eoe_notes(self, description: str) -> str:
        """
        Removes Equal Opportunity Employer (EOE) notes and similar boilerplate text
        from a job description.
        
        Args:
            description (str): The job description as a string.
            
        Returns:
            str: The cleaned job description with EOE notes removed.
        """
        # Define regex patterns for common EOE notes
        patterns = [
            r"an equal opportunity employer.*?(?=\n|$)",  # Common phrasing
            r"EOE.*?(?=\n|$)",  # Short form
            r"EEO.*?(?=\n|$)",
            r"equal employment opportunity.*?(?=\n|$)",  # Full boilerplate
            r"Equal employment opportunity.*?(?=\n|$)"  # Variations
        ]
        
        # Remove each pattern from the description
        for pattern in patterns:
            description = re.sub(pattern, "", description, flags=re.IGNORECASE | re.DOTALL)
        
        return description.strip()
    
    def clean_job_description(self, description: str) -> str:
        """
        Applies all cleaning functions to a job description.
        
        Args:
            description (str): Raw job description
            
        Returns:
            str: Cleaned job description
        """
        description = self.remove_irrelevant_sections(description)
        description = self.extract_qualifications_from_html(description)
        description = self.remove_eoe_notes(description)
        return description.strip()
    
    def load_job_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load job data from CSV file.
        
        Args:
            file_path: Path to the CSV file containing job data
            
        Returns:
            pd.DataFrame: Loaded job data
        """
        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Loaded {len(df)} job records from {file_path}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading job data: {e}")
            raise


class SyntheticQueryGenerator:
    """
    Generates synthetic queries for job descriptions using OpenAI's API.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o-mini"):
        """
        Initialize the synthetic query generator.
        
        Args:
            api_key: OpenAI API key
            model: OpenAI model to use for generation
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Prompt template for generating queries
        self.prompt_template = lambda job_description: f"""Read the following job description and create a concise search query that someone might use to find this job. Focus on the key technical skills, role type, and level. Exclude generic data science or software engineering terms unless they are explicitly highlighted as unique or advanced. Keep it suitable for typing into a search engine.

Here's the job description: {job_description}"""
    
    def generate_query(self, job_description: str) -> str:
        """
        Function to generate synthetic query for input job description.
        
        Args:
            job_description: The job description text
            
        Returns:
            str: Generated synthetic query
        """
        try:
            # Generate prompt
            prompt = self.prompt_template(job_description)
            
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100,
                temperature=0.7
            )
            
            query = response.choices[0].message.content.strip()
            return query
            
        except Exception as e:
            self.logger.error(f"Error generating query: {e}")
            return ""
    
    def generate_queries_batch(self, job_descriptions: List[str], 
                             batch_size: int = 10) -> List[str]:
        """
        Generate synthetic queries for a batch of job descriptions.
        
        Args:
            job_descriptions: List of job descriptions
            batch_size: Number of descriptions to process at once
            
        Returns:
            List[str]: Generated queries
        """
        queries = []
        
        for i in tqdm(range(0, len(job_descriptions), batch_size), 
                     desc="Generating queries"):
            batch = job_descriptions[i:i + batch_size]
            batch_queries = []
            
            for desc in batch:
                query = self.generate_query(desc)
                batch_queries.append(query)
            
            queries.extend(batch_queries)
        
        return queries


class EmbeddingFineTuner:
    """
    Fine-tunes embedding models using contrastive learning.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", 
                 device: Optional[str] = None):
        """
        Initialize the embedding fine-tuner.
        
        Args:
            model_name: Name of the pre-trained model to fine-tune
            device: Device to use for training (cuda/cpu)
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def load_model(self):
        """Load the pre-trained sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.logger.info(f"Loaded model: {self.model_name} on {self.device}")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def prepare_training_data(self, queries: List[str], 
                            job_descriptions: List[str]) -> List[InputExample]:
        """
        Prepare training data in the format required by sentence-transformers.
        
        Args:
            queries: List of search queries
            job_descriptions: List of corresponding job descriptions
            
        Returns:
            List[InputExample]: Training examples
        """
        if len(queries) != len(job_descriptions):
            raise ValueError("Queries and job descriptions must have the same length")
        
        train_examples = []
        for query, job_desc in zip(queries, job_descriptions):
            # Create positive pairs (query, job_description, similarity=1.0)
            example = InputExample(texts=[query, job_desc], label=1.0)
            train_examples.append(example)
        
        self.logger.info(f"Prepared {len(train_examples)} training examples")
        return train_examples
    
    def create_negative_examples(self, queries: List[str], 
                               job_descriptions: List[str],
                               num_negatives: int = 1) -> List[InputExample]:
        """
        Create negative examples by pairing queries with random job descriptions.
        
        Args:
            queries: List of search queries
            job_descriptions: List of job descriptions
            num_negatives: Number of negative examples per positive example
            
        Returns:
            List[InputExample]: Negative training examples
        """
        negative_examples = []
        
        for i, query in enumerate(queries):
            for _ in range(num_negatives):
                # Select a random job description that's not the matching one
                negative_indices = [j for j in range(len(job_descriptions)) if j != i]
                if negative_indices:
                    neg_idx = np.random.choice(negative_indices)
                    negative_job = job_descriptions[neg_idx]
                    
                    # Create negative pair (query, random_job_description, similarity=0.0)
                    example = InputExample(texts=[query, negative_job], label=0.0)
                    negative_examples.append(example)
        
        self.logger.info(f"Created {len(negative_examples)} negative examples")
        return negative_examples
    
    def fine_tune(self, train_examples: List[InputExample],
                  output_path: str,
                  epochs: int = 3,
                  batch_size: int = 16,
                  learning_rate: float = 2e-5,
                  warmup_steps: int = 100) -> None:
        """
        Fine-tune the embedding model.
        
        Args:
            train_examples: Training examples
            output_path: Path to save the fine-tuned model
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
        """
        if self.model is None:
            self.load_model()
        
        # Create data loader
        train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
        
        # Define loss function (Cosine Similarity Loss)
        train_loss = losses.CosineSimilarityLoss(self.model)
        
        # Fine-tune the model
        self.logger.info("Starting fine-tuning...")
        self.model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={'lr': learning_rate},
            output_path=output_path,
            show_progress_bar=True
        )
        
        self.logger.info(f"Fine-tuning completed. Model saved to: {output_path}")
    
    def save_model(self, output_path: str):
        """Save the fine-tuned model."""
        if self.model is None:
            raise ValueError("No model loaded")
        
        self.model.save(output_path)
        self.logger.info(f"Model saved to: {output_path}")


class ModelEvaluator:
    """
    Evaluates the performance of embedding models.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the model evaluator.
        
        Args:
            model_path: Path to the model to evaluate
        """
        self.model_path = model_path
        self.model = None
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def load_model(self):
        """Load the model for evaluation."""
        try:
            self.model = SentenceTransformer(self.model_path)
            self.logger.info(f"Loaded model from: {self.model_path}")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts using the loaded model.
        
        Args:
            texts: List of texts to encode
            
        Returns:
            np.ndarray: Encoded embeddings
        """
        if self.model is None:
            self.load_model()
        
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings
    
    def compute_similarity_scores(self, queries: List[str], 
                                job_descriptions: List[str]) -> np.ndarray:
        """
        Compute similarity scores between queries and job descriptions.
        
        Args:
            queries: List of search queries
            job_descriptions: List of job descriptions
            
        Returns:
            np.ndarray: Similarity matrix
        """
        query_embeddings = self.encode_texts(queries)
        job_embeddings = self.encode_texts(job_descriptions)
        
        # Compute cosine similarity
        similarity_matrix = cosine_similarity(query_embeddings, job_embeddings)
        return similarity_matrix
    
    def evaluate_retrieval(self, queries: List[str], 
                         job_descriptions: List[str],
                         ground_truth_indices: List[int],
                         k: int = 5) -> Dict[str, float]:
        """
        Evaluate retrieval performance using metrics like precision@k and recall@k.
        
        Args:
            queries: List of search queries
            job_descriptions: List of job descriptions
            ground_truth_indices: List of correct job indices for each query
            k: Number of top results to consider
            
        Returns:
            Dict[str, float]: Evaluation metrics
        """
        similarity_matrix = self.compute_similarity_scores(queries, job_descriptions)
        
        precision_at_k = []
        recall_at_k = []
        
        for i, query in enumerate(queries):
            # Get top-k most similar job descriptions
            similarities = similarity_matrix[i]
            top_k_indices = np.argsort(similarities)[::-1][:k]
            
            # Check if ground truth is in top-k
            correct_index = ground_truth_indices[i]
            is_correct = correct_index in top_k_indices
            
            # Calculate precision@k and recall@k
            precision_at_k.append(1.0 if is_correct else 0.0)
            recall_at_k.append(1.0 if is_correct else 0.0)  # Binary relevance
        
        metrics = {
            f"precision@{k}": np.mean(precision_at_k),
            f"recall@{k}": np.mean(recall_at_k),
            f"accuracy@{k}": np.mean(precision_at_k)  # Same as precision for binary relevance
        }
        
        return metrics
    
    def compare_models(self, baseline_model_path: str,
                      queries: List[str],
                      job_descriptions: List[str],
                      ground_truth_indices: List[int]) -> Dict[str, Dict[str, float]]:
        """
        Compare the performance of the fine-tuned model with a baseline.
        
        Args:
            baseline_model_path: Path to the baseline model
            queries: List of search queries
            job_descriptions: List of job descriptions
            ground_truth_indices: List of correct job indices for each query
            
        Returns:
            Dict[str, Dict[str, float]]: Comparison results
        """
        # Evaluate fine-tuned model
        finetuned_metrics = self.evaluate_retrieval(
            queries, job_descriptions, ground_truth_indices
        )
        
        # Evaluate baseline model
        baseline_evaluator = ModelEvaluator(baseline_model_path)
        baseline_metrics = baseline_evaluator.evaluate_retrieval(
            queries, job_descriptions, ground_truth_indices
        )
        
        comparison = {
            "fine_tuned": finetuned_metrics,
            "baseline": baseline_metrics,
            "improvement": {
                metric: finetuned_metrics[metric] - baseline_metrics[metric]
                for metric in finetuned_metrics.keys()
            }
        }
        
        return comparison

