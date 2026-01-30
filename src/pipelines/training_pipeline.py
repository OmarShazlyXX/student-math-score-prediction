import sys
from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainingPipeline:
    """
    Training pipeline orchestrates the complete ML training workflow:
    1. Data Ingestion - Load and split data
    2. Data Transformation - Preprocess and engineer features
    3. Model Training - Train and select best model
    
    Usage:
    - Initial model training
    - Model retraining with new data
    - Experimentation with different configurations
    """
    
    def __init__(self):
        logging.info("="*70)
        logging.info("Training Pipeline Initialized")
        logging.info("="*70)
    
    def start_training(self):
        """
        Execute the complete training pipeline
        
        Returns:
            float: R2 score of the best trained model
        """
        try:
            # Step 1: Data Ingestion
            logging.info("STEP 1: Starting Data Ingestion")
            data_ingestion = DataIngestion()
            train_data_path, test_data_path = data_ingestion.ingest_data()
            logging.info(f"Train data saved at: {train_data_path}")
            logging.info(f"Test data saved at: {test_data_path}")
            
            # Step 2: Data Transformation
            logging.info("STEP 2: Starting Data Transformation")
            data_transformation = DataTransformation()
            train_array, test_array, preprocessor_path = data_transformation.transform_data(
                train_data_path, 
                test_data_path
            )
            logging.info(f"Preprocessor saved at: {preprocessor_path}")
            
            # Step 3: Model Training
            logging.info("STEP 3: Starting Model Training")
            model_trainer = ModelTrainer()
            r2_score = model_trainer.train_model(train_array, test_array)
            logging.info(f"Best Model R2 Score: {r2_score}")
            
            logging.info("="*70)
            logging.info("Training Pipeline Completed Successfully!")
            logging.info("="*70)
            
            return r2_score
            
        except Exception as e:
            logging.error("Training Pipeline Failed")
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    r2_score = pipeline.start_training()
    print(f"\nTraining completed successfully!")
    print(f"Best Model R2 Score: {r2_score:.4f}")
