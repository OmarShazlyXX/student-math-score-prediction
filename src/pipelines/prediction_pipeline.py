from src.utils import load_object
from src.exception import CustomException
from src.logger import logging
import sys
import pandas as pd

class PredictionPipeline:
    def __init__(self):
        pass
    def predict(self, data):
        try:
            logging.info("Loading preprocessor and model for prediction")
            preprocessor_path = "artifacts/preprocessor.pkl"
            model_path = "artifacts/model.pkl"
            preprocessor = load_object(preprocessor_path)
            model = load_object(model_path)
            processed_data = preprocessor.transform(data)
            predictions = model.predict(processed_data)
            return predictions
        except Exception as e:
            raise CustomException(e, sys)
        
class CustomData:
    def __init__(self,
                 gender,
                 race_ethnicity,
                 parental_level_of_education,
                 lunch,
                 test_preparation_course,
                 reading_score,
                 writing_score
                 ):
        self.gender = gender
        self.race_ethnicity = race_ethnicity
        self.parental_level_of_education = parental_level_of_education
        self.lunch = lunch
        self.test_preparation_course = test_preparation_course
        self.reading_score = reading_score
        self.writing_score = writing_score
    
    def get_data_as_dataframe(self):
        try:
            data = {
            "gender": [self.gender],
            "race_ethnicity": [self.race_ethnicity],
            "parental_level_of_education": [self.parental_level_of_education],
            "lunch": [self.lunch],
            "test_preparation_course": [self.test_preparation_course],
            "reading_score": [self.reading_score],
            "writing_score": [self.writing_score]
            }
            df = pd.DataFrame(data)
            return df
        except Exception as e:
            raise CustomException(e, sys)