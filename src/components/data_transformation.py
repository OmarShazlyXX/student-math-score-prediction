import sys
import os
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join('artifacts',"preprocessor.pkl")

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()

    def get_data_transformer_object(self, train_data):
        '''
        This function is responsible for data transformation
        
        '''
        try:
            inp_features = train_data.drop(columns=["math_score"], axis=1)
            numerical_columns = inp_features.select_dtypes(exclude="object").columns
            categorical_columns = inp_features.select_dtypes(include="object").columns
            logging.info(f"Categorical columns: {categorical_columns}")
            logging.info(f"Numerical columns: {numerical_columns}") 
            num_pipeline = Pipeline(
                steps=[
                     ("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())
                ]
            )

            cat_pipeline = Pipeline(
                 steps = [
                      ("imputer", SimpleImputer(strategy="most_frequent")),
                      ("one_hot_encoder", OneHotEncoder()),
                      ("scaler", StandardScaler(with_mean=False))
                 ]
            )

            preprocessor = ColumnTransformer(
                 transformers = [
                      ("num_pipeline", num_pipeline, numerical_columns),
                      ("cat_pipeline", cat_pipeline, categorical_columns)
                 ]
            )
            return preprocessor
        
        except Exception as e:
               raise CustomException(e, sys)
        
    def transform_data(self, train_path, test_path):
        '''
        Applies data transformation on train and test data
        '''

        try:
            logging.info("Reading training and testing data")
            train_data = pd.read_csv(train_path)
            test_data = pd.read_csv(test_path)
            logging.info("Obtaining preprocessor object")
            preprocessor = self.get_data_transformer_object(train_data)
            target_column_name = "math_score"
            X_train = train_data.drop(columns=[target_column_name], axis=1)
            X_test = test_data.drop(columns=[target_column_name], axis=1)
            logging.info("Applying preprocessing object on training and testing data")
            X_train_arr = preprocessor.fit_transform(X_train)
            X_test_arr = preprocessor.transform(X_test)
            train_arr = np.c_[X_train_arr, train_data[target_column_name]]
            test_arr = np.c_[X_test_arr, test_data[target_column_name]]
            logging.info("Saving preprocessor object")
            save_object(self.data_transformation_config.preprocessor_obj_file_path,
                        preprocessor)
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
        except Exception as e:
            raise CustomException(e, sys)
                
