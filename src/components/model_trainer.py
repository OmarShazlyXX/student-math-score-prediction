from dataclasses import dataclass
import os
import sys

import pandas as pd

from src.utils import save_object
from src.utils import evaluate_models
from src.exception import CustomException
from src.logger import logging  

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

@dataclass
class ModelTrainerConfig:
    trained_model_path: str = os.path.join('artifacts', 'model.pkl')

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def train_model(self, train_array, test_array):
        try:
            logging.info("Splitting training and testing input data")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]
            models = {
                "Linear Regression": LinearRegression(),
                "Ridge": Ridge(),
                "Lasso": Lasso(),
                "Elastic Net": ElasticNet(),
                "Random Forest": RandomForestRegressor(random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                "XGBoost": XGBRegressor(random_state=42),
                "Ada Boost": AdaBoostRegressor(random_state=42),
                "KNN Regressor": KNeighborsRegressor(),
                "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
                "SVR": SVR()
                }
            

            param_grid = {
                "Ridge": {
                    'alpha': [0.01, 0.1, 1, 10, 100],
                    'max_iter': [1000, 5000, 10000],
                    'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga', 'lbfgs'],
                    'positive': [True, False],
                    'tol': [1e-4, 1e-3, 1e-2]
                },
                "Lasso": {
                    'alpha': [0.01, 0.1, 1, 10, 100],
                    'max_iter': [1000, 5000, 10000],
                    'tol': [1e-4, 1e-3, 1e-2],
                    'positive': [True, False],
                    'selection': ['cyclic', 'random'],
                    'warm_start': [True, False]
                },
                "Elastic Net": {
                    'alpha': [0.01, 0.1, 1, 10, 100],
                    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                    'max_iter': [1000, 5000, 10000],
                    'tol': [1e-4, 1e-3, 1e-2],
                    'positive': [True, False],
                    'selection': ['cyclic', 'random'],
                    'warm_start': [True, False]
                },
                "Random Forest": {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2],
                    'max_features': ['sqrt', 'log2'],
                    'n_jobs': [-1]
                },
                "Gradient Boosting": {
                    'n_estimators': [100, 200, 300],
                    'loss': ['squared_error', 'huber'],
                    'learning_rate': [0.001, 0.01, 0.1],
                    'n_estimators': [100, 200, 500],
                    'max_depth': [3, 5, 10],
                    'n_iter_no_change': [20],
                    'validation_fraction': [0.1]
                },
                "XGBoost": {
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                },
                "Ada Boost": {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.5, 1.0],
                    'loss': ['linear', 'square', 'exponential']
                },
                "KNN Regressor": {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance'],
                    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
                    "p": [1, 2],
                    'n_jobs': [-1]
                },
                "Decision Tree Regressor": {
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['auto', 'sqrt', 'log2', None]
                },
                "SVR": {
                    'kernel': ['linear', 'poly', 'rbf', 'sigmoid'],
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto'],
                    'epsilon': [0.1, 0.2, 0.5, 1.0]
                }

            }
            
            logging.info("Starting models training and evaluation")
            model_report: dict = evaluate_models(models=models,
                                                 X_train=X_train,
                                                 X_test=X_test,   
                                                 y_train=y_train,
                                                 y_test=y_test,
                                                 params=param_grid
                                                 )
            logging.info("Models training and evaluation completed")
            
            best_model = model_report[max(model_report, key=lambda x: model_report[x]["Test R2 score"])]["Model"]
            best_model_score = model_report[max(model_report, key=lambda x: model_report[x]["Test R2 score"])]["Test R2 score"]
            
            if best_model_score < 0.6:
                raise CustomException("No best model found with R2 score greater than 0.6", sys) 
            
            logging.info(f"Best model found: {best_model} with R2 score: {best_model_score}")
            save_object(
                file_path = self.model_trainer_config.trained_model_path,
                obj = best_model
            )
            logging.info("Best model saved successfully")
            return best_model_score
        
        except Exception as e:
            logging.error("Error during model training")
            raise CustomException(e, sys)
