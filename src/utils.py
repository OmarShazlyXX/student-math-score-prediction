import pickle
from src.exception import CustomException
from src.logger import logging
import os
import sys
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import GridSearchCV

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)
        logging.info(f"Saving object to {file_path}")
        with open(file_path, "wb") as file:
            pickle.dump(obj, file)
    except Exception as e:
        raise CustomException(e, sys)
    
def evaluate_models(models, X_train, X_test, y_train, y_test, params = None):
    """
    Train and evaluate models
    Returns: test R2 scores for each model
    """
    try:
        results = {}
        tunable_models = models.keys() - {"Linear Regression"}
        for name in tunable_models:
            print(f"Tuning hyperparameters for {name}")
            model = models[name]
            grid_search = GridSearchCV(estimator=model,
                                    param_grid=params[name],
                                    scoring=['r2', 'neg_root_mean_squared_error'],
                                    n_jobs=-1,
                                    cv=5,
                                    verbose=2,
                                    refit="r2"
                                    )
            grid_model = grid_search.fit(X_train, y_train)
            best_model = grid_model.best_estimator_
            best_model.fit(X_train, y_train)
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            results[name] = {
            "Train R2 score": train_r2,
            "Test R2 score": test_r2,
            "Root mean squared error": rmse, 
            'Best Params': grid_search.best_params_,  
            "Model": best_model  
        }
        
        if "Linear Regression" in models:
            model = models["Linear Regression"]
            model.fit(X_train, y_train)
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            results["Linear Regression"] = {
                "Train R2 score": train_r2,
                "Test R2 score": test_r2,
                "Root mean squared error": rmse,
                'Best Params': 'Not Applicable',
                "Model": model 
            }
            
        return results
    
    except Exception as e:
        raise CustomException(e, sys)
    
def load_object(file_path):
    try:
        logging.info(f"Loading object from {file_path}")
        with open(file_path, "rb") as file:
            return pickle.load(file)
    except Exception as e:
        raise CustomException(e, sys)