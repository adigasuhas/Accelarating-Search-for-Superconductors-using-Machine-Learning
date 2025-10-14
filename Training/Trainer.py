"""
Author: Suhas Adiga
Affiliation: Theoretical Science Unit (TSU), JNCASR
Date: October 14, 2025
Description: This Python code trains a machine learning model using QSD-based descriptors to predict the superconducting critical temperature.
"""

# Importing necessary libraries

import numpy as np
import pandas as pd
import joblib
import os
import argparse
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, accuracy_score, precision_score, recall_score, f1_score

# Function to train ML model
model = None
save_model = None
def main():
    global model
    global save_model
    parser = argparse.ArgumentParser()
    parser.add_argument('--model30', action = 'store_true')
    parser.add_argument('--model5', action = 'store_true')
    parser.add_argument('--save', action = 'store_true')
    args = parser.parse_args()

    if args.model30:
        model = '30_desc'

    elif args.model5:
        model = '5_desc'

    else:
        raise ValueError('Use either --model30 or --model5')

    if args.save:
        save_model = True
    
    else:
        save_model = False


if __name__ == "__main__":
    main()


def trainer(
        model: str,
        csv_path: str = '../SuperCon-MTG/SuperCon_MTG_desc.csv',
        split_ratio: int = 0.8,
        random_state: int = 39,
        save_model = save_model):
    """
    Train classification and regression models to predict superconducting behavior and critical temperature (Tc).

    Description
    -----------
    This function performs a two-stage learning process:
        1. Classification: Predict whether a material is a superconductor (binary).
        2. Regression: Predict the critical temperature (Tc) of the predicted superconductors.

    Parameters
    ----------
    model : str, optional
        Tag or label specifying the number of descriptors used in the regression model.
        Example: '30_desc' or '5_desc'. Default = '30_desc'.

    csv_path : str, optional
        Path to the CSV file containing material descriptors and 'Temp_critical' column.
        Default is '../SuperCon-MTG/SuperCon_MTG_desc.csv'.

    split_ratio : float, optional
        Fraction of the dataset to use for training (default = 0.8).

    random_state : int, optional
        Random seed for reproducibility (default = 39).

    save_model : bool, optional
        Saves the classification and regression model using joblib (default = False) 


    Returns
    -------
    None
        Prints model performance metrics for both classification and regression stages.
    """

    print("\n╔══════════════════════════════════════════════════════════════════╗")
    print("║        TRAINING CRITICAL TEMPERATURE PREDICTION MODELS           ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print("   • Task: Tc Prediction")
    print("   • Dataset:", csv_path)
    print("   • Split Ratio:", split_ratio)
    print("   • Random State:", random_state)
    print("════════════════════════════════════════════════════════════════════\n")

    # Splitting SuperCon-MTG to train and test datasets
    data = pd.read_csv(csv_path)
    data_train, data_test = train_test_split(
        data, random_state=random_state, train_size=split_ratio)
    data_train['is_superconductor'] = data_train['Temp_critical'].apply(
        lambda x: 0 if x == 0 else 1)
    data_test['is_superconductor'] = data_test['Temp_critical'].apply(
        lambda x: 0 if x == 0 else 1)

    # Reduced train and test datasets
    data_train_r = data_train.drop(['Material-ID',
                                    'Chemical_Formula',
                                    'Temp_critical',
                                    'is_superconductor'],
                                   axis='columns')

    data_test_r = data_test.drop(['Material-ID',
                                  'Chemical_Formula',
                                  'Temp_critical',
                                  'is_superconductor'],
                                 axis='columns')

    # Classification Model (Hyperparameters are obtained using Bayesian
    # Optimization)
    print("\n Training Classification Model (Random Forest Classifier)...")
    model_rf_classify = RandomForestClassifier(
        n_estimators=500, max_depth=94, max_features=0.9,
        min_samples_leaf=2, min_samples_split=2, n_jobs=-1
    )

    model_rf_classify.fit(data_train_r, data_train['is_superconductor'])

    # Added option to save trained classification model

    if save_model == True:
        os.makedirs('../Machine_Learning_Models', exist_ok = True)
        joblib.dump(model_rf_classify, '../Machine_Learning_Models/RF_Classifier.joblib')
    
    if save_model == False:
        pass

    # Prediction using classification algorithm
    data_train['predicted_superconductor'] = model_rf_classify.predict(
        data_train_r)
    data_test['predicted_superconductor'] = model_rf_classify.predict(
        data_test_r)

    # Classification Metrics
    print("\n Classification Metrics")
    print("─────────────────────────────────────────────")
    print("• Training Performance:")
    print(
        "   Accuracy :",
        np.round(
            accuracy_score(
                data_train['is_superconductor'],
                data_train['predicted_superconductor']),
            3))
    print(
        "   Recall   :",
        np.round(
            recall_score(
                data_train['is_superconductor'],
                data_train['predicted_superconductor']),
            3))
    print(
        "   Precision:",
        np.round(
            precision_score(
                data_train['is_superconductor'],
                data_train['predicted_superconductor']),
            3))
    print(
        "   F1 Score :",
        np.round(
            f1_score(
                data_train['is_superconductor'],
                data_train['predicted_superconductor']),
            3))

    print("\n• Test Performance:")
    print(
        "   Accuracy :",
        np.round(
            accuracy_score(
                data_test['is_superconductor'],
                data_test['predicted_superconductor']),
            3))
    print(
        "   Recall   :",
        np.round(
            recall_score(
                data_test['is_superconductor'],
                data_test['predicted_superconductor']),
            3))
    print(
        "   Precision:",
        np.round(
            precision_score(
                data_test['is_superconductor'],
                data_test['predicted_superconductor']),
            3))
    print(
        "   F1 Score :",
        np.round(
            f1_score(
                data_test['is_superconductor'],
                data_test['predicted_superconductor']),
            3))
    print("─────────────────────────────────────────────")

    # Sorting predicted superconductors
    data_train_sc = data_train[data_train['predicted_superconductor'] == 1].copy(
    )
    data_test_sc = data_test[data_test['predicted_superconductor'] == 1].copy()

    # Regression model to predict critical temperature
    print(f"\n Training Regression Model with {model}riptor (Random Forest Regressor)...")

    if model == '30_desc':
        model_rf_regression = RandomForestRegressor(
            n_estimators=175,
            max_depth=38,
            max_features=0.515363759348342,
            min_samples_leaf=2,
            min_samples_split=2,
            n_jobs=-1)

        # Reduced dataset of predicted superconductors
        data_train_sc_r = data_train_sc.drop(
            [
                'Material-ID',
                'Chemical_Formula',
                'Temp_critical',
                'is_superconductor',
                'predicted_superconductor'],
            axis='columns')

        data_test_sc_r = data_test_sc.drop(
            [
                'Material-ID',
                'Chemical_Formula',
                'Temp_critical',
                'is_superconductor',
                'predicted_superconductor'],
            axis='columns')

        model_rf_regression.fit(
            data_train_sc_r,
            data_train_sc['Temp_critical'])
        data_train_sc['Predicted_Temp_critical'] = model_rf_regression.predict(
            data_train_sc_r)
        data_test_sc['Predicted_Temp_critical'] = model_rf_regression.predict(
            data_test_sc_r)

        # Regression Metrics
        print("\n Regression Metrics")
        print("─────────────────────────────────────────────")
        Train_mae = mean_absolute_error(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])
        Train_r2 = r2_score(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])
        Train_rmse = root_mean_squared_error(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])

        print("• Training Performance:")
        print("   R² Score :", np.round(Train_r2, 2))
        print("   MAE      :", np.round(Train_mae, 2))
        print("   RMSE     :", np.round(Train_rmse, 2))

        Test_mae = mean_absolute_error(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])
        Test_r2 = r2_score(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])
        Test_rmse = root_mean_squared_error(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])

        print("\n• Test Performance:")
        print("   R² Score :", np.round(Test_r2, 2))
        print("   MAE      :", np.round(Test_mae, 2))
        print("   RMSE     :", np.round(Test_rmse, 2))
        print("─────────────────────────────────────────────")

        if save_model == True:
            joblib.dump(model_rf_regression, '../Machine_Learning_Models/RF_Regressor.joblib')

        if save_model == False:
            pass

    if model == '5_desc':
        model_rf_regression = RandomForestRegressor(
            n_estimators=336,
            max_depth=53,
            max_features=0.71,
            min_samples_leaf=2,
            min_samples_split=2,
            n_jobs=-1)

        # Reduced dataset of predicted superconductors
        data_train_sc_r = data_train_sc[['Maxima orbital radius',
                                         'Median electronegativity',
                                         'Median unpaired electron number',
                                         'Weighted_avg_unpaired_e_no',
                                         'Median orbital radius']]

        data_test_sc_r = data_test_sc[['Maxima orbital radius',
                                       'Median electronegativity',
                                       'Median unpaired electron number',
                                       'Weighted_avg_unpaired_e_no',
                                       'Median orbital radius']]

        model_rf_regression.fit(
            data_train_sc_r,
            data_train_sc['Temp_critical'])
        data_train_sc['Predicted_Temp_critical'] = model_rf_regression.predict(
            data_train_sc_r)
        data_test_sc['Predicted_Temp_critical'] = model_rf_regression.predict(
            data_test_sc_r)

        # Regression Metrics
        print("\n Regression Metrics")
        print("─────────────────────────────────────────────")
        Train_mae = mean_absolute_error(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])
        Train_r2 = r2_score(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])
        Train_rmse = root_mean_squared_error(
            data_train_sc['Temp_critical'],
            data_train_sc['Predicted_Temp_critical'])

        print("• Training Performance:")
        print("   R² Score :", np.round(Train_r2, 2))
        print("   MAE      :", np.round(Train_mae, 2))
        print("   RMSE     :", np.round(Train_rmse, 2))

        Test_mae = mean_absolute_error(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])
        Test_r2 = r2_score(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])
        Test_rmse = root_mean_squared_error(
            data_test_sc['Temp_critical'],
            data_test_sc['Predicted_Temp_critical'])

        print("\n• Test Performance:")
        print("   R² Score :", np.round(Test_r2, 2))
        print("   MAE      :", np.round(Test_mae, 2))
        print("   RMSE     :", np.round(Test_rmse, 2))
        print("─────────────────────────────────────────────")
        
        if save_model == True:
            joblib.dump(model_rf_regression, '../Machine_Learning_Models/RF_Regressor_5KF.joblib')

        if save_model == False:
            pass

    print("\n Training Complete! Models successfully trained and evaluated.\n")

# Initiate the function (Use model = '5_desc' for regression model with 5 descriptors)

trainer(model = model, save_model= save_model)
