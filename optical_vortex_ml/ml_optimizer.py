# ml_optimizer.py

"""
Machine Learning Optimizer for Optical Vortex System
===================================================
    
This script implements a machine learning model to predict optimal vortex configurations based on simulated
atmospheric conditions. It enables real-time adjustments to maintain beam integrity over 10,000 km.
    
Workflow:
1. Simulates atmospheric conditions.
2. Collects simulation data by performing multiple optimizations under varying conditions.
3. Trains a machine learning model using the collected data.
4. Simulates real-time adjustments based on predicted optimal parameters.
5. Ensures that each run's data is accumulated without overwriting previous runs.
    
Dependencies:
- numpy
- pandas
- scikit-learn
- matplotlib
- optimize_vortices.py
- logging
- joblib
- os
    
Author: Vlad Belciug
Date: 2024-04-27
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from optimize_vortices import optimize_vortices
from datetime import datetime
import logging
import time
import random
import os
import joblib

# Set up logging to record ML optimizer progress and issues.
logging.basicConfig(
    filename='ml_optimizer.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s'
)

def simulate_atmospheric_conditions():
    """
    Simulates realistic atmospheric condition readings with correlations between parameters.

    Returns:
    - conditions (dict): Simulated atmospheric parameters.
    """

    # Simulate temperature in Celsius
    temperature = random.uniform(-10, 35)  # Range: -10°C to 35°C

    # Simulate humidity in percentage, inversely related to temperature
    humidity = max(20, min(100, 80 - (temperature / 50) * 30 + random.uniform(-5, 5)))

    # Simulate wind speed in m/s, affects turbulence
    wind_speed = random.uniform(0, 15)  # Range: 0 m/s to 15 m/s

    # Simulate turbulence intensity, correlated with wind speed
    turbulence = wind_speed / 15 * random.uniform(0, 1)  # Range: 0 to 1

    # Simulate atmospheric pressure in hPa, inversely related to temperature
    pressure = max(980, min(1050, 1013 - (temperature / 100) * 10 + random.uniform(-5, 5)))

    conditions = {
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'turbulence': turbulence,
        'pressure': pressure
    }
    return conditions

def create_run_directory(base_dir='ml_runs'):
    """
    Creates a new ML run directory with a timestamp to store results of the current ML training run.

    Parameters:
    - base_dir (str): Base directory to store ML run folders.

    Returns:
    - run_dir (str): Path to the newly created ML run directory.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(base_dir, f'ml_run_{timestamp}')
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def collect_simulation_data(run_dir, num_samples=100):
    """
    Collects simulation data by running multiple optimizations under varying atmospheric conditions.

    Parameters:
    - run_dir (str): Directory to save simulation data.
    - num_samples (int): Number of simulation runs.

    Returns:
    - data (pd.DataFrame): Collected data with atmospheric conditions and optimal vortex parameters.
    """

    data_records = []
    for i in range(num_samples):
        logging.info(f"Starting simulation {i+1}/{num_samples}")

        # Simulate atmospheric conditions
        conditions = simulate_atmospheric_conditions()

        # Define optimization parameters based on atmospheric conditions
        # Example: Adjust beam width alpha based on turbulence
        alpha = 1.0 + 0.2 * conditions['turbulence']  # Base alpha=1.0, increases with turbulence

        # Adjust arrangement radii based on wind speed
        r_ring_start = 3.0 + 0.05 * conditions['wind_speed']
        r_ring_end = 5.0 + 0.05 * conditions['wind_speed']
        r_peripheral_start = 6.0 + 0.05 * conditions['wind_speed']

        # Number of vortices
        N = random.choice(range(6, 11))  # Randomly select N between 6 and 10

        # Perform optimization for Twin configuration
        params_opt, beam_metrics = optimize_vortices(
            N=N,
            r_ring_start=r_ring_start,
            r_ring_end=r_ring_end,
            r_max=10.0,
            P_total=1.0,
            alpha=alpha,
            l_bounds_range=(1, 3),
            computational_limit=4.0,
            objective_type='central_max_ring_min',
            twin=True
        )

        if params_opt and beam_metrics:
            # Record the data
            record = {
                'temperature': conditions['temperature'],
                'humidity': conditions['humidity'],
                'wind_speed': conditions['wind_speed'],
                'turbulence': conditions['turbulence'],
                'pressure': conditions['pressure'],
                'N': N,
                'alpha': alpha,
                'r_ring_start': r_ring_start,
                'r_ring_end': r_ring_end,
                'r_peripheral_start': r_peripheral_start,
                'A_mean': np.mean(params_opt['A']),
                'phi_mean': np.mean(params_opt['phi']),
                'l_mean': np.mean(params_opt['l']),
                'I_center': beam_metrics['power_required'] / (np.pi * (np.sqrt(1 / alpha))**2),  # Approximation
                'I_ring': beam_metrics['power_required'] * np.exp(-0.1 * 10_000) / (np.pi * (np.sqrt(1 / alpha) + 0.05 * conditions['wind_speed'])**2)
            }
            data_records.append(record)
            logging.info(f"Completed simulation {i+1}/{num_samples}")
        else:
            logging.warning(f"Optimization failed for simulation {i+1}/{num_samples}")

    data = pd.DataFrame(data_records)
    data_filename = os.path.join(run_dir, 'simulation_data.csv')

    # Check if simulation_data.csv exists; if so, append, else create
    if os.path.exists(data_filename):
        data.to_csv(data_filename, mode='a', header=False, index=False)
        logging.info(f"Appended new data to existing 'simulation_data.csv'.")
    else:
        data.to_csv(data_filename, index=False)
        logging.info(f"Saved new simulation data to 'simulation_data.csv'.")

    return data

def train_ml_model(run_dir, initial_training=True):
    """
    Trains a machine learning model to predict optimal vortex parameters based on atmospheric conditions.

    Parameters:
    - run_dir (str): Directory where simulation data is stored.
    - initial_training (bool): If True, train the model from scratch. If False, update the existing model.

    Returns:
    - model (RandomForestRegressor): Trained ML model.
    """

    data_filename = os.path.join(run_dir, 'simulation_data.csv')

    if not os.path.exists(data_filename):
        logging.error(f"Simulation data file '{data_filename}' does not exist.")
        return None

    # Load existing data
    data = pd.read_csv(data_filename)
    logging.info(f"Loaded simulation data from '{data_filename}' with {len(data)} records.")

    # Define features and targets
    features = data[['temperature', 'humidity', 'wind_speed', 'turbulence', 'pressure']]
    targets = data[['A_mean', 'phi_mean', 'l_mean']]

    # Split into training and testing datasets
    X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=0.2, random_state=42)

    # Initialize the model
    if initial_training:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        logging.info("Initialized new RandomForestRegressor model.")
    else:
        model_filename = os.path.join(run_dir, 'ml_model.pkl')
        if os.path.exists(model_filename):
            model = joblib.load(model_filename)
            logging.info(f"Loaded existing ML model from '{model_filename}'.")
        else:
            logging.error(f"ML model file '{model_filename}' does not exist. Cannot update model.")
            return None

    # Train the model
    model.fit(X_train, y_train)
    logging.info("ML model training completed.")

    # Evaluate the model using cross-validation to prevent overfitting
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
    cv_mse = -np.mean(cv_scores)
    logging.info(f"Cross-Validation Mean Squared Error (MSE): {cv_mse:.6f}")

    # Evaluate on test data
    y_pred = model.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred)
    logging.info(f"Test Set Mean Squared Error (MSE): {test_mse:.6f}")

    # Plot feature importances
    feature_importances = model.feature_importances_
    plt.figure(figsize=(8,6))
    plt.bar(features.columns, feature_importances)
    plt.title('Feature Importances in ML Model')
    plt.xlabel('Atmospheric Conditions')
    plt.ylabel('Importance')
    plt.tight_layout()
    feature_importances_path = os.path.join(run_dir, 'feature_importances.png')
    plt.savefig(feature_importances_path)
    plt.close()
    logging.info(f"Saved feature importances plot to '{feature_importances_path}'.")

    # Save the trained model
    model_filename = os.path.join(run_dir, 'ml_model.pkl')
    joblib.dump(model, model_filename)
    logging.info(f"Trained ML model saved as '{model_filename}'.")

    return model

def predict_optimal_parameters(model, current_conditions):
    """
    Predicts optimal vortex parameters based on current atmospheric conditions.

    Parameters:
    - model (RandomForestRegressor): Trained ML model.
    - current_conditions (dict): Current atmospheric parameters.

    Returns:
    - predicted_params (dict): Predicted optimal vortex parameters.
    """

    features = np.array([[current_conditions['temperature'],
                          current_conditions['humidity'],
                          current_conditions['wind_speed'],
                          current_conditions['turbulence'],
                          current_conditions['pressure']]])
    prediction = model.predict(features)[0]
    predicted_params = {
        'A_mean': prediction[0],
        'phi_mean': prediction[1],
        'l_mean': prediction[2]
    }
    return predicted_params

def simulate_real_time_adjustments(run_dir, model, num_adjustments=10):
    """
    Simulates real-time adjustments of vortex parameters based on incoming atmospheric condition feeds.

    Parameters:
    - run_dir (str): Directory where simulation data and ML model are stored.
    - model (RandomForestRegressor): Trained ML model.
    - num_adjustments (int): Number of real-time adjustment simulations.
    """

    for i in range(num_adjustments):
        logging.info(f"Starting real-time adjustment simulation {i+1}/{num_adjustments}")

        # Simulate receiving current atmospheric conditions
        current_conditions = simulate_atmospheric_conditions()

        # Predict optimal parameters
        predicted_params = predict_optimal_parameters(model, current_conditions)

        # Log the predicted parameters
        logging.info(f"Predicted Parameters: {predicted_params}")

        # Define optimization parameters based on predictions
        alpha = 1.0 + 0.2 * current_conditions['turbulence']  # Example adjustment
        r_ring_start = 3.0 + 0.05 * current_conditions['wind_speed']
        r_ring_end = 5.0 + 0.05 * current_conditions['wind_speed']
        r_peripheral_start = 6.0 + 0.05 * current_conditions['wind_speed']
        N = random.choice(range(6, 11))  # Randomly select N between 6 and 10

        # Perform optimization using predicted parameters
        params_opt, beam_metrics = optimize_vortices(
            N=N,
            r_ring_start=r_ring_start,
            r_ring_end=r_ring_end,
            r_max=10.0,
            P_total=1.0,
            alpha=alpha,
            l_bounds_range=(1, 3),
            computational_limit=4.0,
            objective_type='central_max_ring_min',
            twin=True
        )

        if params_opt and beam_metrics:
            # Log the adjustments
            logging.info(
                f"Real-time Adjustment {i+1}: "
                f"N = {N}, alpha = {alpha}, r_ring_start = {r_ring_start}, "
                f"r_ring_end = {r_ring_end}, r_peripheral_start = {r_peripheral_start}\n"
                f"Beam Metrics: Power Required = {beam_metrics['power_required']:.4e} W, "
                f"System Efficiency = {beam_metrics['system_efficiency']:.4f}"
            )

            # Generate and save intensity distribution plot
            plot_intensity_distribution(
                N=N,
                params_opt=params_opt,
                beam_metrics=beam_metrics,
                alpha=alpha,
                r_ring_start=r_ring_start,
                r_ring_end=r_ring_end,
                r_peripheral_start=r_peripheral_start,
                r_max=10.0,
                twin=True,
                objective_type='central_max_ring_min',
                run_dir=run_dir
            )
        else:
            logging.warning(f"Real-time Adjustment {i+1} Optimization Failed.")

        # Simulate time delay for real-time processing (e.g., 1 second)
        time.sleep(1)
        logging.info(f"Completed real-time adjustment simulation {i+1}/{num_adjustments}")

def accumulate_all_runs_data(base_run_dir):
    """
    Accumulates simulation data from all run directories within 'ml_runs'.

    Parameters:
    - base_run_dir (str): Base directory containing all ML run folders.

    Returns:
    - accumulated_data (pd.DataFrame): Combined data from all runs.
    """

    accumulated_data = pd.DataFrame()
    run_folders = [os.path.join(base_run_dir, d) for d in os.listdir(base_run_dir)
                  if os.path.isdir(os.path.join(base_run_dir, d))]

    for run_dir in run_folders:
        data_filename = os.path.join(run_dir, 'simulation_data.csv')
        if os.path.exists(data_filename):
            data = pd.read_csv(data_filename)
            accumulated_data = pd.concat([accumulated_data, data], ignore_index=True)
            logging.info(f"Loaded {len(data)} records from '{data_filename}'.")
        else:
            logging.warning(f"No simulation data found in '{run_dir}'.")

    return accumulated_data

def train_ml_model(run_dir, accumulated_data, initial_training=True):
    """
    Trains a machine learning model to predict optimal vortex parameters based on atmospheric conditions.

    Parameters:
    - run_dir (str): Directory where simulation data is stored.
    - accumulated_data (pd.DataFrame): Combined data from all runs.
    - initial_training (bool): If True, train the model from scratch. If False, update the existing model.

    Returns:
    - model (RandomForestRegressor): Trained ML model.
    """

    if accumulated_data.empty:
        logging.error("No data available for training the ML model.")
        return None

    logging.info(f"Starting ML model training with {len(accumulated_data)} records.")

    # Define features and targets
    features = accumulated_data[['temperature', 'humidity', 'wind_speed', 'turbulence', 'pressure']]
    targets = accumulated_data[['A_mean', 'phi_mean', 'l_mean']]

    # Split into training and testing datasets
    X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=0.2, random_state=42)

    # Initialize the model
    if initial_training:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        logging.info("Initialized new RandomForestRegressor model.")
    else:
        model_filename = os.path.join(run_dir, 'ml_model.pkl')
        if os.path.exists(model_filename):
            model = joblib.load(model_filename)
            logging.info(f"Loaded existing ML model from '{model_filename}'.")
        else:
            logging.error(f"ML model file '{model_filename}' does not exist. Cannot update model.")
            return None

    # Train the model
    model.fit(X_train, y_train)
    logging.info("ML model training completed.")

    # Evaluate the model using cross-validation to prevent overfitting
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error')
    cv_mse = -np.mean(cv_scores)
    logging.info(f"Cross-Validation Mean Squared Error (MSE): {cv_mse:.6f}")

    # Evaluate on test data
    y_pred = model.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred)
    logging.info(f"Test Set Mean Squared Error (MSE): {test_mse:.6f}")

    # Plot feature importances
    feature_importances = model.feature_importances_
    plt.figure(figsize=(8,6))
    plt.bar(features.columns, feature_importances)
    plt.title('Feature Importances in ML Model')
    plt.xlabel('Atmospheric Conditions')
    plt.ylabel('Importance')
    plt.tight_layout()
    feature_importances_path = os.path.join(run_dir, 'feature_importances.png')
    plt.savefig(feature_importances_path)
    plt.close()
    logging.info(f"Saved feature importances plot to '{feature_importances_path}'.")

    # Save the trained model
    model_filename = os.path.join(run_dir, 'ml_model.pkl')
    joblib.dump(model, model_filename)
    logging.info(f"Trained ML model saved as '{model_filename}'.")

    return model

def main():
    """
    Main function to execute the ML optimizer workflow.
    """

    # Define base run directory
    base_run_dir = 'ml_runs'
    os.makedirs(base_run_dir, exist_ok=True)

    # Create a new run directory for the current ML training
    run_dir = create_run_directory(base_dir=base_run_dir)
    logging.info(f"Created new ML run directory: {run_dir}")

    # Collect simulation data
    logging.info("Starting data collection for ML model.")
    data = collect_simulation_data(run_dir=run_dir, num_samples=100)
    logging.info("Data collection completed.")

    # Accumulate data from all previous runs for training
    accumulated_data = accumulate_all_runs_data(base_run_dir)
    logging.info(f"Accumulated data from all runs: {len(accumulated_data)} records.")

    # Train the ML model
    logging.info("Starting ML model training.")
    model = train_ml_model(run_dir=run_dir, accumulated_data=accumulated_data, initial_training=True)
    if model is None:
        logging.error("ML model training failed. Exiting.")
        return
    logging.info("ML model training completed.")

    # Simulate real-time adjustments
    logging.info("Starting real-time adjustment simulations.")
    simulate_real_time_adjustments(run_dir=run_dir, model=model, num_adjustments=10)
    logging.info("Real-time adjustment simulations completed.")

if __name__ == "__main__":
    """
    The main entry point of the script. Initiates the ML optimizer workflow, ensuring data accumulation
    and continuous improvement of the ML model across runs without overwriting previous results.
    """
    main()

