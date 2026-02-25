import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Generate sample data
def generate_data(n_samples=100):
    np.random.seed(42)
    X = np.random.rand(n_samples, 1) * 10
    y = 3 * X + 5 + np.random.randn(n_samples, 1) * 2
    return X, y

# Split data into training and testing sets
def split_data(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=42)

# Train the model
def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

# Evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return mse, r2, y_pred

# Main execution
if __name__ == "__main__":
    print("=" * 50)
    print("Machine Learning Pipeline Demo")
    print("=" * 50)
    
    # Generate data
    print("\n1. Generating synthetic data...")
    X, y = generate_data(100)
    print(f"   Generated {len(X)} samples")
    
    # Split data
    print("\n2. Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train model
    print("\n3. Training Linear Regression model...")
    model = train_model(X_train, y_train)
    print(f"   Model trained successfully!")
    print(f"   Coefficient: {model.coef_[0][0]:.4f}")
    print(f"   Intercept: {model.intercept_[0]:.4f}")
    
    # Evaluate model
    print("\n4. Evaluating model performance...")
    mse, r2, y_pred = evaluate_model(model, X_test, y_test)
    print(f"   Mean Squared Error: {mse:.4f}")
    print(f"   R2 Score: {r2:.4f}")
    
    # Summary
    print("\n" + "=" * 50)
    print("Pipeline completed successfully!")
    print("=" * 50)
