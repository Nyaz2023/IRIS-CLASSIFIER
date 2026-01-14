

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def create_output_directory():
    """Create outputs directory if it doesn't exist"""
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
        print("✓ Created 'outputs/' directory")


def load_and_explore_data():
    """Load the Iris dataset and perform initial exploration"""
    print("=" * 70)
    print("STEP 1: LOADING AND EXPLORING THE IRIS DATASET")
    print("=" * 70)
    
    # Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    print("\nFeature names:", iris.feature_names)
    print("Target names:", iris.target_names)
    
    # Create DataFrame for exploration
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = y
    
    print("\n--- Dataset Overview ---")
    print(df.head())
    
    print("\n--- Dataset Statistics ---")
    print(df.describe())
    
    print("\n--- Class Distribution ---")
    print(df['species'].value_counts())
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    
    return X, y, iris


def split_dataset(X, y):
    """Split data into training and test sets"""
    print("\n" + "=" * 70)
    print("STEP 2: SPLITTING DATA INTO TRAINING AND TEST SETS")
    print("=" * 70)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTraining set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression model"""
    print("\n" + "=" * 70)
    print("TRAINING MODEL 1: LOGISTIC REGRESSION")
    print("=" * 70)
    
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    
    print("✓ Logistic Regression model trained successfully!")
    
    return model


def train_decision_tree(X_train, y_train):
    """Train Decision Tree Classifier"""
    print("\n" + "=" * 70)
    print("TRAINING MODEL 2: DECISION TREE CLASSIFIER")
    print("=" * 70)
    
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    print("✓ Decision Tree model trained successfully!")
    
    return model


def make_predictions(model, X_test, y_test, iris):
    """Make predictions and display sample results"""
    y_pred = model.predict(X_test)
    
    print("\n--- Sample Predictions (First 10) ---")
    print(f"Predicted: {y_pred[:10]}")
    print(f"Actual   : {y_test[:10]}")
    
    # Convert to species names
    predicted_species = iris.target_names[y_pred[:10]]
    true_species = iris.target_names[y_test[:10]]
    
    print(f"\nPredicted species: {predicted_species}")
    print(f"True species     : {true_species}")
    
    return y_pred


def evaluate_model(y_test, y_pred, iris, model_name):
    """Evaluate model performance and display metrics"""
    print(f"\n{'=' * 70}")
    print(f"EVALUATING {model_name.upper()}")
    print(f"{'=' * 70}")
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n{model_name} Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    
    # Display classification report
    print(f"\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    
    # Display confusion matrix (text format)
    cm = confusion_matrix(y_test, y_pred)
    print(f"--- Confusion Matrix ---")
    print(cm)
    
    return accuracy, cm


def save_confusion_matrix(cm, iris, model_name, filename):
    """Save confusion matrix as PNG image"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=iris.target_names, 
        yticklabels=iris.target_names,
        cbar_kws={'label': 'Number of Samples'},
        square=True
    )
    plt.xlabel('Predicted', fontsize=12, fontweight='bold')
    plt.ylabel('Actual', fontsize=12, fontweight='bold')
    plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filepath = os.path.join('outputs', filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to: {filepath}")
    plt.close()


def visualize_decision_tree(model, iris):
    """Visualize and save decision tree structure"""
    print("\n--- Visualizing Decision Tree ---")
    
    plt.figure(figsize=(20, 12))
    plot_tree(
        model, 
        feature_names=iris.feature_names, 
        class_names=iris.target_names, 
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.title('Decision Tree Structure', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    filepath = os.path.join('outputs', 'decision_tree_visualization.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Decision tree visualization saved to: {filepath}")
    plt.close()


def save_model(model, filename):
    """Save trained model using joblib"""
    filepath = os.path.join('outputs', filename)
    joblib.dump(model, filepath)
    print(f"✓ Model saved to: {filepath}")


def display_feature_importance(model, iris):
    """Display feature importance for Decision Tree"""
    print("\n--- Feature Importance ---")
    
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': iris.feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance_df)
    
    # Save feature importance plot
    plt.figure(figsize=(10, 6))
    plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
    plt.xlabel('Importance', fontsize=12, fontweight='bold')
    plt.ylabel('Feature', fontsize=12, fontweight='bold')
    plt.title('Feature Importance in Decision Tree', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    filepath = os.path.join('outputs', 'feature_importance.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance plot saved to: {filepath}")
    plt.close()


def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print("IRIS FLOWER CLASSIFICATION - MACHINE LEARNING PROJECT")
    print("=" * 70)
    
    # Create output directory
    create_output_directory()
    
    # Load and explore data
    X, y, iris = load_and_explore_data()
    
    # Split data
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    
    print("\n" + "=" * 70)
    print("TRAINING MODELS")
    print("=" * 70)
    
    # =====================================================================
    # MODEL 1: LOGISTIC REGRESSION
    # =====================================================================
    lr_model = train_logistic_regression(X_train, y_train)
    
    print("\n--- Making Predictions with Logistic Regression ---")
    y_pred_lr = make_predictions(lr_model, X_test, y_test, iris)
    
    lr_accuracy, lr_cm = evaluate_model(y_test, y_pred_lr, iris, "Logistic Regression")
    
    # Save confusion matrix
    save_confusion_matrix(lr_cm, iris, "Logistic Regression", "logistic_regression_confusion_matrix.png")
    
    # Save model
    save_model(lr_model, "logistic_regression_model.pkl")
    
    # =====================================================================
    # MODEL 2: DECISION TREE
    # =====================================================================
    dt_model = train_decision_tree(X_train, y_train)
    
    print("\n--- Making Predictions with Decision Tree ---")
    y_pred_dt = make_predictions(dt_model, X_test, y_test, iris)
    
    dt_accuracy, dt_cm = evaluate_model(y_test, y_pred_dt, iris, "Decision Tree")
    
    # Save confusion matrix
    save_confusion_matrix(dt_cm, iris, "Decision Tree", "decision_tree_confusion_matrix.png")
    
    # Visualize decision tree
    visualize_decision_tree(dt_model, iris)
    
    # Display feature importance
    display_feature_importance(dt_model, iris)
    
    # Save model
    save_model(dt_model, "decision_tree_model.pkl")
    
    # FINAL SUMMARY

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - FINAL SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Model':<25} {'Accuracy':<15} {'Performance'}")
    print("-" * 70)
    print(f"{'Logistic Regression':<25} {lr_accuracy:.4f} ({lr_accuracy*100:.2f}%)    {'Excellent' if lr_accuracy > 0.95 else 'Good'}")
    print(f"{'Decision Tree':<25} {dt_accuracy:.4f} ({dt_accuracy*100:.2f}%)    {'Excellent' if dt_accuracy > 0.95 else 'Good'}")
    
    print(f"\n{'Saved Files in outputs/'}")
    print("-" * 70)
    print("1. logistic_regression_confusion_matrix.png")
    print("2. logistic_regression_model.pkl")
    print("3. decision_tree_confusion_matrix.png")
    print("4. decision_tree_model.pkl")
    print("5. decision_tree_visualization.png")
    print("6. feature_importance.png")
    
    print("\n" + "=" * 70)
    print("PROJECT SUCCESSFULLY COMPLETED!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

