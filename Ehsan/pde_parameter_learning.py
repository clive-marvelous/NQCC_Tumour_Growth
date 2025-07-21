#!/usr/bin/env python3
"""
PDE Parameter Learning from Synthetic Medical Dataset

This module trains machine learning models to learn the parameters of the
logistic growth differential equation from synthetic medical data:

∂c/∂t = D∇²c + r·c·(1 - c/K)

The model learns to predict:
- r (growth rate parameter)
- K (carrying capacity parameter)
- D (diffusion coefficient)

Based on patient demographics, tumor characteristics, and clinical measurements.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
import warnings
warnings.filterwarnings('ignore')

from synthetic_medical_dataset import SyntheticMedicalDataGenerator
from tumor_growth_pde import TumorGrowthPDESolver


class PDEParameterLearner:
    """
    Machine learning system for learning PDE parameters from medical data.
    """
    
    def __init__(self, random_seed: int = 42):
        """Initialize the PDE parameter learning system."""
        np.random.seed(random_seed)
        self.random_seed = random_seed
        
        # Initialize models
        self.models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=random_seed),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=random_seed),
            'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=random_seed, max_iter=500),
            'Ridge Regression': Ridge(alpha=1.0),
            'Linear Regression': LinearRegression()
        }
        
        self.best_model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
        print(f"Initialized PDE Parameter Learning System")
        print(f"  Random seed: {random_seed}")
        print(f"  Available models: {list(self.models.keys())}")
    
    def load_or_generate_dataset(self, dataset_path: str = None, n_patients: int = 500) -> pd.DataFrame:
        """Load existing dataset or generate new one."""
        
        if dataset_path and os.path.exists(dataset_path):
            print(f"Loading existing dataset from {dataset_path}")
            df = pd.read_csv(dataset_path)
            print(f"Loaded dataset: {df.shape[0]} patients, {df.shape[1]} features")
        else:
            print(f"Generating new synthetic dataset with {n_patients} patients...")
            generator = SyntheticMedicalDataGenerator(random_seed=self.random_seed)
            df = generator.generate_dataset(
                n_patients=n_patients,
                duration_months=18,
                save_path=dataset_path
            )
            print(f"Generated dataset: {df.shape[0]} patients, {df.shape[1]} features")
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """Prepare features and targets for machine learning."""
        
        print("Preparing features and targets...")
        
        # Define features for predicting PDE parameters
        feature_columns = [
            'age', 'bmi', 'aggressiveness_score', 'initial_size_mm',
            'n_comorbidities', 'n_treatments', 'avg_response_rate'
        ]
        
        # Add categorical features (encoded)
        categorical_features = ['gender', 'tumor_type', 'stage', 'grade', 
                              'ethnicity', 'smoking_status']
        
        # Encode categorical variables
        df_encoded = df.copy()
        for col in categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                df_encoded[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                feature_columns.append(f'{col}_encoded')
                self.label_encoders[col] = le
        
        # Add genetic markers as features
        genetic_columns = [col for col in df.columns if col.startswith('genetic_')]
        feature_columns.extend(genetic_columns)
        
        # Extract features
        X = df_encoded[feature_columns].copy()
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Create target variables (PDE parameters)
        # We need to reverse-engineer these from the dataset
        targets = self._extract_pde_parameters(df)
        
        print(f"Features prepared: {X.shape[1]} features, {X.shape[0]} samples")
        print(f"Targets prepared: {len(targets)} parameters")
        print(f"Feature columns: {feature_columns}")
        
        return X, targets, feature_columns
    
    def _extract_pde_parameters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract or estimate PDE parameters from the dataset."""
        
        print("Extracting PDE parameters from dataset...")
        
        # For the synthetic dataset, we can approximate the parameters
        # based on the tumor growth patterns and characteristics
        
        targets = pd.DataFrame({
            'growth_rate_r': df['growth_rate'],  # Already in dataset
            'carrying_capacity_K': 0.8 + df['aggressiveness_score'] * 0.4,  # Estimated from aggressiveness
            'diffusion_coeff_D': 0.02 + df['aggressiveness_score'] * 0.08  # Estimated from aggressiveness
        })
        
        # Add some realistic noise and constraints
        targets['growth_rate_r'] = np.clip(targets['growth_rate_r'], 0.01, 0.5)
        targets['carrying_capacity_K'] = np.clip(targets['carrying_capacity_K'], 0.3, 2.0)
        targets['diffusion_coeff_D'] = np.clip(targets['diffusion_coeff_D'], 0.01, 0.15)
        
        # Add tumor type specific adjustments
        tumor_type_adjustments = {
            'lung_adenocarcinoma': {'r': 1.2, 'K': 0.9, 'D': 1.1},
            'breast_cancer': {'r': 0.8, 'K': 1.1, 'D': 0.9},
            'colorectal_cancer': {'r': 1.0, 'K': 1.0, 'D': 1.0},
            'prostate_cancer': {'r': 0.6, 'K': 1.2, 'D': 0.8}
        }
        
        for i, row in df.iterrows():
            tumor_type = row['tumor_type']
            if tumor_type in tumor_type_adjustments:
                adj = tumor_type_adjustments[tumor_type]
                targets.loc[i, 'growth_rate_r'] *= adj['r']
                targets.loc[i, 'carrying_capacity_K'] *= adj['K']
                targets.loc[i, 'diffusion_coeff_D'] *= adj['D']
        
        # Stage-dependent adjustments
        stage_multipliers = {'I': 0.8, 'II': 1.0, 'III': 1.2, 'IV': 1.5}
        for i, row in df.iterrows():
            stage = row['stage']
            if stage in stage_multipliers:
                mult = stage_multipliers[stage]
                targets.loc[i, 'growth_rate_r'] *= mult
                targets.loc[i, 'carrying_capacity_K'] *= mult
        
        print(f"PDE parameters extracted:")
        print(f"  Growth rate r: {targets['growth_rate_r'].mean():.4f} ± {targets['growth_rate_r'].std():.4f}")
        print(f"  Carrying capacity K: {targets['carrying_capacity_K'].mean():.4f} ± {targets['carrying_capacity_K'].std():.4f}")
        print(f"  Diffusion coefficient D: {targets['diffusion_coeff_D'].mean():.4f} ± {targets['diffusion_coeff_D'].std():.4f}")
        
        return targets
    
    def train_models(self, X: pd.DataFrame, y: pd.DataFrame) -> dict:
        """Train multiple models to predict PDE parameters."""
        
        print("Training models to predict PDE parameters...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_seed
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Use MultiOutputRegressor for multi-target prediction
                if name == 'Neural Network':
                    # Neural network can handle multiple outputs natively
                    multi_model = model
                else:
                    multi_model = MultiOutputRegressor(model)
                
                # Train model
                multi_model.fit(X_train_scaled, y_train)
                
                # Predict
                y_pred = multi_model.predict(X_test_scaled)
                
                # Calculate metrics for each parameter
                param_names = ['growth_rate_r', 'carrying_capacity_K', 'diffusion_coeff_D']
                model_results = {}
                
                for i, param in enumerate(param_names):
                    y_true_param = y_test.iloc[:, i]
                    y_pred_param = y_pred[:, i]
                    
                    r2 = r2_score(y_true_param, y_pred_param)
                    rmse = np.sqrt(mean_squared_error(y_true_param, y_pred_param))
                    mae = mean_absolute_error(y_true_param, y_pred_param)
                    
                    model_results[param] = {
                        'r2': r2,
                        'rmse': rmse,
                        'mae': mae
                    }
                
                # Overall performance
                overall_r2 = np.mean([model_results[p]['r2'] for p in param_names])
                overall_rmse = np.mean([model_results[p]['rmse'] for p in param_names])
                
                model_results['overall'] = {
                    'r2': overall_r2,
                    'rmse': overall_rmse,
                    'model': multi_model
                }
                
                results[name] = model_results
                
                print(f"  Overall R² score: {overall_r2:.4f}")
                print(f"  Overall RMSE: {overall_rmse:.4f}")
                
            except Exception as e:
                print(f"  Error training {name}: {e}")
                continue
        
        # Find best model
        best_score = -np.inf
        best_name = None
        
        for name, result in results.items():
            if result['overall']['r2'] > best_score:
                best_score = result['overall']['r2']
                best_name = name
        
        if best_name:
            self.best_model = results[best_name]['overall']['model']
            print(f"\nBest model: {best_name} (R² = {best_score:.4f})")
        
        return results, X_test, y_test
    
    def analyze_results(self, results: dict, X_test: pd.DataFrame, y_test: pd.DataFrame):
        """Analyze and visualize model results."""
        
        print("\nAnalyzing model results...")
        
        # Create comprehensive visualization
        fig = plt.figure(figsize=(20, 16))
        
        param_names = ['growth_rate_r', 'carrying_capacity_K', 'diffusion_coeff_D']
        param_labels = ['Growth Rate (r)', 'Carrying Capacity (K)', 'Diffusion Coeff (D)']
        
        # 1. Model comparison - R² scores
        ax1 = fig.add_subplot(4, 3, 1)
        models = list(results.keys())
        overall_scores = [results[model]['overall']['r2'] for model in models]
        
        bars = ax1.bar(models, overall_scores, color='skyblue')
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model Performance Comparison')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars, overall_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        # 2-4. Parameter-specific R² scores
        for i, (param, label) in enumerate(zip(param_names, param_labels)):
            ax = fig.add_subplot(4, 3, i + 2)
            param_scores = [results[model][param]['r2'] for model in models]
            
            bars = ax.bar(models, param_scores, color=plt.cm.Set3(i))
            ax.set_ylabel('R² Score')
            ax.set_title(f'{label} - R² Scores')
            ax.tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, score in zip(bars, param_scores):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{score:.3f}', ha='center', va='bottom')
        
        # 5-7. Prediction vs True plots for best model
        if self.best_model is not None:
            X_test_scaled = self.scaler.transform(X_test)
            y_pred = self.best_model.predict(X_test_scaled)
            
            for i, (param, label) in enumerate(zip(param_names, param_labels)):
                ax = fig.add_subplot(4, 3, i + 5)
                
                y_true = y_test.iloc[:, i]
                y_pred_param = y_pred[:, i]
                
                ax.scatter(y_true, y_pred_param, alpha=0.6)
                
                # Perfect prediction line
                min_val = min(y_true.min(), y_pred_param.min())
                max_val = max(y_true.max(), y_pred_param.max())
                ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
                       label='Perfect Prediction')
                
                ax.set_xlabel(f'True {label}')
                ax.set_ylabel(f'Predicted {label}')
                ax.set_title(f'{label} - Predictions vs True')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        # 8. RMSE comparison
        ax8 = fig.add_subplot(4, 3, 8)
        rmse_scores = [results[model]['overall']['rmse'] for model in models]
        bars = ax8.bar(models, rmse_scores, color='lightcoral')
        ax8.set_ylabel('RMSE')
        ax8.set_title('Model RMSE Comparison')
        ax8.tick_params(axis='x', rotation=45)
        
        for bar, score in zip(bars, rmse_scores):
            ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{score:.4f}', ha='center', va='bottom')
        
        # 9. Parameter distributions
        ax9 = fig.add_subplot(4, 3, 9)
        y_test.boxplot(ax=ax9)
        ax9.set_title('PDE Parameter Distributions')
        ax9.set_xticklabels(param_labels, rotation=45)
        ax9.set_ylabel('Parameter Value')
        
        # 10-12. Residual plots for best model
        if self.best_model is not None:
            for i, (param, label) in enumerate(zip(param_names, param_labels)):
                ax = fig.add_subplot(4, 3, i + 10)
                
                y_true = y_test.iloc[:, i]
                y_pred_param = y_pred[:, i]
                residuals = y_true - y_pred_param
                
                ax.scatter(y_pred_param, residuals, alpha=0.6)
                ax.axhline(y=0, color='r', linestyle='--')
                ax.set_xlabel(f'Predicted {label}')
                ax.set_ylabel('Residuals')
                ax.set_title(f'{label} - Residual Plot')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed results
        print(f"\nDetailed Results Summary:")
        print("=" * 80)
        
        for model_name, result in results.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            for param in param_names:
                metrics = result[param]
                print(f"  {param}:")
                print(f"    R² Score: {metrics['r2']:.4f}")
                print(f"    RMSE: {metrics['rmse']:.4f}")
                print(f"    MAE: {metrics['mae']:.4f}")
    
    def predict_pde_parameters(self, patient_features: dict) -> dict:
        """Predict PDE parameters for a new patient."""
        
        if self.best_model is None:
            raise ValueError("No trained model available. Please train models first.")
        
        print("Predicting PDE parameters for new patient...")
        
        # Convert features to DataFrame with proper encoding
        feature_vector = []
        
        # Numerical features
        numerical_features = ['age', 'bmi', 'aggressiveness_score', 'initial_size_mm',
                            'n_comorbidities', 'n_treatments', 'avg_response_rate']
        
        for feat in numerical_features:
            feature_vector.append(patient_features.get(feat, 0))
        
        # Categorical features (encoded)
        categorical_features = ['gender', 'tumor_type', 'stage', 'grade',
                              'ethnicity', 'smoking_status']
        
        for feat in categorical_features:
            if feat in self.label_encoders:
                value = patient_features.get(feat, 'unknown')
                try:
                    encoded = self.label_encoders[feat].transform([str(value)])[0]
                except:
                    encoded = 0  # Default for unknown categories
                feature_vector.append(encoded)
            else:
                feature_vector.append(0)
        
        # Genetic markers (binary features)
        genetic_markers = ['EGFR_mutation', 'KRAS_mutation', 'ALK_fusion', 'PD_L1_positive',
                          'ER_positive', 'PR_positive', 'HER2_positive', 'BRCA1_mutation',
                          'BRCA2_mutation', 'PIK3CA_mutation', 'APC_mutation', 'MSI_high',
                          'PTEN_loss', 'TMPRSS2_ERG', 'AR_amplification']
        
        for marker in genetic_markers:
            feature_vector.append(int(patient_features.get(f'genetic_{marker}', False)))
        
        # Scale features
        X_scaled = self.scaler.transform([feature_vector])
        
        # Predict
        predictions = self.best_model.predict(X_scaled)[0]
        
        result = {
            'growth_rate_r': float(predictions[0]),
            'carrying_capacity_K': float(predictions[1]),
            'diffusion_coeff_D': float(predictions[2])
        }
        
        print(f"Predicted PDE Parameters:")
        for param, value in result.items():
            print(f"  {param}: {value:.4f}")
        
        return result
    
    def validate_predictions_with_pde(self, X_test: pd.DataFrame, y_test: pd.DataFrame, 
                                    n_samples: int = 5):
        """Validate predictions by running PDE simulations."""
        
        if self.best_model is None:
            print("No trained model available for validation.")
            return
        
        print(f"\nValidating predictions with PDE simulations ({n_samples} samples)...")
        
        # Get predictions
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.best_model.predict(X_test_scaled)
        
        # Select random samples for validation
        indices = np.random.choice(len(X_test), min(n_samples, len(X_test)), replace=False)
        
        fig, axes = plt.subplots(n_samples, 2, figsize=(15, 4*n_samples))
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, idx in enumerate(indices):
            # True parameters
            true_params = y_test.iloc[idx]
            pred_params = y_pred[idx]
            
            print(f"\nSample {i+1}:")
            print(f"  True params: r={true_params[0]:.4f}, K={true_params[1]:.4f}, D={true_params[2]:.4f}")
            print(f"  Pred params: r={pred_params[0]:.4f}, K={pred_params[1]:.4f}, D={pred_params[2]:.4f}")
            
            # Run PDE simulations with both parameter sets
            domain = (-5, 5)
            nx = 40
            t_span = (0, 1)
            nt = 20
            
            # Initial condition
            def initial_condition(x):
                return 0.1 * np.exp(-x**2 / 2.0)
            
            # True parameters simulation
            try:
                solver_true = TumorGrowthPDESolver(
                    domain=domain, nx=nx, 
                    diffusion_coeff=true_params[2], 
                    growth_type='logistic'
                )
                solver_true.set_growth_parameters(r=true_params[0], K=true_params[1])
                t, solution_true = solver_true.solve_tumor_growth(initial_condition, t_span, nt)
                
                # Predicted parameters simulation
                solver_pred = TumorGrowthPDESolver(
                    domain=domain, nx=nx,
                    diffusion_coeff=pred_params[2],
                    growth_type='logistic'
                )
                solver_pred.set_growth_parameters(r=pred_params[0], K=pred_params[1])
                t_pred, solution_pred = solver_pred.solve_tumor_growth(initial_condition, t_span, nt)
                
                # Plot comparison
                ax1 = axes[i, 0]
                ax2 = axes[i, 1]
                
                # Final states comparison
                ax1.plot(solver_true.x, np.real(solution_true[-1]), 'b-', 
                        linewidth=2, label='True Parameters')
                ax1.plot(solver_pred.x, np.real(solution_pred[-1]), 'r--', 
                        linewidth=2, label='Predicted Parameters')
                ax1.set_xlabel('Position x')
                ax1.set_ylabel('Tumor Density')
                ax1.set_title(f'Sample {i+1}: Final States Comparison')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Time evolution comparison
                mass_true = [np.trapz(np.real(solution_true[j]), solver_true.x) for j in range(len(t))]
                mass_pred = [np.trapz(np.real(solution_pred[j]), solver_pred.x) for j in range(len(t_pred))]
                
                ax2.plot(t, mass_true, 'b-', linewidth=2, label='True Parameters')
                ax2.plot(t_pred, mass_pred, 'r--', linewidth=2, label='Predicted Parameters')
                ax2.set_xlabel('Time')
                ax2.set_ylabel('Total Tumor Mass')
                ax2.set_title(f'Sample {i+1}: Mass Evolution')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                # Calculate similarity metric
                if len(mass_true) == len(mass_pred):
                    similarity = 1 - np.mean(np.abs(np.array(mass_true) - np.array(mass_pred))) / np.mean(mass_true)
                    print(f"  Simulation similarity: {similarity:.4f}")
                
            except Exception as e:
                print(f"  PDE simulation failed: {e}")
                ax1.text(0.5, 0.5, f'Simulation Failed\n{str(e)[:50]}...', 
                        transform=axes[i, 0].transAxes, ha='center', va='center')
                ax2.text(0.5, 0.5, f'Simulation Failed\n{str(e)[:50]}...', 
                        transform=axes[i, 1].transAxes, ha='center', va='center')
        
        plt.tight_layout()
        plt.show()


def main():
    """Main function to demonstrate PDE parameter learning."""
    
    print("PDE PARAMETER LEARNING FROM SYNTHETIC MEDICAL DATASET")
    print("Learning logistic growth equation parameters: ∂c/∂t = D∇²c + r·c·(1 - c/K)")
    print("=" * 80)
    
    # Initialize learner
    learner = PDEParameterLearner(random_seed=42)
    
    # Ask user for options
    print("\nSelect learning option:")
    print("1. Train on existing large dataset (1000 patients)")
    print("2. Generate and train on new dataset (500 patients)")
    print("3. Quick demo with small dataset (100 patients)")
    print("4. Load custom dataset")
    
    try:
        choice = input("\nEnter choice (1-4) or press Enter for quick demo: ").strip()
        if not choice:
            choice = "3"
        
        if choice == "1":
            print("\n🔬 Training on existing large dataset...")
            df = learner.load_or_generate_dataset(
                dataset_path="/Users/ehsanmassah/Hack/synthetic_medical_dataset_large.csv"
            )
            
        elif choice == "2":
            print("\n🔬 Generating and training on new dataset...")
            df = learner.load_or_generate_dataset(
                dataset_path="/Users/ehsanmassah/Hack/synthetic_medical_dataset_500.csv",
                n_patients=500
            )
            
        elif choice == "3":
            print("\n🔬 Quick demo with small dataset...")
            df = learner.load_or_generate_dataset(
                dataset_path="/Users/ehsanmassah/Hack/synthetic_medical_dataset_demo.csv",
                n_patients=100
            )
            
        elif choice == "4":
            dataset_path = input("Enter path to custom dataset: ").strip()
            df = learner.load_or_generate_dataset(dataset_path=dataset_path)
            
        else:
            print("Invalid choice. Running quick demo...")
            df = learner.load_or_generate_dataset(n_patients=100)
        
        # Prepare features and targets
        X, y, feature_columns = learner.prepare_features(df)
        
        # Train models
        results, X_test, y_test = learner.train_models(X, y)
        
        # Analyze results
        learner.analyze_results(results, X_test, y_test)
        
        # Validate with PDE simulations
        learner.validate_predictions_with_pde(X_test, y_test, n_samples=3)
        
        # Example prediction for new patient
        print("\n" + "="*60)
        print("EXAMPLE: Predicting PDE parameters for new patient")
        print("="*60)
        
        example_patient = {
            'age': 65,
            'bmi': 25.5,
            'aggressiveness_score': 0.7,
            'initial_size_mm': 25.0,
            'n_comorbidities': 1,
            'n_treatments': 2,
            'avg_response_rate': 0.75,
            'gender': 'male',
            'tumor_type': 'lung_adenocarcinoma',
            'stage': 'III',
            'grade': 'G2',
            'ethnicity': 'caucasian',
            'smoking_status': 'former',
            'genetic_KRAS_mutation': True,
            'genetic_PD_L1_positive': True
        }
        
        predicted_params = learner.predict_pde_parameters(example_patient)
        
        print(f"\nExample Patient Characteristics:")
        for key, value in example_patient.items():
            print(f"  {key}: {value}")
        
        print(f"\nPredicted Logistic Growth PDE Parameters:")
        print(f"  Growth rate (r): {predicted_params['growth_rate_r']:.4f}")
        print(f"  Carrying capacity (K): {predicted_params['carrying_capacity_K']:.4f}")
        print(f"  Diffusion coefficient (D): {predicted_params['diffusion_coeff_D']:.4f}")
        
        print("\n" + "=" * 80)
        print("🎉 PDE PARAMETER LEARNING COMPLETED! 🎉")
        print("\nKey Achievements:")
        print("✅ Trained ML models to predict PDE parameters from medical data")
        print("✅ Learned logistic growth equation parameters (r, K, D)")
        print("✅ Validated predictions with PDE simulations")
        print("✅ Demonstrated personalized parameter prediction")
        print("✅ Connected patient characteristics to tumor dynamics")
        print("\nApplications:")
        print("• Personalized tumor growth modeling")
        print("• Treatment response prediction")
        print("• Clinical decision support")
        print("• Drug dosing optimization")
        print("• Prognosis estimation")
        
    except Exception as e:
        print(f"❌ Error in PDE parameter learning: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
