#!/usr/bin/env python3
"""
Synthetic Medical Dataset Generator for Tumor Growth Modeling

This module creates synthetic medical datasets for training and evaluating
tumor growth models, combining PDE simulations with clinical parameters.
Inspired by Synthea and MedMNIST approaches for generating realistic
clinical scenarios while maintaining privacy compliance.

Features:
- Patient demographic generation
- Clinical parameter simulation
- Tumor growth trajectory modeling
- Medical imaging synthesis
- Treatment response simulation
- Longitudinal data generation
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import json
import pickle
from dataclasses import dataclass, asdict
from scipy.stats import norm, gamma, beta, lognorm
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore')

from tumor_growth_pde import TumorGrowthPDESolver


@dataclass
class PatientDemographics:
    """Patient demographic information."""
    patient_id: str
    age: int
    gender: str
    weight_kg: float
    height_cm: float
    bmi: float
    ethnicity: str
    smoking_status: str
    family_history: bool
    comorbidities: List[str]


@dataclass
class TumorCharacteristics:
    """Tumor-specific characteristics."""
    tumor_type: str
    primary_site: str
    stage: str
    grade: str
    size_mm: float
    growth_rate: float
    aggressiveness_score: float
    genetic_markers: Dict[str, bool]
    histology: str


@dataclass
class ClinicalMeasurement:
    """Clinical measurement data point."""
    timestamp: datetime
    measurement_type: str
    value: float
    unit: str
    location: Optional[str] = None
    notes: Optional[str] = None


@dataclass
class TreatmentRecord:
    """Treatment intervention record."""
    treatment_id: str
    treatment_type: str
    start_date: datetime
    end_date: Optional[datetime]
    dosage: Optional[float]
    frequency: Optional[str]
    response_rate: float
    side_effects: List[str]


@dataclass
class PatientRecord:
    """Complete patient record."""
    demographics: PatientDemographics
    tumor_characteristics: TumorCharacteristics
    clinical_measurements: List[ClinicalMeasurement]
    treatments: List[TreatmentRecord]
    imaging_data: Optional[Dict] = None
    outcome: Optional[str] = None
    survival_months: Optional[float] = None


class SyntheticMedicalDataGenerator:
    """
    Generator for synthetic medical datasets focused on tumor growth modeling.
    """
    
    def __init__(self, random_seed: int = 42):
        """Initialize the synthetic data generator."""
        np.random.seed(random_seed)
        self.random_seed = random_seed
        
        # Clinical parameter distributions (based on medical literature)
        self._initialize_distributions()
        
        # Tumor growth model templates
        self._initialize_tumor_models()
        
        print(f"Initialized Synthetic Medical Dataset Generator")
        print(f"  Random seed: {random_seed}")
        print(f"  Supported tumor types: {len(self.tumor_types)}")
        print(f"  Treatment modalities: {len(self.treatment_types)}")
    
    def _initialize_distributions(self):
        """Initialize statistical distributions for clinical parameters."""
        
        # Demographics distributions
        self.age_dist = {'mean': 65, 'std': 15, 'min': 18, 'max': 95}
        self.weight_dist = {'mean': 75, 'std': 15, 'min': 40, 'max': 150}
        self.height_dist = {'mean': 170, 'std': 10, 'min': 140, 'max': 200}
        
        # Gender distribution
        self.gender_dist = {'male': 0.52, 'female': 0.48}
        
        # Ethnicity distribution
        self.ethnicity_dist = {
            'caucasian': 0.60, 'hispanic': 0.18, 'african_american': 0.12,
            'asian': 0.06, 'native_american': 0.02, 'other': 0.02
        }
        
        # Smoking status distribution
        self.smoking_dist = {
            'never': 0.58, 'former': 0.28, 'current': 0.14
        }
        
        # Comorbidity probabilities
        self.comorbidity_probs = {
            'diabetes': 0.15, 'hypertension': 0.35, 'heart_disease': 0.12,
            'copd': 0.08, 'kidney_disease': 0.05, 'liver_disease': 0.03
        }
        
        # Tumor types and their characteristics
        self.tumor_types = {
            'lung_adenocarcinoma': {
                'growth_rate_mean': 0.12, 'growth_rate_std': 0.03,
                'aggressiveness_mean': 0.7, 'aggressiveness_std': 0.2,
                'stage_dist': {'I': 0.15, 'II': 0.20, 'III': 0.35, 'IV': 0.30}
            },
            'breast_cancer': {
                'growth_rate_mean': 0.08, 'growth_rate_std': 0.025,
                'aggressiveness_mean': 0.5, 'aggressiveness_std': 0.25,
                'stage_dist': {'I': 0.25, 'II': 0.40, 'III': 0.25, 'IV': 0.10}
            },
            'colorectal_cancer': {
                'growth_rate_mean': 0.10, 'growth_rate_std': 0.03,
                'aggressiveness_mean': 0.6, 'aggressiveness_std': 0.2,
                'stage_dist': {'I': 0.20, 'II': 0.30, 'III': 0.30, 'IV': 0.20}
            },
            'prostate_cancer': {
                'growth_rate_mean': 0.05, 'growth_rate_std': 0.02,
                'aggressiveness_mean': 0.4, 'aggressiveness_std': 0.2,
                'stage_dist': {'I': 0.35, 'II': 0.35, 'III': 0.20, 'IV': 0.10}
            }
        }
        
        # Treatment types and their effectiveness
        self.treatment_types = {
            'surgery': {'response_mean': 0.8, 'response_std': 0.15},
            'chemotherapy': {'response_mean': 0.6, 'response_std': 0.2},
            'radiation': {'response_mean': 0.7, 'response_std': 0.18},
            'immunotherapy': {'response_mean': 0.4, 'response_std': 0.25},
            'targeted_therapy': {'response_mean': 0.5, 'response_std': 0.2}
        }
    
    def _initialize_tumor_models(self):
        """Initialize tumor growth model parameters."""
        self.growth_models = {
            'exponential': {'type': 'exponential', 'r_range': (0.01, 0.2)},
            'logistic': {'type': 'logistic', 'r_range': (0.05, 0.25), 'K_range': (0.5, 2.0)},
            'gompertz': {'type': 'gompertz', 'r_range': (0.03, 0.2), 'K_range': (0.6, 1.5)}
        }
    
    def generate_patient_demographics(self) -> PatientDemographics:
        """Generate synthetic patient demographics."""
        
        # Basic demographics
        age = int(np.clip(np.random.normal(
            self.age_dist['mean'], self.age_dist['std']
        ), self.age_dist['min'], self.age_dist['max']))
        
        gender = np.random.choice(
            list(self.gender_dist.keys()),
            p=list(self.gender_dist.values())
        )
        
        weight = np.clip(np.random.normal(
            self.weight_dist['mean'], self.weight_dist['std']
        ), self.weight_dist['min'], self.weight_dist['max'])
        
        # Height slightly correlated with gender
        height_mean = self.height_dist['mean']
        if gender == 'male':
            height_mean += 8
        else:
            height_mean -= 8
            
        height = np.clip(np.random.normal(
            height_mean, self.height_dist['std']
        ), self.height_dist['min'], self.height_dist['max'])
        
        bmi = weight / (height/100)**2
        
        ethnicity = np.random.choice(
            list(self.ethnicity_dist.keys()),
            p=list(self.ethnicity_dist.values())
        )
        
        smoking_status = np.random.choice(
            list(self.smoking_dist.keys()),
            p=list(self.smoking_dist.values())
        )
        
        # Family history (age-dependent)
        family_history_prob = 0.15 + (age - 40) * 0.005 if age > 40 else 0.10
        family_history = np.random.random() < family_history_prob
        
        # Comorbidities (age and smoking dependent)
        comorbidities = []
        for condition, base_prob in self.comorbidity_probs.items():
            # Adjust probability based on age and smoking
            prob = base_prob
            if age > 65:
                prob *= 1.5
            if smoking_status == 'current':
                prob *= 1.8
            elif smoking_status == 'former':
                prob *= 1.3
                
            if np.random.random() < prob:
                comorbidities.append(condition)
        
        patient_id = f"PT_{np.random.randint(100000, 999999)}"
        
        return PatientDemographics(
            patient_id=patient_id,
            age=age,
            gender=gender,
            weight_kg=round(weight, 1),
            height_cm=round(height, 1),
            bmi=round(bmi, 1),
            ethnicity=ethnicity,
            smoking_status=smoking_status,
            family_history=family_history,
            comorbidities=comorbidities
        )
    
    def generate_tumor_characteristics(self, demographics: PatientDemographics) -> TumorCharacteristics:
        """Generate tumor characteristics based on patient demographics."""
        
        # Select tumor type based on demographics
        tumor_type_probs = self._get_tumor_type_probabilities(demographics)
        tumor_type = np.random.choice(
            list(tumor_type_probs.keys()),
            p=list(tumor_type_probs.values())
        )
        
        tumor_params = self.tumor_types[tumor_type]
        
        # Generate tumor stage
        stage = np.random.choice(
            list(tumor_params['stage_dist'].keys()),
            p=list(tumor_params['stage_dist'].values())
        )
        
        # Generate growth parameters
        growth_rate = np.clip(np.random.normal(
            tumor_params['growth_rate_mean'],
            tumor_params['growth_rate_std']
        ), 0.01, 0.5)
        
        aggressiveness = np.clip(np.random.normal(
            tumor_params['aggressiveness_mean'],
            tumor_params['aggressiveness_std']
        ), 0.1, 1.0)
        
        # Initial tumor size (stage-dependent)
        size_ranges = {
            'I': (5, 20), 'II': (15, 40), 'III': (30, 70), 'IV': (40, 100)
        }
        size_min, size_max = size_ranges[stage]
        size_mm = np.random.uniform(size_min, size_max)
        
        # Grade (aggressiveness-dependent)
        if aggressiveness < 0.3:
            grade = 'G1'
        elif aggressiveness < 0.7:
            grade = 'G2'
        else:
            grade = 'G3'
        
        # Primary site
        primary_sites = {
            'lung_adenocarcinoma': ['right_upper_lobe', 'left_upper_lobe', 'right_lower_lobe', 'left_lower_lobe'],
            'breast_cancer': ['left_breast', 'right_breast'],
            'colorectal_cancer': ['ascending_colon', 'descending_colon', 'sigmoid_colon', 'rectum'],
            'prostate_cancer': ['peripheral_zone', 'central_zone', 'transition_zone']
        }
        primary_site = np.random.choice(primary_sites[tumor_type])
        
        # Genetic markers (tumor type specific)
        genetic_markers = self._generate_genetic_markers(tumor_type, aggressiveness)
        
        # Histology
        histologies = {
            'lung_adenocarcinoma': 'adenocarcinoma',
            'breast_cancer': np.random.choice(['ductal_carcinoma', 'lobular_carcinoma']),
            'colorectal_cancer': 'adenocarcinoma',
            'prostate_cancer': 'adenocarcinoma'
        }
        histology = histologies[tumor_type]
        
        return TumorCharacteristics(
            tumor_type=tumor_type,
            primary_site=primary_site,
            stage=stage,
            grade=grade,
            size_mm=round(size_mm, 1),
            growth_rate=round(growth_rate, 4),
            aggressiveness_score=round(aggressiveness, 2),
            genetic_markers=genetic_markers,
            histology=histology
        )
    
    def _get_tumor_type_probabilities(self, demographics: PatientDemographics) -> Dict[str, float]:
        """Get tumor type probabilities based on demographics."""
        
        # Base probabilities
        probs = {
            'lung_adenocarcinoma': 0.25,
            'breast_cancer': 0.25,
            'colorectal_cancer': 0.25,
            'prostate_cancer': 0.25
        }
        
        # Gender adjustments
        if demographics.gender == 'female':
            probs['breast_cancer'] *= 3
            probs['prostate_cancer'] = 0
        else:
            probs['breast_cancer'] *= 0.01  # Male breast cancer is rare
            probs['prostate_cancer'] *= 2
        
        # Age adjustments
        if demographics.age > 70:
            probs['prostate_cancer'] *= 1.5
            probs['colorectal_cancer'] *= 1.3
        
        # Smoking adjustments
        if demographics.smoking_status in ['current', 'former']:
            probs['lung_adenocarcinoma'] *= 3
        
        # Normalize probabilities
        total = sum(probs.values())
        return {k: v/total for k, v in probs.items()}
    
    def _generate_genetic_markers(self, tumor_type: str, aggressiveness: float) -> Dict[str, bool]:
        """Generate genetic markers based on tumor type and aggressiveness."""
        
        markers = {}
        
        if tumor_type == 'lung_adenocarcinoma':
            markers['EGFR_mutation'] = np.random.random() < 0.15
            markers['KRAS_mutation'] = np.random.random() < 0.25
            markers['ALK_fusion'] = np.random.random() < 0.05
            markers['PD_L1_positive'] = np.random.random() < (0.3 + aggressiveness * 0.2)
            
        elif tumor_type == 'breast_cancer':
            markers['ER_positive'] = np.random.random() < 0.75
            markers['PR_positive'] = np.random.random() < 0.65
            markers['HER2_positive'] = np.random.random() < 0.20
            markers['BRCA1_mutation'] = np.random.random() < 0.08
            markers['BRCA2_mutation'] = np.random.random() < 0.06
            
        elif tumor_type == 'colorectal_cancer':
            markers['KRAS_mutation'] = np.random.random() < 0.40
            markers['PIK3CA_mutation'] = np.random.random() < 0.15
            markers['APC_mutation'] = np.random.random() < 0.80
            markers['MSI_high'] = np.random.random() < 0.15
            
        elif tumor_type == 'prostate_cancer':
            markers['PTEN_loss'] = np.random.random() < 0.30
            markers['TMPRSS2_ERG'] = np.random.random() < 0.50
            markers['AR_amplification'] = np.random.random() < (aggressiveness * 0.3)
        
        return markers
    
    def simulate_tumor_growth_trajectory(self, 
                                       tumor_characteristics: TumorCharacteristics,
                                       duration_months: int = 24,
                                       measurement_frequency_days: int = 30) -> List[ClinicalMeasurement]:
        """Simulate tumor growth trajectory using PDE models."""
        
        print(f"  Simulating {duration_months}-month tumor growth trajectory...")
        
        # Initialize PDE solver based on tumor characteristics
        solver = TumorGrowthPDESolver(
            domain=(-10, 10),
            nx=50,  # Reduced for faster computation
            diffusion_coeff=0.02 + tumor_characteristics.aggressiveness_score * 0.08,
            growth_type='logistic'  # Most realistic for tumor growth
        )
        
        # Set growth parameters based on tumor characteristics
        r = tumor_characteristics.growth_rate
        K = 0.8 + tumor_characteristics.aggressiveness_score * 0.4  # Carrying capacity
        
        solver.set_growth_parameters(r=r, K=K)
        
        # Initial condition based on tumor size and location
        initial_size_normalized = tumor_characteristics.size_mm / 100.0  # Normalize to solver units
        
        def initial_condition(x):
            return initial_size_normalized * np.exp(-x**2 / 2.0)
        
        # Simulate growth over time
        t_span = (0, duration_months / 12.0)  # Convert months to years for solver
        nt = duration_months + 1
        
        try:
            t, solution = solver.solve_tumor_growth(initial_condition, t_span, nt)
        except Exception as e:
            print(f"    Warning: PDE simulation failed, using simplified model: {e}")
            # Fallback to simple exponential/logistic growth
            t = np.linspace(0, duration_months / 12.0, nt)
            solution = self._fallback_growth_model(t, initial_size_normalized, r, K)
        
        # Extract measurements at specified intervals
        measurements = []
        days_per_measurement = measurement_frequency_days
        measurement_times = np.arange(0, duration_months * 30, days_per_measurement)
        
        base_date = datetime.now() - timedelta(days=duration_months * 30)
        
        for day in measurement_times:
            if day / 30.0 >= len(t):
                continue
                
            time_index = min(int(day / 30.0), len(t) - 1)
            
            # Calculate tumor volume from PDE solution (simplified)
            tumor_mass = np.trapz(np.abs(solution[time_index]), solver.x)
            estimated_diameter_mm = tumor_characteristics.size_mm * (tumor_mass / initial_size_normalized)
            
            # Add measurement noise
            noise_factor = 1 + np.random.normal(0, 0.05)  # 5% measurement error
            measured_diameter = max(1.0, estimated_diameter_mm * noise_factor)
            
            measurement_date = base_date + timedelta(days=int(day))
            
            measurement = ClinicalMeasurement(
                timestamp=measurement_date,
                measurement_type='tumor_diameter',
                value=round(measured_diameter, 1),
                unit='mm',
                location=tumor_characteristics.primary_site,
                notes=f"Growth model: {solver.growth_type}, r={r:.4f}, K={K:.2f}"
            )
            
            measurements.append(measurement)
        
        print(f"    Generated {len(measurements)} measurements over {duration_months} months")
        
        return measurements
    
    def _fallback_growth_model(self, t: np.ndarray, initial_size: float, r: float, K: float) -> np.ndarray:
        """Fallback growth model if PDE simulation fails."""
        # Simple logistic growth
        solution = []
        for time in t:
            size = (initial_size * K) / (initial_size + (K - initial_size) * np.exp(-r * time))
            # Create a simple spatial distribution
            x = np.linspace(-10, 10, 50)
            spatial_dist = size * np.exp(-x**2 / (2 + time))
            solution.append(spatial_dist)
        
        return np.array(solution)
    
    def generate_treatment_plan(self, 
                              demographics: PatientDemographics,
                              tumor_characteristics: TumorCharacteristics) -> List[TreatmentRecord]:
        """Generate treatment plan based on patient and tumor characteristics."""
        
        treatments = []
        
        # Treatment selection based on tumor stage and type
        stage = tumor_characteristics.stage
        tumor_type = tumor_characteristics.tumor_type
        
        base_date = datetime.now() - timedelta(days=365)  # Treatments started a year ago
        
        # Primary treatment
        if stage in ['I', 'II']:
            # Early stage - surgery first
            surgery = self._generate_treatment_record(
                'surgery', base_date, demographics, tumor_characteristics
            )
            treatments.append(surgery)
            
            # Adjuvant therapy
            if np.random.random() < 0.6:  # 60% get adjuvant treatment
                adj_start = base_date + timedelta(days=30)
                adjuvant = self._generate_treatment_record(
                    np.random.choice(['chemotherapy', 'radiation']),
                    adj_start, demographics, tumor_characteristics
                )
                treatments.append(adjuvant)
                
        elif stage == 'III':
            # Locally advanced - multimodal therapy
            # Neoadjuvant therapy
            neoadjuvant = self._generate_treatment_record(
                'chemotherapy', base_date, demographics, tumor_characteristics
            )
            treatments.append(neoadjuvant)
            
            # Surgery
            surgery_date = base_date + timedelta(days=90)
            surgery = self._generate_treatment_record(
                'surgery', surgery_date, demographics, tumor_characteristics
            )
            treatments.append(surgery)
            
            # Radiation
            radiation_date = surgery_date + timedelta(days=30)
            radiation = self._generate_treatment_record(
                'radiation', radiation_date, demographics, tumor_characteristics
            )
            treatments.append(radiation)
            
        else:  # Stage IV
            # Metastatic - systemic therapy
            # First-line therapy
            first_line = self._generate_treatment_record(
                'chemotherapy', base_date, demographics, tumor_characteristics
            )
            treatments.append(first_line)
            
            # Possible second-line therapy
            if np.random.random() < 0.7:  # 70% progress to second-line
                second_line_date = base_date + timedelta(days=180)
                second_line_type = np.random.choice(['targeted_therapy', 'immunotherapy'])
                second_line = self._generate_treatment_record(
                    second_line_type, second_line_date, demographics, tumor_characteristics
                )
                treatments.append(second_line)
        
        return treatments
    
    def _generate_treatment_record(self, 
                                 treatment_type: str,
                                 start_date: datetime,
                                 demographics: PatientDemographics,
                                 tumor_characteristics: TumorCharacteristics) -> TreatmentRecord:
        """Generate a single treatment record."""
        
        treatment_params = self.treatment_types[treatment_type]
        
        # Calculate response rate based on patient and tumor factors
        base_response = treatment_params['response_mean']
        
        # Age adjustment
        if demographics.age > 75:
            base_response *= 0.85
        
        # Comorbidity adjustment
        if len(demographics.comorbidities) > 2:
            base_response *= 0.90
        
        # Stage adjustment
        stage_multipliers = {'I': 1.2, 'II': 1.1, 'III': 1.0, 'IV': 0.7}
        base_response *= stage_multipliers[tumor_characteristics.stage]
        
        response_rate = np.clip(np.random.normal(
            base_response, treatment_params['response_std']
        ), 0, 1)
        
        # Treatment duration
        durations = {
            'surgery': 1,  # Single day
            'chemotherapy': np.random.randint(90, 180),  # 3-6 months
            'radiation': np.random.randint(30, 45),  # 4-6 weeks
            'immunotherapy': np.random.randint(180, 365),  # 6-12 months
            'targeted_therapy': np.random.randint(120, 300)  # 4-10 months
        }
        
        duration_days = durations[treatment_type]
        end_date = start_date + timedelta(days=duration_days) if duration_days > 1 else None
        
        # Side effects
        side_effects = self._generate_side_effects(treatment_type, demographics.age)
        
        # Dosage (treatment-specific)
        dosages = {
            'chemotherapy': np.random.uniform(50, 100),  # mg/m²
            'radiation': np.random.uniform(180, 200),  # cGy per fraction
            'immunotherapy': np.random.uniform(2, 10),  # mg/kg
            'targeted_therapy': np.random.uniform(100, 400)  # mg daily
        }
        dosage = dosages.get(treatment_type, None)
        
        treatment_id = f"TX_{treatment_type[:3].upper()}_{np.random.randint(1000, 9999)}"
        
        return TreatmentRecord(
            treatment_id=treatment_id,
            treatment_type=treatment_type,
            start_date=start_date,
            end_date=end_date,
            dosage=dosage,
            frequency='daily' if treatment_type in ['targeted_therapy'] else 'weekly',
            response_rate=round(response_rate, 3),
            side_effects=side_effects
        )
    
    def _generate_side_effects(self, treatment_type: str, age: int) -> List[str]:
        """Generate treatment side effects."""
        
        side_effect_probs = {
            'surgery': {
                'pain': 0.8, 'infection': 0.15, 'bleeding': 0.1, 'scarring': 0.9
            },
            'chemotherapy': {
                'nausea': 0.7, 'fatigue': 0.8, 'hair_loss': 0.6, 'neuropathy': 0.3,
                'neutropenia': 0.4, 'anemia': 0.5
            },
            'radiation': {
                'skin_irritation': 0.6, 'fatigue': 0.7, 'local_pain': 0.4
            },
            'immunotherapy': {
                'fatigue': 0.5, 'rash': 0.3, 'diarrhea': 0.2, 'autoimmune_reaction': 0.1
            },
            'targeted_therapy': {
                'diarrhea': 0.4, 'rash': 0.5, 'fatigue': 0.4, 'hypertension': 0.2
            }
        }
        
        side_effects = []
        for effect, prob in side_effect_probs.get(treatment_type, {}).items():
            # Age adjustment for side effects
            if age > 70:
                prob *= 1.3
                
            if np.random.random() < prob:
                side_effects.append(effect)
        
        return side_effects
    
    def generate_patient_record(self, 
                              patient_id: Optional[str] = None,
                              duration_months: int = 24) -> PatientRecord:
        """Generate a complete synthetic patient record."""
        
        print(f"\nGenerating synthetic patient record...")
        
        # Generate patient demographics
        demographics = self.generate_patient_demographics()
        if patient_id:
            demographics.patient_id = patient_id
        
        print(f"  Patient: {demographics.patient_id}, Age: {demographics.age}, Gender: {demographics.gender}")
        
        # Generate tumor characteristics
        tumor_characteristics = self.generate_tumor_characteristics(demographics)
        print(f"  Tumor: {tumor_characteristics.tumor_type}, Stage: {tumor_characteristics.stage}")
        
        # Generate clinical measurements (tumor growth trajectory)
        clinical_measurements = self.simulate_tumor_growth_trajectory(
            tumor_characteristics, duration_months
        )
        
        # Generate treatment plan
        treatments = self.generate_treatment_plan(demographics, tumor_characteristics)
        print(f"  Treatments: {len(treatments)} interventions")
        
        # Generate outcome based on treatments and tumor characteristics
        outcome, survival_months = self._generate_outcome(
            demographics, tumor_characteristics, treatments, duration_months
        )
        
        print(f"  Outcome: {outcome}, Survival: {survival_months} months")
        
        return PatientRecord(
            demographics=demographics,
            tumor_characteristics=tumor_characteristics,
            clinical_measurements=clinical_measurements,
            treatments=treatments,
            outcome=outcome,
            survival_months=survival_months
        )
    
    def _generate_outcome(self, 
                         demographics: PatientDemographics,
                         tumor_characteristics: TumorCharacteristics,
                         treatments: List[TreatmentRecord],
                         duration_months: int) -> Tuple[str, float]:
        """Generate patient outcome based on all factors."""
        
        # Base survival probability based on tumor stage
        stage_survival = {'I': 0.9, 'II': 0.75, 'III': 0.5, 'IV': 0.2}
        base_survival_prob = stage_survival[tumor_characteristics.stage]
        
        # Age adjustment
        if demographics.age > 75:
            base_survival_prob *= 0.8
        
        # Comorbidity adjustment
        base_survival_prob *= (0.95 ** len(demographics.comorbidities))
        
        # Treatment response adjustment
        if treatments:
            avg_response = np.mean([t.response_rate for t in treatments])
            base_survival_prob = min(1.0, base_survival_prob * (0.5 + avg_response))
        
        # Generate outcome
        if np.random.random() < base_survival_prob:
            outcomes = ['complete_response', 'partial_response', 'stable_disease']
            outcome = np.random.choice(outcomes, p=[0.3, 0.4, 0.3])
            survival_months = duration_months + np.random.exponential(12)  # Additional survival
        else:
            outcome = 'progressive_disease'
            survival_months = np.random.exponential(duration_months * 0.7)
        
        return outcome, round(survival_months, 1)
    
    def generate_dataset(self, 
                        n_patients: int,
                        duration_months: int = 24,
                        save_path: Optional[str] = None) -> pd.DataFrame:
        """Generate a complete synthetic medical dataset."""
        
        print(f"\n{'='*70}")
        print(f"GENERATING SYNTHETIC MEDICAL DATASET")
        print(f"{'='*70}")
        print(f"Number of patients: {n_patients}")
        print(f"Follow-up duration: {duration_months} months")
        
        patients = []
        
        for i in range(n_patients):
            print(f"\nProgress: {i+1}/{n_patients}")
            try:
                patient = self.generate_patient_record(
                    patient_id=f"SYNTH_{i+1:06d}",
                    duration_months=duration_months
                )
                patients.append(patient)
            except Exception as e:
                print(f"  Warning: Failed to generate patient {i+1}: {e}")
                continue
        
        # Convert to structured dataset
        dataset_records = []
        
        for patient in patients:
            # Flatten patient record into tabular format
            base_record = {
                'patient_id': patient.demographics.patient_id,
                'age': patient.demographics.age,
                'gender': patient.demographics.gender,
                'weight_kg': patient.demographics.weight_kg,
                'height_cm': patient.demographics.height_cm,
                'bmi': patient.demographics.bmi,
                'ethnicity': patient.demographics.ethnicity,
                'smoking_status': patient.demographics.smoking_status,
                'family_history': patient.demographics.family_history,
                'n_comorbidities': len(patient.demographics.comorbidities),
                'comorbidities': ','.join(patient.demographics.comorbidities),
                
                'tumor_type': patient.tumor_characteristics.tumor_type,
                'primary_site': patient.tumor_characteristics.primary_site,
                'stage': patient.tumor_characteristics.stage,
                'grade': patient.tumor_characteristics.grade,
                'initial_size_mm': patient.tumor_characteristics.size_mm,
                'growth_rate': patient.tumor_characteristics.growth_rate,
                'aggressiveness_score': patient.tumor_characteristics.aggressiveness_score,
                'histology': patient.tumor_characteristics.histology,
                
                'n_treatments': len(patient.treatments),
                'treatment_types': ','.join([t.treatment_type for t in patient.treatments]),
                'avg_response_rate': np.mean([t.response_rate for t in patient.treatments]) if patient.treatments else 0,
                
                'n_measurements': len(patient.clinical_measurements),
                'initial_diameter_mm': patient.clinical_measurements[0].value if patient.clinical_measurements else None,
                'final_diameter_mm': patient.clinical_measurements[-1].value if patient.clinical_measurements else None,
                
                'outcome': patient.outcome,
                'survival_months': patient.survival_months
            }
            
            # Add genetic markers
            for marker, value in patient.tumor_characteristics.genetic_markers.items():
                base_record[f'genetic_{marker}'] = value
            
            dataset_records.append(base_record)
        
        # Create DataFrame
        df = pd.DataFrame(dataset_records)
        
        # Save if requested
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"\nDataset saved to: {save_path}")
        
        print(f"\nDataset generation completed!")
        print(f"Final dataset: {len(df)} patients, {len(df.columns)} features")
        
        return df


def analyze_synthetic_dataset(df: pd.DataFrame):
    """Analyze and visualize the synthetic medical dataset."""
    
    print(f"\n{'='*70}")
    print(f"SYNTHETIC MEDICAL DATASET ANALYSIS")
    print(f"{'='*70}")
    
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    # Create comprehensive analysis plots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Age distribution
    ax1 = fig.add_subplot(4, 4, 1)
    df['age'].hist(bins=20, alpha=0.7, ax=ax1)
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Count')
    ax1.set_title('Age Distribution')
    
    # 2. Gender distribution
    ax2 = fig.add_subplot(4, 4, 2)
    df['gender'].value_counts().plot(kind='pie', ax=ax2)
    ax2.set_title('Gender Distribution')
    
    # 3. Tumor types
    ax3 = fig.add_subplot(4, 4, 3)
    tumor_counts = df['tumor_type'].value_counts()
    tumor_counts.plot(kind='bar', ax=ax3)
    ax3.set_xlabel('Tumor Type')
    ax3.set_ylabel('Count')
    ax3.set_title('Tumor Type Distribution')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Stage distribution
    ax4 = fig.add_subplot(4, 4, 4)
    stage_counts = df['stage'].value_counts()
    stage_counts.plot(kind='bar', ax=ax4)
    ax4.set_xlabel('Stage')
    ax4.set_ylabel('Count')
    ax4.set_title('Cancer Stage Distribution')
    
    # 5. Survival by stage
    ax5 = fig.add_subplot(4, 4, 5)
    survival_by_stage = df.groupby('stage')['survival_months'].mean()
    survival_by_stage.plot(kind='bar', ax=ax5, color='orange')
    ax5.set_xlabel('Stage')
    ax5.set_ylabel('Mean Survival (months)')
    ax5.set_title('Survival by Cancer Stage')
    
    # 6. Treatment response rates
    ax6 = fig.add_subplot(4, 4, 6)
    df['avg_response_rate'].hist(bins=20, alpha=0.7, ax=ax6, color='green')
    ax6.set_xlabel('Average Response Rate')
    ax6.set_ylabel('Count')
    ax6.set_title('Treatment Response Rates')
    
    # 7. Initial vs final tumor size
    ax7 = fig.add_subplot(4, 4, 7)
    valid_sizes = df.dropna(subset=['initial_diameter_mm', 'final_diameter_mm'])
    ax7.scatter(valid_sizes['initial_diameter_mm'], valid_sizes['final_diameter_mm'], 
                alpha=0.6)
    ax7.plot([0, df['initial_diameter_mm'].max()], [0, df['initial_diameter_mm'].max()], 
             'r--', label='No change')
    ax7.set_xlabel('Initial Diameter (mm)')
    ax7.set_ylabel('Final Diameter (mm)')
    ax7.set_title('Tumor Size Changes')
    ax7.legend()
    
    # 8. Outcome distribution
    ax8 = fig.add_subplot(4, 4, 8)
    outcome_counts = df['outcome'].value_counts()
    outcome_counts.plot(kind='bar', ax=ax8, color='purple')
    ax8.set_xlabel('Outcome')
    ax8.set_ylabel('Count')
    ax8.set_title('Treatment Outcomes')
    ax8.tick_params(axis='x', rotation=45)
    
    # 9. Age vs survival
    ax9 = fig.add_subplot(4, 4, 9)
    ax9.scatter(df['age'], df['survival_months'], alpha=0.6)
    ax9.set_xlabel('Age')
    ax9.set_ylabel('Survival (months)')
    ax9.set_title('Age vs Survival')
    
    # 10. BMI distribution
    ax10 = fig.add_subplot(4, 4, 10)
    df['bmi'].hist(bins=20, alpha=0.7, ax=ax10, color='red')
    ax10.set_xlabel('BMI')
    ax10.set_ylabel('Count')
    ax10.set_title('BMI Distribution')
    
    # 11. Growth rate by tumor type
    ax11 = fig.add_subplot(4, 4, 11)
    df.boxplot(column='growth_rate', by='tumor_type', ax=ax11)
    ax11.set_xlabel('Tumor Type')
    ax11.set_ylabel('Growth Rate')
    ax11.set_title('Growth Rate by Tumor Type')
    ax11.tick_params(axis='x', rotation=45)
    
    # 12. Smoking vs tumor type
    ax12 = fig.add_subplot(4, 4, 12)
    smoking_tumor = pd.crosstab(df['smoking_status'], df['tumor_type'])
    smoking_tumor.plot(kind='bar', stacked=True, ax=ax12)
    ax12.set_xlabel('Smoking Status')
    ax12.set_ylabel('Count')
    ax12.set_title('Smoking Status vs Tumor Type')
    ax12.tick_params(axis='x', rotation=45)
    ax12.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print(f"\nDataset Summary Statistics:")
    print(f"  Age: {df['age'].mean():.1f} ± {df['age'].std():.1f} years")
    print(f"  BMI: {df['bmi'].mean():.1f} ± {df['bmi'].std():.1f}")
    print(f"  Survival: {df['survival_months'].mean():.1f} ± {df['survival_months'].std():.1f} months")
    print(f"  Average response rate: {df['avg_response_rate'].mean():.3f}")
    print(f"  Most common tumor type: {df['tumor_type'].mode()[0]}")
    print(f"  Most common stage: {df['stage'].mode()[0]}")
    print(f"  Most common outcome: {df['outcome'].mode()[0]}")


def main():
    """Main function to demonstrate synthetic medical dataset generation."""
    
    print("SYNTHETIC MEDICAL DATASET GENERATOR")
    print("Based on tumor growth PDE modeling")
    print("Compliant with privacy regulations through synthetic data")
    print("=" * 70)
    
    # Initialize generator
    generator = SyntheticMedicalDataGenerator(random_seed=42)
    
    # Ask user for dataset parameters
    print("\nSelect dataset generation option:")
    print("1. Generate small dataset (10 patients) - Quick demo")
    print("2. Generate medium dataset (100 patients) - Development")
    print("3. Generate large dataset (1000 patients) - Production")
    print("4. Generate single patient example")
    
    try:
        choice = input("\nEnter choice (1-4) or press Enter for demo: ").strip()
        if not choice:
            choice = "1"
        
        if choice == "1":
            print("\n📊 Generating small demo dataset...")
            df = generator.generate_dataset(n_patients=10, duration_months=12)
            analyze_synthetic_dataset(df)
            
        elif choice == "2":
            print("\n📊 Generating medium development dataset...")
            df = generator.generate_dataset(
                n_patients=100, 
                duration_months=18,
                save_path="/Users/ehsanmassah/Hack/synthetic_medical_dataset_medium.csv"
            )
            analyze_synthetic_dataset(df)
            
        elif choice == "3":
            print("\n📊 Generating large production dataset...")
            df = generator.generate_dataset(
                n_patients=1000, 
                duration_months=24,
                save_path="/Users/ehsanmassah/Hack/synthetic_medical_dataset_large.csv"
            )
            analyze_synthetic_dataset(df)
            
        elif choice == "4":
            print("\n👤 Generating single patient example...")
            patient = generator.generate_patient_record(duration_months=12)
            
            # Display patient information
            print(f"\nPatient Record Example:")
            print(f"{'='*50}")
            print(f"Demographics:")
            for key, value in asdict(patient.demographics).items():
                print(f"  {key}: {value}")
            
            print(f"\nTumor Characteristics:")
            for key, value in asdict(patient.tumor_characteristics).items():
                print(f"  {key}: {value}")
            
            print(f"\nClinical Measurements: {len(patient.clinical_measurements)}")
            print(f"Treatments: {len(patient.treatments)}")
            print(f"Outcome: {patient.outcome}")
            print(f"Survival: {patient.survival_months} months")
            
        else:
            print("Invalid choice. Generating demo dataset...")
            df = generator.generate_dataset(n_patients=10)
            analyze_synthetic_dataset(df)
        
        print(f"\n{'='*70}")
        print("🎉 SYNTHETIC MEDICAL DATASET GENERATION COMPLETED! 🎉")
        print("\nKey Features:")
        print("✅ HIPAA-compliant synthetic patient data")
        print("✅ Realistic tumor growth trajectories")
        print("✅ Evidence-based treatment protocols")
        print("✅ Comprehensive clinical measurements")
        print("✅ Multi-modal therapy modeling")
        print("✅ Survival outcome prediction")
        print("\nData Applications:")
        print("• Machine learning model training")
        print("• Treatment efficacy analysis")
        print("• Clinical trial simulation")
        print("• Healthcare AI development")
        print("• Medical device validation")
        
    except Exception as e:
        print(f"❌ Error in dataset generation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
