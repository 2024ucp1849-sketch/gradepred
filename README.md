# GradePred

An intelligent grade prediction system that forecasts engineering student semester performance using machine learning.

## Overview
GradePred analyzes behavioral and academic factors (attendance, participation, study habits, seating preferences) to predict student grades with high accuracy using an ensemble of machine learning models.

## Features
- **Multi-Model Ensemble**: Random Forest, Gradient Boosting, Extra Trees, Decision Trees
- **Class Imbalance Handling**: Advanced synthetic data generation with bell-curve distribution
- **Web Interface**: User-friendly Flask application for grade predictions
- **Cross-Validation**: Stratified K-Fold validation for robust model evaluation
- **Weighted Ensemble**: Accuracy-weighted model predictions for optimal results

## Tech Stack
- **Backend**: Python, Flask
- **ML Libraries**: scikit-learn, pandas, numpy
- **Frontend**: HTML/CSS with responsive design
- **Data Processing**: OneHotEncoder, SimpleImputer, StratifiedKFold

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup
```bash
# Clone the repository
git clone https://github.com/2024ucp1849-sketch/gradepred.git
cd gradepred

# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # On Windows: venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train Models
```bash
python train_model.py
```
This will:
- Load the training dataset (`finalfinaldata.csv`)
- Apply class-balancing techniques (bell-curve SMOTE)
- Train ensemble of 4 models
- Save trained models to `models/` directory
- Generate model statistics in `model_stats.json`

### Run Web Application
```bash
python app.py
```
Then open your browser at `http://localhost:5000`

The web interface allows users to:
1. Select their branch and semester
2. Input previous semester grades
3. Provide behavioral metrics (attendance, participation, seating, teacher feedback)
4. Get accurate grade predictions (AA, AB, BB, BC, CC, CD, DD, FP)

## Model Architecture

### Training Pipeline
- **Data Balancing**: Custom SMOTE with k-nearest neighbor interpolation for minority classes
- **Feature Engineering**: 
  - Numeric features: JEE Percentile, screen time, study hours, relative metrics
  - Categorical features: Seating position, participation, peer behavior, attendance, interest, teacher style
- **Ensemble Models**:
  - Random Forest (600 estimators)
  - Extra Trees (600 estimators)
  - Gradient Boosting (400 estimators)
  - Decision Tree (max depth 12)

### Validation
- Stratified 5-Fold Cross-Validation
- Per-class accuracy metrics
- Exact match and within-1-grade accuracy

## Project Structure
```
gradepred/
├── app.py                    # Flask web application
├── train_model.py            # Model training script
├── finalfinaldata.csv        # Training dataset
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── README.md                # This file
├── models/                  # Trained models directory
│   └── model_stats.json     # Model performance metrics
└── templates/
    └── index.html           # Web UI
```

## Model Performance
Metrics are stored in `models/model_stats.json` after training:
- Cross-validation exact accuracy
- Within-1-grade accuracy
- Per-class accuracy
- Ensemble weights

## Requirements
See `requirements.txt`:
- Flask==3.1.0
- scikit-learn==1.5.2
- numpy==2.1.2
- pandas==2.2.3

## Author
**SNEHA MUNDOTIYA** (2024ucp1849-sketch)

## License
MIT License - Feel free to use this project for educational and research purposes.

## Contributing
Contributions are welcome! Please feel free to submit pull requests.

## Contact
GitHub: [@2024ucp1849-sketch](https://github.com/2024ucp1849-sketch)
