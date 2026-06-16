# Heart Disease Prediction Using ML

## Project Files
- majorpro.py → ML model training and evaluation
- app.py → Streamlit prediction web app
- heart.csv → Dataset (303 patients, 14 features)

## Models & Accuracy
| Model | Accuracy |
| Logistic Regression | 85% |
| Random Forest | 84% |
| Neural Network | 85% |
| Decision Tree | 75% |

## How to Run
pip install pandas numpy scikit-learn tensorflow streamlit seaborn matplotlib

# For ML analysis:
python majorpro.py

# For Web App:
streamlit run app.py
