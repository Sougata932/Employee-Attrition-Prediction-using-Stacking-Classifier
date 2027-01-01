# Employee Attrition Prediction using Stacking Classifiers

## 1. Problem Statement
Employee turnover creates costs in recruitment, onboarding and lost knowledge. This project predicts which employees are likely to leave, so that management can act early with targeted retention measures.

## 2. Objectives
- Explore the factors linked with attrition.
- Build a simple stacking classifier and a nested stacking classifier.
- Benchmark them against individual ensemble models.
- Provide a risk score for each employee.

## 3. Dataset
| Item | Detail |
|---|---|
| File | `HR_Employee_Attrition.csv` |
| Size | 1,470 employees, 35 columns |
| Target | `Attrition`, Yes is 1 and No is 0 |
| Class balance | 1,233 stayed and 237 left, an attrition rate of 16.1% |
| Data quality | No missing values or duplicate rows |

## 4. Project Files
| File | Purpose |
|---|---|
| `Employee_Attrition_Stacking_Classifier.ipynb` | Notebook with code and outputs |
| `README_Attrition_Stacking.md` | Project documentation |

## 5. How to Run
1. Open https://colab.research.google.com and upload the notebook.
2. Select Runtime, then Run all.
3. Upload the CSV file when prompted.
4. Allow time for grid search and stacking, which take several minutes.

Results may differ slightly between library versions.

## 6. Methodology
1. **Exploration:** distributions, attrition rate by category, correlations and box plots.
2. **Preparation:** removed constant and identifier columns, added new features and split the data 75 to 25 with stratification.
3. **Encoding and scaling:** one hot encoding for categories and standardisation for numbers.
4. **Balancing:** SMOTE applied inside each model pipeline, so synthetic records never enter validation folds.
5. **Tuning:** grid search with 5 fold cross-validation and ROC AUC for the four base models.

### 6.1 Model Architecture
| Model | Layers |
|---|---|
| Simple stacking | Random Forest, Gradient Boosting, LightGBM and XGBoost, then Logistic Regression |
| Nested stacking | The simple stack, then a Support Vector Classifier that also receives the original features |

## 7. Additional Work

### 7.1 Engineered Features
| Feature | Meaning |
|---|---|
| IncomePerJobLevel | Pay relative to job level |
| CompanyTenureRatio | Share of the career spent at the company |
| SatisfactionScore | Average of four satisfaction and balance ratings |
| PromotionStagnation | Time since promotion relative to time at the company |

### 7.2 Project Enhancements
| Enhancement | Purpose |
|---|---|
| AdaBoost and Logistic Regression benchmarks | Checks whether stacking is worth its complexity |
| Decision threshold tuning | Finds more of the employees who leave |
| Permutation importance | Shows which factors drive the prediction |
| Employee risk scoring | Groups employees into risk bands and predicts for a new record |

## 8. Results

### 8.1 Test Set Performance
Precision, recall and F1 refer to employees who left.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Random Forest | 0.864 | 0.667 | 0.305 | 0.419 | 0.805 |
| Gradient Boosting | **0.886** | 0.743 | 0.441 | 0.553 | 0.814 |
| LightGBM | 0.883 | **0.808** | 0.356 | 0.494 | 0.801 |
| XGBoost | 0.870 | 0.690 | 0.339 | 0.455 | 0.812 |
| AdaBoost | 0.872 | 0.620 | 0.525 | **0.569** | **0.832** |
| Simple stacking | 0.867 | 0.727 | 0.271 | 0.395 | 0.820 |
| Nested stacking | 0.859 | 0.769 | 0.169 | 0.278 | 0.795 |
| Logistic Regression | 0.758 | 0.371 | **0.729** | 0.491 | 0.817 |

### 8.2 Effect of the Decision Threshold on Simple Stacking
| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.50 | 0.867 | 0.727 | 0.271 | 0.395 |
| 0.12 | 0.750 | 0.359 | 0.712 | 0.477 |

At a threshold of 0.12 the model identifies 42 of the 59 leavers in the test set, and also flags 75 employees who stayed.

### 8.3 Risk Bands
| Risk band | Employees | Left | Attrition rate |
|---|---|---|---|
| High | 22 | 16 | 72.7% |
| Medium | 95 | 26 | 27.4% |
| Low | 251 | 17 | 6.8% |

### 8.4 Key Drivers
Overtime is clearly the strongest factor, followed by job level, satisfaction score, job role and job involvement. These show association with attrition and do not prove cause.

## 9. Business Recommendations
- Monitor overtime and rebalance workloads.
- Define clear career paths and review pay for junior roles.
- Run regular engagement surveys and act on low satisfaction.
- Speak with high risk employees first, then the medium band.
- Use the lower threshold when losing an employee costs far more than an unnecessary conversation.

## 10. Conclusion
Simple stacking ranked employees better than any of its four base models, with a ROC AUC of 0.820, although the margin is small. Nested stacking performed worse, showing that a more complex ensemble is not automatically better, especially on a small dataset.

Among all models tested, AdaBoost had the highest ROC AUC and F1 score at the default threshold, and Gradient Boosting had the highest accuracy. AdaBoost is therefore a strong and simpler candidate for deployment. The simple stack is used for risk scoring because building stacking models is the aim of this project.

The decision threshold has a large effect on usefulness. At the default setting most leavers are missed, while a tuned threshold finds most of them.

## 11. Limitations
- The test set contains only 59 leavers, so small differences between models are not reliable.
- The data is a single snapshot and does not show when an employee might leave.
- Risk scores are best read as rankings.
- Age, gender and marital status are used as inputs, so a fairness review is required.
- The model should not be used to decide pay, promotion or dismissal.

## 12. Future Scope
- Repeat the evaluation over several data splits.
- Remove sensitive attributes and measure the effect.
- Calibrate the risk scores.
- Build a dashboard for HR teams.
