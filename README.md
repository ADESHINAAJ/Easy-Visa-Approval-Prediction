# EasyVisa: Predicting Visa Certification with Tree Ensembles

A comparison of a decision tree and six ensemble methods for predicting whether a US work visa application is certified or denied. The selected Random Forest reaches **F1 0.82 and 73.8% accuracy** on the test set.

> **Context:** Project for the Ensemble Techniques module of my Applied Data Science programme. EasyVisa is a simulated company. The data has 25,480 applications, of which 66.8% were certified.
>
> **Read the F1 with care:** predicting "certified" for every application would already score F1 0.80, with 66.8% accuracy. The model adds a useful but modest amount.

---

## The problem

Certifying an unsuitable application and denying a suitable one are both costly, so models are chosen on F1, which balances the two.

---

## Results

70/30 stratified split, 7,644 test applications:

| Model | Train F1 | Test F1 | Test recall | Test precision |
|---|---|---|---|---|
| Decision Tree, default | 1.000 | 0.747 | 0.743 | 0.752 |
| Decision Tree, tuned | 0.812 | 0.809 | 0.931 | 0.715 |
| Bagging, default | 0.989 | 0.768 | 0.764 | 0.772 |
| Bagging, tuned | 0.997 | 0.813 | 0.895 | 0.744 |
| Random Forest, default | 1.000 | 0.806 | 0.847 | 0.768 |
| **Random Forest, tuned (selected)** | **0.842** | **0.821** | **0.899** | **0.755** |
| AdaBoost, default | 0.819 | 0.816 | 0.885 | 0.758 |
| AdaBoost, tuned | 0.788 | 0.787 | 0.782 | 0.792 |
| Gradient Boosting, default | 0.830 | 0.821 | 0.876 | 0.772 |
| Gradient Boosting, tuned | 0.833 | 0.819 | 0.871 | 0.773 |
| XGBoost, default | 0.885 | 0.812 | 0.861 | 0.768 |
| XGBoost, tuned | 0.834 | 0.820 | 0.870 | 0.776 |
| Stacking | 0.838 | 0.822 | 0.879 | 0.771 |

The best five models are within 0.003 of each other. I chose the Random Forest because it is simpler than stacking and scores almost the same.

---

## Technical choices (and why)

- **Grid search on F1** for every single model type.
- **Selected settings:** 20 trees, maximum depth 10, minimum 7 samples to split.
- **Stacking:** AdaBoost, Gradient Boosting and Random Forest as base models, with XGBoost on top.
- **Data quality:** 33 records had negative employee counts, which I converted to positive.

---

## What the data shows

- **Education matters most.** 87% of applicants with a doctorate were certified, 79% with a master's, 62% with a bachelor's and 34% with high school only.
- **Work experience:** 74% of applicants with experience were certified, against 56% without.
- **Wage unit:** 70% of applications with a yearly wage were certified, against 35% with an hourly wage.
- **Prevailing wage:** the median is about $72,500 for certified applications and $65,400 for denied ones.
- **Continent:** Europe 79%, Africa 72%, Asia 65%, North America 62%, South America 58%.

The model's three most important inputs are a high-school-only education, the prevailing wage and job experience.

---

## Limitations

- **The gain over a trivial baseline is small,** as noted above.
- **The model leans towards approval.** It recognises 90% of certified applications but only about 41% of denied ones.
- **Continent and region are inputs.** A real system would need a fairness review, and past decisions are not necessarily correct ones.
- **Models were compared on the test set,** so the selected score is slightly optimistic.

**Next steps:** choose on a metric that also rewards finding denials, such as balanced accuracy or the F1 of the denied class, tune the decision threshold, and check results by continent.

---

## Repository structure

```
Easy-Visa-Approval-Prediction/
├── README.md
├── Easy_Visa.ipynb
├── data/EasyVisa.csv
└── requirements.txt
```
