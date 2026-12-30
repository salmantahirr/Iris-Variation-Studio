# When a pooled correlation hides group differences

A curator wants to use sepal length as an indicator of petal length. Does the apparent relationship hold equally across the three recorded iris groups?

## Reproduce

Use Python 3.12 and python -m pip install -r requirements.txt.  Open dashboard.html locally alongside analysis.png. Lab.ipynb includes executed cells, a chart and interpretation.

Run from the project directory with assertions enabled.

`python study.py`

## Design

The scikit-learn iris benchmark includes 150 observations with four measurements in centimetres and a species label. Preserve repeated measurements with separate row identifiers because rounded values can coincide. Check positivity and key uniqueness. Calculate Pearson correlation on all rows and within each species. Compare virginica and versicolor petal means using 5,000 independent within-group resamples with replacement.

Draw a percentile interval for the mean difference with seed 91. Fit a separate depth two decision tree using both measured lengths on a stratified training partition and evaluate the remaining 45 cases.

## Evidence

Pooled correlation is 0.8718. The corresponding values are 0.267 for setosa, 0.754 for versicolor and 0.864 for virginica. Each group contributes fifty observations. Virginica petals average 1.292 cm longer than versicolor petals. The resampling interval spans 1.098 to 1.488 cm. The tree correctly labels 43 of 45 held-out records. See results.txt for captured output.

## Limits and next step

Report the species breakdown with the pooled figure. The classifier already uses petal length and cannot validate a sepal-only proxy. Collect independent measurements before adopting any substitution rule.

[Reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)

![Analysis](analysis.png)