# EDA Report

- Train rows: 5150, Test rows: 1347
- Duplicates: train=0, test=0
- Non-numeric features: []

## Target Distribution
count    5150.000000
mean        5.821359
std         0.875161
min         3.000000
25%         5.000000
50%         6.000000
75%         6.000000
max         9.000000
Name: quality, dtype: float64

Counts:
quality
3      26
4     173
5    1678
6    2248
7     872
8     149
9       4
Name: count, dtype: int64

## Recommendations
- Highly skewed features → keep PowerTransformer.
