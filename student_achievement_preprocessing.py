"""
Student Achievement Level Classification - Preprocessing

Run with achievement_train_data.csv and achievement_test_data.csv in the working directory.
Everything learned from data (fill values, scaling values, dropped features) comes from the
training rows only and is then applied to the test set.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # save figures without opening windows
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', None)
os.makedirs('figures', exist_ok=True)
os.makedirs('preprocessing_results', exist_ok=True)

TARGET = 'Achievement_Level'
LABELS = ['Low', 'Medium', 'High']
SEED = 42


def save_figure(name):
    plt.tight_layout()
    plt.savefig('figures/' + name + '.png', dpi=160, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------- 1. Load and inspect
train = pd.read_csv('achievement_train_data.csv')
print('Training shape:', train.shape)
print(train.head())
train.info()
print(train.describe(include='all').T)
print('Exact duplicate rows:', train.duplicated().sum())
print('Missing values before cleaning:')
print(train.isna().sum())


# ---------------------------------------------------------------- 2. Types and valid ranges
# Valid ranges come from the project description
ranges = {
    'Hours_Studied': (0, 44),
    'Attendance': (0, 100),
    'Sleep_Hours': (4, 10),
    'Previous_Scores': (50, 100),
    'Tutoring_Sessions': (0, 8),
    'Physical_Activity': (0, 6)
}
numerical = list(ranges)
ordered = {
    'Parental_Involvement': LABELS,
    'Access_to_Resources': LABELS,
    'Motivation_Level': LABELS,
    'Family_Income': LABELS,
    'Teacher_Quality': LABELS,
    'Peer_Influence': ['Negative', 'Neutral', 'Positive'],
    'Parental_Education_Level': ['High School', 'College', 'Postgraduate'],
    'Distance_from_Home': ['Near', 'Moderate', 'Far']
}
binary = {
    'Extracurricular_Activities': ['No', 'Yes'],
    'Internet_Access': ['No', 'Yes'],
    'School_Type': ['Public', 'Private'],
    'Learning_Disabilities': ['No', 'Yes'],
    'Gender': ['Female', 'Male']
}
commute = ['Walk', 'Bicycle', 'Bus', 'Car']  # unordered -> one-hot later
categories = {**ordered, **binary, 'Commute_Mode': commute}
features = numerical + list(categories)
assert set(train.columns) == set(features + [TARGET])
assert train[TARGET].isin(LABELS).all()


# ---------------------------------------------------------------- 3. Cleaning
def clean_data(df):
    """Out-of-range numbers and unknown categories become missing."""
    data = df[features].copy()
    for col in numerical:
        data[col] = pd.to_numeric(data[col], errors='coerce')
        low, high = ranges[col]
        data.loc[~data[col].between(low, high), col] = float('nan')
    for col, allowed in categories.items():
        lookup = {value.lower(): value for value in allowed}
        data[col] = data[col].astype('string').str.strip().str.lower().map(lookup)
    return data


# Duplicates are removed from training rows only; test rows are never dropped
train = train.drop_duplicates().reset_index(drop=True)
clean = clean_data(train)
eda = clean.copy()
eda[TARGET] = train[TARGET]

audit = pd.DataFrame({
    'Before cleaning': train[features].isna().sum(),
    'After cleaning': clean.isna().sum()
})
audit['Newly invalid'] = audit['After cleaning'] - audit['Before cleaning']
print(audit)
audit.to_csv('preprocessing_results/cleaning_audit.csv')
audit[['Before cleaning', 'After cleaning']].plot.barh(figsize=(10, 8))
plt.title('Missing values before and after cleaning')
plt.xlabel('Number of records')
save_figure('01_missing_values')


# ---------------------------------------------------------------- 4. EDA
counts = eda[TARGET].value_counts().reindex(LABELS)
summary = pd.DataFrame({'Count': counts, 'Percent': counts / len(eda) * 100})
print(summary)
summary.to_csv('preprocessing_results/class_distribution.csv')
counts.plot.bar(figsize=(7, 4), color='steelblue', rot=0)
plt.title('Training achievement distribution')
plt.ylabel('Students')
save_figure('02_class_distribution')

eda[numerical].hist(figsize=(13, 8), bins=20, color='steelblue')
save_figure('03_numerical_distributions')

print('Mean numerical values by achievement level:')
grouped = eda.groupby(TARGET)[numerical].mean().reindex(LABELS)
print(grouped)
grouped.to_csv('preprocessing_results/grouped_means.csv')

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for col, ax in zip(numerical, axes.flatten()):
    groups = [eda.loc[eda[TARGET] == label, col].dropna() for label in LABELS]
    ax.boxplot(groups)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(LABELS)
    ax.set_title(col)
save_figure('04_numerical_vs_achievement')

for col in categories:
    table = pd.crosstab(eda[col], eda[TARGET], normalize='index') * 100
    table = table.reindex(index=categories[col], columns=LABELS).fillna(0)
    table.plot.bar(stacked=True, figsize=(8, 4), rot=20)
    plt.title(col + ' vs achievement level')
    plt.ylabel('Percentage within category')
    save_figure('05_' + col)

pd.crosstab(eda['Family_Income'], eda['Access_to_Resources'], normalize='index').plot.bar(
    stacked=True, figsize=(8, 4), rot=0)
plt.title('Family income vs access to resources')
plt.ylabel('Proportion')
save_figure('06_income_vs_resources')

# Gap in % of High students between best and worst category (near 0 = uninformative)
gaps = {}
for col in categories:
    high_share = (eda[TARGET] == 'High').groupby(eda[col]).mean() * 100
    gaps[col] = high_share.max() - high_share.min()
gaps = pd.Series(gaps).sort_values()
print('Gap in % of High students between categories:')
print(gaps.round(1))
gaps.to_csv('preprocessing_results/categorical_gaps.csv')
gaps.plot.barh(figsize=(8, 6), color='steelblue')
plt.title('Gap in the share of High students between categories')
plt.xlabel('Percentage points')
save_figure('06b_categorical_gaps')

print(pd.crosstab(eda['Commute_Mode'], eda[TARGET], normalize='index').reindex(columns=LABELS).round(3) * 100)


# ---------------------------------------------------------------- 5. IQR outliers
# Flagged only; values inside the valid ranges are real students and are kept
outliers = []
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for col, ax in zip(numerical, axes.flatten()):
    q1 = clean[col].quantile(0.25)
    q3 = clean[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((clean[col] < lower) | (clean[col] > upper)).sum()
    outliers.append({'Feature': col, 'Lower': lower, 'Upper': upper, 'Flagged': count})
    ax.boxplot(clean[col].dropna())
    ax.set_title(col)
save_figure('07_iqr_outliers')
outlier_table = pd.DataFrame(outliers)
print(outlier_table)
outlier_table.to_csv('preprocessing_results/iqr_outliers.csv', index=False)


# ---------------------------------------------------------------- 6. Missing values
complete_rows = len(clean.dropna())
print('Training rows before treatment:', len(clean))
print('Rows if missing records are deleted:', complete_rows)
print('Rows lost through deletion:', len(clean) - complete_rows)


def find_fill_values(data, strategy='mean'):
    """Mean/median for numerical, most frequent value for categorical."""
    values = {}
    for col in numerical:
        values[col] = data[col].median() if strategy == 'median' else data[col].mean()
    for col in categories:
        values[col] = data[col].value_counts().index[0]
    return values


def fill_missing(data, values):
    result = data.copy()
    for col in values:
        result[col] = result[col].fillna(values[col])
    return result


fill_values = find_fill_values(clean)
filled = fill_missing(clean, fill_values)
print('Training rows after imputation:', len(filled))
print('Missing after imputation:', filled.isna().sum().sum())
print('Fill values:', fill_values)
assert not filled.isna().any().any()

pd.Series({'Original': len(clean), 'Deletion': complete_rows, 'Imputation': len(filled)}).plot.bar(
    rot=0, color='steelblue')
plt.title('Training records retained by missing-value strategy')
plt.ylabel('Records')
save_figure('08_missing_strategy')


# ---------------------------------------------------------------- 7. Encoding
def encode_data(data):
    """Ordered/binary -> integers, Commute_Mode -> 4 indicator columns."""
    result = data.copy()
    for col, values in {**ordered, **binary}.items():
        mapping = {value: i for i, value in enumerate(values)}
        result[col] = result[col].map(mapping).astype(int)
    for value in commute:
        result['Commute_' + value] = (result['Commute_Mode'] == value).astype(int)
    result = result.drop(columns=['Commute_Mode'])
    return result


label_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
encoded = encode_data(filled)
y_train = train[TARGET].map(label_mapping).astype(int)
print(encoded.head())
print('Encoded feature count:', encoded.shape[1])
assert not encoded.isna().any().any()


# ---------------------------------------------------------------- 8. Feature relationships & selection
corr = filled[numerical].corr()
fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(numerical)))
ax.set_yticks(range(len(numerical)))
ax.set_xticklabels(numerical, rotation=45, ha='right')
ax.set_yticklabels(numerical)
for i in range(len(numerical)):
    for j in range(len(numerical)):
        ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center')
fig.colorbar(image, ax=ax)
plt.title('Numerical feature correlation')
save_figure('09_correlation')

MIN_CORR = 0.03  # features with |corr with target| below this are dropped
candidates = numerical + list(ordered) + list(binary)  # Commute_Mode is kept as a group


def select_features(data, labels, reduced=False):
    """Return the columns to keep; correlation is computed on the rows passed in (train only)."""
    if not reduced:
        return list(data.columns)
    scores = data[candidates].corrwith(labels).abs()
    weak = list(scores[scores < MIN_CORR].index)
    return [c for c in data.columns if c not in weak]


ranking = encoded[candidates].corrwith(y_train).abs().sort_values()
print('Absolute correlation of every feature with achievement level:')
print(ranking.round(3))
ranking.to_csv('preprocessing_results/feature_ranking.csv')

colors = ['indianred' if v < MIN_CORR else 'steelblue' for v in ranking]
ranking.plot.barh(figsize=(8, 7), color=colors)
plt.axvline(MIN_CORR, color='black', linestyle='--')
plt.title('Correlation with achievement level (red = dropped)')
plt.xlabel('Absolute correlation')
save_figure('10_feature_association')

dropped = [c for c in candidates if ranking[c] < MIN_CORR]
print('Dropped features:', dropped)
print('Kept features:', [c for c in encoded.columns if c not in dropped])

heat = encoded[candidates].copy()
heat['Achievement_Level'] = y_train.values
full_corr = heat.corr()
fig, ax = plt.subplots(figsize=(14, 12))
image = ax.imshow(full_corr, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(full_corr)))
ax.set_yticks(range(len(full_corr)))
ax.set_xticklabels(full_corr.columns, rotation=90)
ax.set_yticklabels(full_corr.columns)
for i in range(len(full_corr)):
    for j in range(len(full_corr)):
        ax.text(j, i, f'{full_corr.iloc[i, j]:.2f}', ha='center', va='center', fontsize=6)
fig.colorbar(image, ax=ax, shrink=0.7)
plt.title('Correlation of all features and the target')
save_figure('10b_full_correlation')

# Strongest feature-to-feature correlations (target excluded)
pairs = full_corr.drop(index='Achievement_Level', columns='Achievement_Level').abs().unstack()
pairs = pairs[[a < b for a, b in pairs.index]].sort_values(ascending=False)
print('Strongest feature-to-feature correlations:')
print(pairs.head(5).round(3))


# ---------------------------------------------------------------- 9. Feature engineering (optional)
comparison = pd.DataFrame({'Mean': clean[numerical].mean(), 'Median': clean[numerical].median()})
print(comparison)
comparison.to_csv('preprocessing_results/imputation_comparison.csv')

support_cols = ['Parental_Involvement', 'Access_to_Resources', 'Motivation_Level',
                'Teacher_Quality', 'Family_Income', 'Parental_Education_Level']


def add_interactions(data):
    result = data.copy()
    result['Study_Attendance'] = result['Hours_Studied'] * result['Attendance'] / 100
    result['Support_Index'] = result[support_cols].sum(axis=1)
    return result


# Compare new features against the originals (Study_Sleep_Ratio tested and rejected)
test_features = add_interactions(encoded)
test_features['Study_Sleep_Ratio'] = encoded['Hours_Studied'] / (7 * encoded['Sleep_Hours'])
evidence = test_features[['Hours_Studied', 'Attendance', 'Study_Attendance', 'Study_Sleep_Ratio']
                         + support_cols + ['Support_Index']].corrwith(y_train).abs().round(3)
print('Absolute correlation with the target:')
print(evidence)
evidence.to_csv('preprocessing_results/new_feature_evidence.csv')
evidence.plot.barh(figsize=(8, 6), color='steelblue')
plt.title('New features vs original features (correlation with target)')
save_figure('10c_new_features')


# ---------------------------------------------------------------- 10. Scaling
def find_scaling_values(data, method):
    """Only continuous columns are scaled; zero spread is replaced by 1."""
    numeric_cols = [col for col in numerical + ['Study_Attendance', 'Support_Index'] if col in data.columns]
    if method == 'none':
        return None, None
    if method == 'standard':
        center = data[numeric_cols].mean()
        spread = data[numeric_cols].std(ddof=0).replace(0, 1)
    elif method == 'minmax':
        center = data[numeric_cols].min()
        spread = (data[numeric_cols].max() - center).replace(0, 1)
    else:
        raise ValueError('Choose none, standard, or minmax')
    return center, spread


def scale_data(data, method, center, spread):
    result = data.copy()
    if method != 'none':
        result[center.index] = (result[center.index] - center) / spread
    return result


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for method, ax in zip(['none', 'standard', 'minmax'], axes):
    center, spread = find_scaling_values(encoded, method)
    example = scale_data(encoded, method, center, spread)
    example[numerical].plot.box(ax=ax, rot=40)
    ax.set_title(method)
save_figure('11_scaling_comparison')


# ---------------------------------------------------------------- 11. Reusable preprocessing
# For cross-validation: call fit_preprocessing on each training fold, apply_preprocessing on its validation fold
def fit_preprocessing(training_rows, scaling='standard', reduced=True, imputation='mean', interactions=False):
    """Learn everything from the TRAINING rows only."""
    clean_rows = clean_data(training_rows)
    values = find_fill_values(clean_rows, imputation)
    processed = encode_data(fill_missing(clean_rows, values))
    if interactions:
        processed = add_interactions(processed)
    labels = training_rows[TARGET].map(label_mapping).astype(int)
    selected = select_features(processed, labels, reduced)
    center, spread = find_scaling_values(processed, scaling)
    return {
        'fill_values': values,
        'interactions': interactions,
        'scaling': scaling,
        'center': center,
        'spread': spread,
        'selected': selected
    }


def apply_preprocessing(rows, settings):
    """Apply saved settings to any rows (train, validation or test)."""
    cleaned = clean_data(rows)
    filled_rows = fill_missing(cleaned, settings['fill_values'])
    encoded_rows = encode_data(filled_rows)
    if settings['interactions']:
        encoded_rows = add_interactions(encoded_rows)
    scaled_rows = scale_data(encoded_rows, settings['scaling'], settings['center'], settings['spread'])
    return scaled_rows[settings['selected']]


# Sanity check on an internal training holdout (NOT the official test set)
fit_rows = train.sample(frac=0.8, random_state=SEED)
validation_rows = train.drop(fit_rows.index)
checks = []
for method in ['none', 'standard', 'minmax']:
    for reduced, imputation, interactions in [(False, 'mean', False), (True, 'mean', False), (True, 'median', True)]:
        settings = fit_preprocessing(fit_rows, method, reduced, imputation, interactions)
        fit_X = apply_preprocessing(fit_rows, settings)
        val_X = apply_preprocessing(validation_rows, settings)
        assert list(fit_X.columns) == list(val_X.columns)
        assert not fit_X.isna().any().any()
        assert not val_X.isna().any().any()
        checks.append({'Scaling': method, 'Weak features dropped': reduced, 'Imputation': imputation,
                       'New features': interactions, 'Train rows': len(fit_X), 'Validation rows': len(val_X),
                       'Features': fit_X.shape[1], 'Passed': True})
check_table = pd.DataFrame(checks)
print(check_table)
check_table.to_csv('preprocessing_results/preprocessing_checks.csv', index=False)


# ---------------------------------------------------------------- 12. Final data files
def prepare_final_data(scaling='standard', reduced=True, imputation='mean', interactions=False,
                       test_path='achievement_test_data.csv'):
    """Fit on the whole training file, then apply the same settings to the test file."""
    settings = fit_preprocessing(train, scaling, reduced, imputation, interactions)
    X_train = apply_preprocessing(train, settings)
    y_train = train[TARGET].map(label_mapping).astype(int)
    assert not X_train.isna().any().any()

    X_test, y_test = None, None
    if os.path.exists(test_path):
        test = pd.read_csv(test_path)
        assert set(test.columns) == set(features + [TARGET])
        assert test[TARGET].isin(LABELS).all()
        X_test = apply_preprocessing(test, settings)
        y_test = test[TARGET].map(label_mapping).astype(int)
        assert list(X_train.columns) == list(X_test.columns)
        assert not X_test.isna().any().any()
        assert len(X_test) == len(test)
    return X_train, X_test, y_train, y_test, settings


# scaled -> KNN / LogReg / SVM, unscaled -> tree models
os.makedirs('processed_data', exist_ok=True)
for name, scaling in [('scaled', 'standard'), ('unscaled', 'none')]:
    X_tr, X_te, y_tr, y_te, st = prepare_final_data(scaling, reduced=True)
    X_tr.assign(Achievement_Level=y_tr).to_csv('processed_data/train_' + name + '.csv', index=False)
    if X_te is not None:
        X_te.assign(Achievement_Level=y_te).to_csv('processed_data/test_' + name + '.csv', index=False)
    print(name, '-> train', X_tr.shape, '| test', None if X_te is None else X_te.shape)

if not os.path.exists('achievement_test_data.csv'):
    print('NOTE: achievement_test_data.csv was not found, so only the training files were saved.')
print('Final features:', list(X_tr.columns))
print(X_tr.describe().loc[['mean', 'std']].round(2))
