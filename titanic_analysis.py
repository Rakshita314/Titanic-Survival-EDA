
# ============================================================
# PROJECT: TITANIC SURVIVAL EXPLORATORY DATA ANALYSIS
# ============================================================

# STEP 1: IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

print("Titanic Survival Analysis Started")

# STEP 2: LOAD DATASET

df = sns.load_dataset('titanic')

# Store original passenger count
original_count = len(df)

print("\n========== DATASET INFORMATION ==========")

print("First 5 rows:")
print(df.head())

print("\nTotal number of passengers:", len(df))

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())


# STEP 3: CHECK MISSING VALUES BEFORE CLEANING

print("\n========== MISSING VALUES BEFORE CLEANING ==========")

print("Missing Age values:", df['age'].isnull().sum())

print("Missing Embarked values:", df['embarked'].isnull().sum())


# STEP 4: HANDLE MISSING VALUES

# Replace missing age with median age
age_median = df['age'].median()

df['age'] = df['age'].fillna(age_median)

# Replace missing embarked with most frequent value
embarked_mode = df['embarked'].mode()[0]

df['embarked'] = df['embarked'].fillna(embarked_mode)

print("\n========== MISSING VALUES AFTER CLEANING ==========")

print("Missing Age values:", df['age'].isnull().sum())

print("Missing Embarked values:", df['embarked'].isnull().sum())

# Check passenger rows are retained
print("\nOriginal passenger count:", original_count)

print("After cleaning passenger count:", len(df))


# STEP 5: CREATE CHARTS FOLDER

if not os.path.exists("charts"):
    os.makedirs("charts")


# STEP 6: SURVIVAL ANALYSIS BY SEX

print("\n========== SURVIVAL BY SEX ==========")

sex_table = df.groupby('sex', observed=True).agg(
    total_passengers=('survived', 'count'),
    survived_passengers=('survived', 'sum'),
    survival_rate=('survived', 'mean')
).reset_index()

# Convert survival rate into percentage
sex_table['survival_rate'] = sex_table['survival_rate'] * 100

print(sex_table.round(2))


# BAR CHART 1: SEX

plt.figure(figsize=(7, 5))

sns.barplot(
    data=sex_table,
    x='sex',
    y='survival_rate'
)

plt.title('Titanic Survival Rate by Sex')
plt.xlabel('Sex')
plt.ylabel('Survival Percentage (%)')
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig("charts/survival_by_sex.png")

plt.show()


# STEP 7: SURVIVAL ANALYSIS BY PASSENGER CLASS

print("\n========== SURVIVAL BY PASSENGER CLASS ==========")

class_table = df.groupby('pclass').agg(
    total_passengers=('survived', 'count'),
    survived_passengers=('survived', 'sum'),
    survival_rate=('survived', 'mean')
).reset_index()

# Convert into percentage
class_table['survival_rate'] = class_table['survival_rate'] * 100

print(class_table.round(2))


# BAR CHART 2: PASSENGER CLASS

plt.figure(figsize=(7, 5))

sns.barplot(
    data=class_table,
    x='pclass',
    y='survival_rate'
)

plt.title('Titanic Survival Rate by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Survival Percentage (%)')
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig("charts/survival_by_class.png")

plt.show()


# STEP 8: CREATE AGE GROUPS

print("\n========== AGE GROUP CREATION ==========")

# Under 18, 18 to 59, and 60 or above

df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 18, 60, float('inf')],
    labels=['Under 18', '18 to 59', '60 and above'],
    right=False
)

print(df['age_group'].value_counts(sort=False))


# STEP 9: SURVIVAL ANALYSIS BY AGE GROUP

print("\n========== SURVIVAL BY AGE GROUP ==========")

age_table = df.groupby('age_group', observed=False).agg(
    total_passengers=('survived', 'count'),
    survived_passengers=('survived', 'sum'),
    survival_rate=('survived', 'mean')
).reset_index()

# Convert into percentage
age_table['survival_rate'] = age_table['survival_rate'] * 100

print(age_table.round(2))


# BAR CHART 3: AGE GROUP

plt.figure(figsize=(8, 5))

sns.barplot(
    data=age_table,
    x='age_group',
    y='survival_rate'
)

plt.title('Titanic Survival Rate by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Survival Percentage (%)')
plt.ylim(0, 100)

plt.tight_layout()

plt.savefig("charts/survival_by_age_group.png")

plt.show()


# STEP 10: THREE NUMERICAL FINDINGS

print("\n========== THREE NUMERICAL FINDINGS ==========")

# FINDING 1: SEX

highest_sex = sex_table.loc[
    sex_table['survival_rate'].idxmax()
]

lowest_sex = sex_table.loc[
    sex_table['survival_rate'].idxmin()
]

print("\nFINDING 1: SEX")

print(
    f"{highest_sex['sex']} passengers had the highest "
    f"survival rate of {highest_sex['survival_rate']:.2f}%."
)

print(
    f"{lowest_sex['sex']} passengers had the lowest "
    f"survival rate of {lowest_sex['survival_rate']:.2f}%."
)


# FINDING 2: PASSENGER CLASS

highest_class = class_table.loc[
    class_table['survival_rate'].idxmax()
]

lowest_class = class_table.loc[
    class_table['survival_rate'].idxmin()
]

print("\nFINDING 2: PASSENGER CLASS")

print(
    f"Passenger class {int(highest_class['pclass'])} had the highest "
    f"survival rate of {highest_class['survival_rate']:.2f}%."
)

print(
    f"Passenger class {int(lowest_class['pclass'])} had the lowest "
    f"survival rate of {lowest_class['survival_rate']:.2f}%."
)


# FINDING 3: AGE GROUP

highest_age = age_table.loc[
    age_table['survival_rate'].idxmax()
]

lowest_age = age_table.loc[
    age_table['survival_rate'].idxmin()
]

print("\nFINDING 3: AGE GROUP")

print(
    f"{highest_age['age_group']} passengers had the highest "
    f"survival rate of {highest_age['survival_rate']:.2f}%."
)

print(
    f"{lowest_age['age_group']} passengers had the lowest "
    f"survival rate of {lowest_age['survival_rate']:.2f}%."
)


# STEP 11: SAVE ALL THREE TABLES AS CSV FILES

sex_table.to_csv("sex_survival_table.csv", index=False)

class_table.to_csv("class_survival_table.csv", index=False)

age_table.to_csv("age_survival_table.csv", index=False)

print("\nAll three analysis tables saved successfully!")


# STEP 12: LIMITATION

print("\n========== LIMITATION ==========")

print(
    "Missing age values were replaced using median age. "
    "These are estimated values, not actual ages. "
    "This may influence the survival percentage of the "
    "18 to 59 age group."
)


# STEP 13: CONCLUSION

print("\n========== PROJECT CONCLUSION ==========")

print(
    "The analysis shows differences in survival rates "
    "based on sex, passenger class and age group."
)

print(
    "These results represent associations and do not "
    "establish causation."
)


# STEP 14: FINAL VERIFICATION

print("\n========== FINAL VERIFICATION ==========")

# Check original rows retained
assert len(df) == original_count

# Check missing values
assert df['age'].isnull().sum() == 0
assert df['embarked'].isnull().sum() == 0

# Check group counts
assert sex_table['total_passengers'].sum() == len(df)
assert class_table['total_passengers'].sum() == len(df)
assert age_table['total_passengers'].sum() == len(df)

# Check survival percentages
assert sex_table['survival_rate'].between(0, 100).all()
assert class_table['survival_rate'].between(0, 100).all()
assert age_table['survival_rate'].between(0, 100).all()

print("Original passenger rows retained: PASS")
print("Missing value handling: PASS")
print("Sex group counts: PASS")
print("Class group counts: PASS")
print("Age group counts: PASS")
print("Survival percentage range: PASS")

print("\nPROJECT EXECUTED SUCCESSFULLY!")
