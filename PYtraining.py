import ssl
from urllib.request import urlopen

import certifi
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

print("Environment setup complete. Ready to load data!")

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

print("Downloading dataset from URL...")
with urlopen(DATA_URL, context=ssl.create_default_context(cafile=certifi.where())) as response:
    df = pd.read_csv(response)

print("\n--- First 5 Rows of the Dataset ---")
print(df.head(5))

print("\n--- Summary Info ---")
df.info()

# Check whether the target classes are balanced before training a classifier.
survived_counts = df['Survived'].value_counts().reindex([0, 1], fill_value=0)

plt.figure(figsize=(7, 5))
bars = plt.bar(
    ['Did Not Survive (0)', 'Survived (1)'],
    survived_counts,
    color=['#e74c3c', '#2ecc71'],
    width=0.5,
)

for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2.0,
        yval + 10,
        int(yval),
        ha='center',
        va='bottom',
        fontweight='bold',
    )

plt.title('Target Distribution: Survival Counts', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Number of Passengers')
plt.ylim(0, 600)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.boxplot(
    [
        df[df['Pclass'] == 1]['Fare'],
        df[df['Pclass'] == 2]['Fare'],
        df[df['Pclass'] == 3]['Fare'],
    ],
    tick_labels=['1st Class', '2nd Class', '3rd Class'],
    patch_artist=True,
    boxprops=dict(facecolor='#f1c40f', color='black'),
    medianprops=dict(color='red', linewidth=2),
)

plt.title('Fare Range by Passenger Class (Spotting Outliers)', fontsize=13, fontweight='bold')
plt.ylabel('Fare ($)')
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Section 5: Compare age and fare by survival outcome.
plt.figure(figsize=(9, 6))

survived = df[df['Survived'] == 1]
died = df[df['Survived'] == 0]

plt.scatter(died['Age'], died['Fare'], color='#e74c3c', alpha=0.6, label='Did Not Survive', s=40)
plt.scatter(survived['Age'], survived['Fare'], color='#2ecc71', alpha=0.7, label='Survived', s=50, marker='^')

plt.title('Age vs Fare Split by Survival Outcome', fontsize=13, fontweight='bold')
plt.xlabel('Age (Years)')
plt.ylabel('Fare ($)')
plt.ylim(0, 300)
plt.legend(frameon=True, facecolor='white', framealpha=0.9)
plt.tight_layout()
plt.show()

print("Hello World - This is Sudheer!")

name = "Sudheer"
print(f"My name is {name} and I am learning Python.")
age = int(input("Runner age: "))
paid_input = input("Did they pay? (yes/no): ").lower()
waiver_input = input("Did they sign the waiver? (yes/no): ").lower()
consent_input = input("Do they have parent consent? (yes/no): ").lower()

# Turn yes/no text into Boolean True or False
paid = paid_input == "yes"
waiver_signed = waiver_input == "yes"
has_parent_consent = consent_input == "yes"

# Boolean logic
age_ok = age >= 18 or has_parent_consent
is_registered = age_ok and paid and waiver_signed

if is_registered:
    print("Registered: Yes")
else:
    print("Registered: No")