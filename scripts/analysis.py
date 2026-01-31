import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 1. DATA COLLECTION & INPUT
# ---------------------------------------------------------
def load_data():
    
    data = {
        'Student_ID': range(1, 101),
        'Study_Hours': np.random.uniform(1, 10, 100),
        'Sleep_Hours': np.random.uniform(4, 9, 100),
        'Attendance_Rate': np.random.uniform(60, 100, 100),
        'Final_Grade': np.random.uniform(50, 100, 100),
        'Extracurriculars': np.random.choice([0, 1], 100)
    }
    df = pd.DataFrame(data)
    
    
    df.loc[0, 'Study_Hours'] = np.nan 
    df.loc[1, 'Sleep_Hours'] = -5  # Incorrect entry
    return df

# ---------------------------------------------------------
# 2. DATA CLEANING & PREPARATION
# ---------------------------------------------------------
def clean_data(df):
    # Handle missing values by filling with the mean
    df['Study_Hours'] = df['Study_Hours'].fillna(df['Study_Hours'].mean())
    
    # Handle incorrect entries (Sleep cannot be negative)
    df.loc[df['Sleep_Hours'] < 0, 'Sleep_Hours'] = df['Sleep_Hours'].median()
    
    return df

# ---------------------------------------------------------
# 3. DATA ANALYSIS & 4. VISUALIZATION
# ---------------------------------------------------------
def analyze_and_plot(df):
    # Statistical Summary
    print("--- Basic Statistical Summary ---")
    print(df.describe())
    
    # Calculate Correlation to find relationships
    correlation_matrix = df.corr()
    print("\n--- Correlation with Final Grade ---")
    print(correlation_matrix['Final_Grade'].sort_values(ascending=False))

    # Visualizations
    plt.figure(figsize=(15, 5))

    # Scatter Plot: Study Hours vs Grades
    plt.subplot(1, 3, 1)
    sns.regplot(x='Study_Hours', y='Final_Grade', data=df, color='blue')
    plt.title('Study Hours vs Final Grade')

    # Histogram: Distribution of Grades
    plt.subplot(1, 3, 2)
    sns.histplot(df['Final_Grade'], bins=10, kde=True, color='green')
    plt.title('Grade Distribution')

    # Heatmap: Relationship between all factors
    plt.subplot(1, 3, 3)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Factor Correlation Heatmap')

    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 5. INTERPRETATION & INSIGHTS
# ---------------------------------------------------------
def generate_insights(df):
    corr = df.corr()['Final_Grade']
    print("\n--- KEY INSIGHTS ---")
    if corr['Study_Hours'] > 0.5:
        print("- Study time shows a strong positive correlation with success.")
    else:
        print("- Study time has a moderate or weak impact compared to other factors.")
    
    print(f"- Average sleep time for students: {df['Sleep_Hours'].mean():.2f} hours.")

# Execute Application
if __name__ == "__main__":
    raw_df = load_data()
    cleaned_df = clean_data(raw_df)
    analyze_and_plot(cleaned_df)
    generate_insights(cleaned_df)