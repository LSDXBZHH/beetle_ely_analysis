import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('/path/to/data.csv')

def is_significant(p_value):
    return 'Significant' if p_value < 0.05 else 'Not Significant'

df['Significance'] = df['P_MCMC'].apply(is_significant)
color_map = {'Significant': '#be588d', 'Not Significant': '#3E3EA2'}

plt.figure(figsize=(6, 8))

for idx, row in df.iterrows():
    color = color_map[row['Significance']]
    plt.plot([row['Lower_CI'], row['Upper_CI']], [idx, idx], color=color, lw=0.8)
    plt.scatter(row['Coefficient'], idx, color=color, s=10)

plt.axvline(x=0, color='gray', linestyle='--')
plt.yticks(range(len(df)), df['Predictor'])

ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.title('Forest Plot with Confidence Intervals')
plt.xlabel('Coefficient Value')
plt.ylabel('Predictor Variable')

plt.tight_layout()
plt.show()