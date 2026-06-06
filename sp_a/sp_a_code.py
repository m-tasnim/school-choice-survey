#%%
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # sigmoid function
import janitor
#%%
# Assume df has the following columns:
# 'parent_id', 'strategy_id', 'chosen', 'potential', 'security', 'education', 'income'
#%%
# Step 1: Load and Clean Data
df = pd.read_csv('../data/090225.csv')
df_sp_a = pd.read_csv('../data/sp_a_values.csv')
#%%
df = df[["ResponseId", "Q1", "Q2", "Q3", "Q5", "Q6", "Q7", "Q8", "Q9"]]
df.melt(id_vars=["ResponseId", "Q5", "Q6", "Q7", "Q8", "Q9"], var_name="Q1", value_name="strategy_id")
df = df.pivot_longer(
    index=["ResponseId", "Q5", "Q6", "Q7", "Q8", "Q9"],
    column_names=["Q1", "Q2", "Q3"],
    names_to=("Scenario"),
    values_to=("Strategy"),
)
merged_df = pd.merge(left=df, right=df_sp_a, how="left", left_on=["Scenario", "Strategy"], right_on=["Scenario", "Strategy"])

#%%
df = merged_df[["ResponseId", "Scenario", "Strategy", "Security", "Potential", "Q5", "Q6", "Q7", "Q8", "Q9"]]
df = df.rename(columns={"ResponseId": "parent_id", "Scenario": "scenario", "Strategy": "strategy", "Security":"security","Potential": "potential", "Q5": "level", "Q6": "education", "Q7": "income", "Q8": "schooling", "Q9": "topschools"})
df["strategy_id"] = df["scenario"] + df["strategy"]
df["strategy_id"] = df["strategy_id"].str.replace(" ", "")
df = df[["parent_id", "strategy_id", "security", "potential", "level", "education", "income", "schooling", "topschools"]]
df
#%%
# Map Education, Income, Importance to numeric
education_map = {"PhD or equivalent": 6,
                 "Master's degree (HBO/WO)": 5,
                 "Bachelor's degree (HBO/WO)": 4,
                 "Associate's degree (HBO)": 3,
                 "High School diploma (HAVO/VWO/MBO)": 2,
                 "Primary school": 1,
                 np.nan: np.nan}

income_map = {'More than €100,000': 3,
              '€50,000 - €100,000': 2,
              '€25,000 - €50,000': 1,
              'Not Applicable / Prefer not to Answer': np.nan,
              np.nan: np.nan}

importance_map = {"Extremely important": 5,
                  "Important": 5,
                  "Somewhat important": 2,
                  "Not Very important": 1,
                  "Neutral / No opinion": 3}

level_map = {
    "vwo": 5,
    "havo/vwo": 4,
    "havo": 3,
    "vmbo":2,
    "Practical education (Praktijkonderwijs)": 1,
    "Not Applicable / Prefer not to Answer": np.nan,
    np.nan: np.nan
}

df['education'] = df['education'].map(education_map)
df['income'] = df['income'].map(income_map)
df['schooling'] = df['schooling'].map(importance_map)
df['topschools'] = df['topschools'].map(importance_map)
df['level'] = df['level'].map(level_map)
#%%
# STEP 1: Standardize the covariates
df['education_std'] = (df['education'] - df['education'].mean()) / df['education'].std()
df['income_std'] = (df['income'] - df['income'].mean()) / df['income'].std()
df['level_std'] = (df['level'] - df['level'].mean()) / df['level'].std()
df['schooling'] = (df['schooling'] - df['schooling'].mean()) / df['schooling'].std()
df['topschools'] = (df['topschools'] - df['topschools'].mean()) / df['topschools'].std()
#%%
df['chosen'] = 1
#%%
df
#%%
# STEP 2: Define the negative log-likelihood function
def neg_log_likelihood(beta):
    beta_0, beta_1, beta_2, beta_3, beta_4, beta_5 = beta
    # Compute alpha_i for each row
    df['alpha'] = expit(beta_0 + beta_1 * df['education_std'] + beta_2 * df['income_std'] + beta_3 * df['level_std'] + beta_4 * df['schooling'] + beta_5 * df['topschools'])

    # Compute SP/A utility
    df['spa_utility'] = df['alpha'] * df['potential'] + (1 - df['alpha']) * df['security']

    # Compute choice probabilities using softmax
    df['exp_utility'] = np.exp(df['spa_utility'])
    df['sum_exp'] = df.groupby('parent_id')['exp_utility'].transform('sum')
    df['prob'] = df['exp_utility'] / df['sum_exp']

    # Compute log-likelihood for chosen strategies
    df['log_prob'] = df['chosen'] * np.log(df['prob'] + 1e-9)

    # Return the negative log-likelihood
    return -df['log_prob'].sum()
#%%
# STEP 3: Provide initial guesses for the parameters
initial_beta = np.array([0.0, 0.1, 0.1, 0.1, 0.1, 0.1])  # (intercept, education weight, income weight, level weight, schooling weight, topschools weight)

# STEP 4: Run the optimization
result = minimize(neg_log_likelihood, initial_beta, method='BFGS')

# STEP 5: Print results
print("Estimated beta coefficients:", result.x)
print("Negative log-likelihood:", result.fun)

m_beta = result.x
m_ll = result.fun

# Optional: Save fitted alpha for further analysis
df['alpha_fitted'] = expit(
    result.x[0] + result.x[1] * df['education_std'] + result.x[2] * df['income_std'] + result.x[3] * df['level_std'] + result.x[4] * df['schooling'] + result.x[5] * df['topschools']
)
#%%
import numdifftools as nd
from scipy.stats import norm
# Define the Hessian of your NLL function
hess_func = nd.Hessian(neg_log_likelihood)
H = hess_func(m_beta)
cov_matrix = np.linalg.inv(H)
standard_errors = np.sqrt(np.diag(cov_matrix))
z_scores = m_beta / standard_errors
p_values = 2 * (1 - norm.cdf(np.abs(z_scores)))
import pandas as pd

feature_names = [
    "Intercept", "Education", "Income", "School Type", "Schooling Importance", "Top School Importance"
]

summary_df = pd.DataFrame({
    "Covariate": feature_names,
    "Estimate": m_beta,
    "Std. Error": standard_errors,
    "z-score": z_scores,
    "p-value": p_values
})
summary_df
#%%
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit  # sigmoid function

# Assumes your DataFrame `df` has:
# - 'parent_id'
# - 'potential'
# - 'security'
# - 'chosen' (1 if strategy was chosen, 0 otherwise)

# Define negative log-likelihood function for baseline model
def neg_log_likelihood_baseline(beta):
    beta_0 = beta[0]

    # Constant alpha across all rows
    df['alpha'] = expit(beta_0)

    # Compute SP/A utility
    df['spa_utility'] = df['alpha'] * df['potential'] + (1 - df['alpha']) * df['security']

    # Compute softmax probabilities within each parent_id group
    df['exp_utility'] = np.exp(df['spa_utility'])
    df['sum_exp'] = df.groupby('parent_id')['exp_utility'].transform('sum')
    df['prob'] = df['exp_utility'] / df['sum_exp']

    # Compute log-likelihood
    df['log_prob'] = df['chosen'] * np.log(df['prob'] + 1e-9)

    return -df['log_prob'].sum()

# Initial guess for beta_0
initial_beta = np.array([0.0])

# Run optimization
result = minimize(neg_log_likelihood_baseline, initial_beta, method='BFGS')

# Get fitted beta and negative log-likelihood
baseline_beta = result.x
baseline_neg_ll = result.fun

# Output results
print("Estimated beta_0:", baseline_beta[0])
print("Negative log-likelihood:", baseline_neg_ll)
#%%
import numdifftools as nd
from scipy.stats import norm
# Define the Hessian of your NLL function
hess_func = nd.Hessian(neg_log_likelihood_baseline)
H = hess_func(baseline_beta)
cov_matrix = np.linalg.inv(H)
standard_errors = np.sqrt(np.diag(cov_matrix))
z_scores = baseline_beta / standard_errors
p_values = 2 * (1 - norm.cdf(np.abs(z_scores)))
import pandas as pd


feature_names = [
    "Intercept"
]

summary_df = pd.DataFrame({
    "Covariate": feature_names,
    "Estimate": baseline_beta,
    "Std. Error": standard_errors,
    "z-score": z_scores,
    "p-value": p_values
})
summary_df
#%%
import numpy as np
from scipy.stats import chi2

# Fill in these values with your actual results
ll_baseline = baseline_neg_ll * -1  # log-likelihood of baseline model (negative)
ll_full = m_ll * -1       # log-likelihood of full model (negative)

k_baseline = 1   # number of parameters in baseline model
k_full = 6       # number of parameters in full model

n = len(df)  # total number of observations (strategy-level rows)

# Likelihood Ratio Test
lr_stat = 2 * (ll_full - ll_baseline)
df_diff = k_full - k_baseline
p_value = chi2.sf(lr_stat, df_diff)

# AIC
aic_baseline = 2 * k_baseline - 2 * ll_baseline
aic_full = 2 * k_full - 2 * ll_full

# BIC
bic_baseline = k_baseline * np.log(n) - 2 * ll_baseline
bic_full = k_full * np.log(n) - 2 * ll_full

# McFadden's Pseudo-R^2
pseudo_r2 = 1 - (ll_full / ll_baseline)

# Print all metrics
print("Likelihood Ratio Statistic:", lr_stat)
print("p-value (LR Test):", p_value)
print("AIC (baseline):", aic_baseline)
print("AIC (full):", aic_full)
print("BIC (baseline):", bic_baseline)
print("BIC (full):", bic_full)
print("Pseudo-R^2 (McFadden):", pseudo_r2)
#%%
from scipy.special import expit
import matplotlib.pyplot as plt
import seaborn as sns

# Make sure you have standardized the covariates before fitting:
# df['education_std'], df['income_std'], etc.

# # Use the estimated beta coefficients from your full model
# beta = np.array([ 0.0581269,  0.08837798, -0.02265106, -0.09365941, -0.02039705, -0.00006238 ])

beta = m_beta

# Compute fitted alpha for each row
df['alpha_fitted'] = expit(
    beta[0]
    + beta[1] * df['education_std']
    + beta[2] * df['income_std']
    + beta[3] * df['level']
    + beta[4] * df['schooling']
    + beta[5] * df['topschools']
)
#%%
plt.figure(figsize=(8, 7))
sns.set(style="ticks", font_scale=1.5)
sns.histplot(df['alpha_fitted'], bins=30, kde=True, color='slateblue')
# plt.title('Distribution of Fitted α (Risk Preference)', fontsize=14)
plt.xlabel('Weight on Potential (α)')
plt.ylabel('Number of Parents')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig('fitted_alpha.png', dpi=300)
plt.show()
#%%
plt.figure(figsize=(8, 5))
sns.set(style="ticks", font_scale=1.5)
sns.scatterplot(data=df, x='education_std', y='alpha_fitted', alpha=0.6)
# plt.title('Effect of Education on α', fontsize=14)
plt.xticks(rotation=30)
plt.xlabel('Education')
plt.ylabel('Fitted α')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig('fitted_education_std.png', dpi=300)
plt.show()

# Repeat for income
plt.figure(figsize=(8, 5))
sns.set(style="ticks")
sns.scatterplot(data=df, x='income_std', y='alpha_fitted', alpha=0.6)
# plt.title('Effect of Income on α', fontsize=14)
plt.xlabel('Income')
plt.ylabel('Fitted α')
plt.grid(axis='y')
plt.tight_layout()
plt.savefig('fitted_income_std.png', dpi=300)
plt.show()
#%%
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='level', y='alpha_fitted')
plt.title('Risk Preference by School Type', fontsize=14)
plt.xlabel('School Type', fontsize=12)
plt.ylabel('Fitted α', fontsize=12)
plt.tight_layout()
plt.show()
#%%
plt.figure(figsize=(8, 6))
sns.set_theme(style="ticks", palette="colorblind", font_scale=1.5)
sns.boxplot(data=df, x='education', y='alpha_fitted')
# plt.title('Risk Preference by Education', fontsize=14)
plt.xlabel('')
plt.grid(axis='y')
plt.xticks(range(6), ["", "High School",
                        "Associate's degree",
                        "Bachelor's degree",
                        "Master's degree",
                        "PhD"], rotation=30)
plt.xlim(0.5,5.5)
plt.ylabel('Fitted α')
plt.tight_layout()
plt.savefig('fitted_education_std.png', dpi=300)
plt.show()
#%%
plt.figure(figsize=(8, 6))
sns.set_theme(style="ticks", palette="colorblind", font_scale=1.5)
sns.boxplot(data=df, x='level', y='alpha_fitted')
# plt.title('Risk Preference by Education', fontsize=14)
plt.xlabel('')
plt.grid(axis='y')
plt.xticks(range(5), ["Practical\neducation", "Pre-vocational", "General", "General / \nPre-University", "Pre-University"], rotation=30)
plt.ylabel('Fitted α')
plt.tight_layout()
plt.savefig('fitted_level_std.png', dpi=300)
plt.show()
#%%
plt.figure(figsize=(8, 6))
sns.set_theme(style="ticks", palette="colorblind", font_scale=1.5)
sns.boxplot(data=df, x='income', y='alpha_fitted')
# plt.title('Risk Preference by Education', fontsize=14)
plt.xlabel('')
plt.grid(axis='y')
plt.xticks(range(3), ['€25,000 - €50,000', '€50,000 - €100,000', '> €100,000'], rotation=30)
plt.ylabel('Fitted α')
plt.tight_layout()
plt.savefig('fitted_income_std.png', dpi=300)
plt.show()
#%%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Select only the covariate columns you're using in your model
covariate_cols = ['education_std', 'income_std', 'level_std', 'schooling', 'topschools']

# Compute correlation matrix
corr_matrix = df[covariate_cols].corr()

# Plot using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", square=True)
plt.title("Correlation Matrix of Covariates")
plt.tight_layout()
plt.show()
#%%
print(corr_matrix)
#%%
