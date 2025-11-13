import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf



# read data
df = pd.read_csv('ps1_q1.csv')

# data overview
print("data shape:", df.shape)
print("\nvariable type:")
print(df.dtypes)
print("\nthe first five lines of data:")
print(df.head())

# create a timestamp variable
df['pre_treatment'] = (df['time'] == 1).astype(int)
df['post_treatment'] = (df['time'] > 1).astype(int)

print(f"\nnumber of schools in the treatment group: {df[df['treat']==1]['schid'].nunique()}")
print(f"number of schools in the control group: {df[df['treat']==0]['schid'].nunique()}")







# 1.1 baseline balance test - copy table1

def baseline_balance_analysis():
    """analyze of pre-treatment baseline equilibrium"""
    
    # screening pre-treatment data (time = 1)
    pre_data = df[df['time'] == 1].copy()
    
    # calculate the mean by treatment group
    pre_summary = pre_data.groupby('treat').agg({
        'teacher_attendance': ['mean', 'std', 'count'],
        'students': ['mean', 'std', 'count']
    }).round(3)
    
    print("=" * 60)
    print("Table 1: Baseline Balance Test - Pre-treatment Data")
    print("=" * 60)
    
    # Teacher attendance analysis
    treat_teacher = pre_data[pre_data['treat'] == 1]['teacher_attendance']
    control_teacher = pre_data[pre_data['treat'] == 0]['teacher_attendance']
    
    t_stat_teacher, p_val_teacher = stats.ttest_ind(treat_teacher, control_teacher)
    
    print("\nA. Teacher attendance rate")
    print(f"Mean of treatment group: {treat_teacher.mean():.3f} (n={len(treat_teacher)})")
    print(f"control group mean: {control_teacher.mean():.3f} (n={len(control_teacher)})")
    print(f"difference: {treat_teacher.mean() - control_teacher.mean():.3f}")
    print(f"t-statistic: {t_stat_teacher:.3f}, p值: {p_val_teacher:.3f}")
    
    # Student attendance analysis
    treat_students = pre_data[pre_data['treat'] == 1]['students']
    control_students = pre_data[pre_data['treat'] == 0]['students']
    
    t_stat_students, p_val_students = stats.ttest_ind(treat_students, control_students)
    
    print("\nB. Number of students present")
    print(f"Mean of treatment group: {treat_students.mean():.3f} (n={len(treat_students)})")
    print(f"control group mean: {control_students.mean():.3f} (n={len(control_students)})")
    print(f"difference: {treat_students.mean() - control_students.mean():.3f}")
    print(f"t-statistic: {t_stat_students:.3f}, p值: {p_val_students:.3f}")
    
    return {
        'teacher_t_stat': t_stat_teacher,
        'teacher_p_val': p_val_teacher,
        'students_t_stat': t_stat_students,
        'students_p_val': p_val_students
    }

# Perform baseline balance analysis
baseline_results = baseline_balance_analysis()


# 1.2 Treatment Efficacy Analysis - Copy Table 2

def treatment_effect_analysis():
    """Analyze treatment effects"""
    
    # Screening post-treatment data (time > 1)
    post_data = df[df['time'] > 1].copy()
    
    print("\n" + "=" * 60)
    print("Table 2: Analysis of Treatment Efficacy - Post-Treatment Data")
    print("=" * 60)
    
    # Teacher attendance rate treatment effect
    treat_teacher_post = post_data[post_data['treat'] == 1]['teacher_attendance']
    control_teacher_post = post_data[post_data['treat'] == 0]['teacher_attendance']
    
    t_stat_teacher_post, p_val_teacher_post = stats.ttest_ind(
        treat_teacher_post, control_teacher_post
    )
    
    teacher_effect = treat_teacher_post.mean() - control_teacher_post.mean()
    
    print("\nA. Therapeutic effect of teacher attendance rate")
    print(f"Mean of treatment group: {treat_teacher_post.mean():.3f} (n={len(treat_teacher_post)})")
    print(f"control group mean: {control_teacher_post.mean():.3f} (n={len(control_teacher_post)})")
    print(f"therapeutic effect: {teacher_effect:.3f}")
    print(f"t-statistic: {t_stat_teacher_post:.3f}, p值: {p_val_teacher_post:.3f}")
    
    # The therapeutic effect was calculated using regression analysis.
    model = smf.ols('teacher_attendance ~ treat', data=post_data).fit()
    
    print("\nRegression analysis results:")
    print(model.summary().tables[1])
    
    return {
        'treatment_effect': teacher_effect,
        'p_value': p_val_teacher_post,
        'regression_coef': model.params['treat'],
        'regression_se': model.bse['treat']
    }

# Perform treatment effect analysis
treatment_results = treatment_effect_analysis()




# Visual analysis

def create_visualizations():
    """Create analysis charts"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Comparison of teacher attendance rates before and after treatment
    pre_treat = df[(df['time'] == 1) & (df['treat'] == 1)]['teacher_attendance'].mean()
    pre_control = df[(df['time'] == 1) & (df['treat'] == 0)]['teacher_attendance'].mean()
    post_treat = df[(df['time'] > 1) & (df['treat'] == 1)]['teacher_attendance'].mean()
    post_control = df[(df['time'] > 1) & (df['treat'] == 0)]['teacher_attendance'].mean()
    
    categories = ['before treatment', 'After treatment']
    treat_values = [pre_treat, post_treat]
    control_values = [pre_control, post_control]
    
    x = np.arange(len(categories))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, treat_values, width, label='treatment group', alpha=0.7)
    axes[0, 0].bar(x + width/2, control_values, width, label='control group', alpha=0.7)
    axes[0, 0].set_title('Teacher attendance rate: Comparison before and after treatment')
    axes[0, 0].set_ylabel('Attendance')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(categories)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Therapeutic effects change over time
    time_effects = df[df['time'] > 1].groupby(['time', 'treat'])['teacher_attendance'].mean().unstack()
    axes[0, 1].plot(time_effects.index, time_effects[1], marker='o', label='treatment group')
    axes[0, 1].plot(time_effects.index, time_effects[0], marker='s', label='control group')
    axes[0, 1].set_title('Teacher attendance rate changes over time')
    axes[0, 1].set_xlabel('time')
    axes[0, 1].set_ylabel('Attendance')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Baseline balance test visualization
    pre_data = df[df['time'] == 1]
    sns.boxplot(data=pre_data, x='treat', y='teacher_attendance', ax=axes[1, 0])
    axes[1, 0].set_title('Baseline teacher attendance distribution')
    axes[1, 0].set_xlabel('Treatment group (1 = treatment, 0 = control)')
    axes[1, 0].set_ylabel('Teacher attendance rate')
    
    # 4. Treatment effect distribution
    post_data = df[df['time'] > 1]
    sns.boxplot(data=post_data, x='treat', y='teacher_attendance', ax=axes[1, 1])
    axes[1, 1].set_title('Teacher attendance rate distribution after treatment')
    axes[1, 1].set_xlabel('Treatment group (1 = treatment, 0 = control)')
    axes[1, 1].set_ylabel('Teacher attendance rate')
    
    plt.tight_layout()
    plt.savefig('treatment_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

# Create a visualizations
create_visualizations()



# Robustness check

def robustness_checks():
    """Perform robustness checks"""
    
    print("\n" + "=" * 60)
    print("Robustness check")
    print("=" * 60)
    
    # 1. Fixed effects model
    print("\n1. School fixed effects model:")
    fe_model = smf.ols('teacher_attendance ~ treat + C(schid)', 
                      data=df[df['time'] > 1]).fit()
    print(fe_model.summary().tables[1])
    
    # 2. Includes time fixed effects
    print("\n2. Time fixed effects model:")
    time_fe_model = smf.ols('teacher_attendance ~ treat + C(time)', 
                           data=df[df['time'] > 1]).fit()
    print(time_fe_model.summary().tables[1])
    
    # 3. Difference-in-differences model
    print("\n3. Difference-in-differences model (DID):")
    did_data = df.copy()
    did_data['post'] = (did_data['time'] > 1).astype(int)
    did_data['treat_x_post'] = did_data['treat'] * did_data['post']
    
    did_model = smf.ols('teacher_attendance ~ treat + post + treat_x_post', 
                       data=did_data).fit()
    print(did_model.summary().tables[1])

# Perform robustness checks
robustness_checks()