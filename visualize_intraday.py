import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Directories
RESULTS_DIR = Path("comparison_results_intraday")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)

def load_intraday_results():
    """Load intraday comparison results"""
    print("Loading intraday comparison results...")
    
    # Load summary
    summary_csv = RESULTS_DIR / "comparison_summary.csv"
    if not summary_csv.exists():
        print(f"ERROR: {summary_csv} not found!")
        print("Run benchmark_comparison_intraday.py first.")
        return None, None, None
    
    summary_df = pd.read_csv(summary_csv)
    
    # Load MAE by hour
    mae_by_hour_csv = RESULTS_DIR / "comparison_mae_by_hour.csv"
    mae_by_hour_df = None
    if mae_by_hour_csv.exists():
        mae_by_hour_df = pd.read_csv(mae_by_hour_csv)
    
    # Load detailed JSON
    json_file = RESULTS_DIR / "comparison_detailed.json"
    detailed_results = None
    if json_file.exists():
        with open(json_file, 'r') as f:
            detailed_results = json.load(f)
    
    print(f"Loaded {len(summary_df)} results")
    return summary_df, mae_by_hour_df, detailed_results

def plot_update_time_comparison(summary_df, output_file):
    """Compare performance across different update times"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Performance by Update Time (Time of Day)", fontsize=16, fontweight='bold')
    
    # Get unique update hours and scenarios
    scenarios = summary_df['Scenario'].unique()
    models = summary_df['Model'].unique()
    
    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}
    
    # 1. MAE by Update Hour (top left)
    ax1 = axes[0, 0]
    update_hour_avg = summary_df.groupby(['Update Hour', 'Model'])['MAE Mean'].mean().reset_index()
    
    for model in models:
        model_data = update_hour_avg[update_hour_avg['Model'] == model]
        ax1.plot(model_data['Update Hour'], model_data['MAE Mean'], 
                marker='o', linewidth=3, markersize=10, label=model,
                color=colors.get(model, 'gray'), alpha=0.8)
    
    ax1.set_xlabel("Update Hour (Time of Day)", fontweight='bold', fontsize=11)
    ax1.set_ylabel("Average MAE Mean", fontweight='bold', fontsize=11)
    ax1.set_title("Average MAE by Update Time", fontweight='bold', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(sorted(summary_df['Update Hour'].unique()))
    
    # Add hour labels
    hour_labels = [f"{int(h):02d}:00" for h in sorted(summary_df['Update Hour'].unique())]
    ax1.set_xticklabels(hour_labels)
    
    # 2. Bar comparison by scenario (top right)
    ax2 = axes[0, 1]
    scenario_avg = summary_df.groupby(['Scenario', 'Model'])['MAE Mean'].mean().reset_index()
    
    x = np.arange(len(scenarios))
    width = 0.35
    
    for i, model in enumerate(models):
        model_vals = []
        for scenario in scenarios:
            val = scenario_avg[(scenario_avg['Scenario'] == scenario) & 
                              (scenario_avg['Model'] == model)]['MAE Mean'].values
            model_vals.append(val[0] if len(val) > 0 else 0)
        
        offset = width * (i - 0.5)
        bars = ax2.bar(x + offset, model_vals, width, label=model, 
                      alpha=0.8, color=colors.get(model, 'gray'))
        
        # Add value labels
        for bar, val in zip(bars, model_vals):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    
    ax2.set_xlabel("Forecast Scenario", fontweight='bold', fontsize=11)
    ax2.set_ylabel("Average MAE Mean", fontweight='bold', fontsize=11)
    ax2.set_title("Average Performance by Scenario", fontweight='bold', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=15, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Improvement analysis (bottom left)
    ax3 = axes[1, 0]
    
    # Calculate improvement from midnight forecast
    midnight_data = summary_df[summary_df['Update Hour'] == 0].groupby('Model')['MAE Mean'].mean()
    
    improvement_data = []
    for model in models:
        midnight_mae = midnight_data.get(model, 0)
        if midnight_mae > 0:
            for hour in sorted(summary_df['Update Hour'].unique()):
                if hour > 0:
                    hour_mae = summary_df[(summary_df['Update Hour'] == hour) & 
                                         (summary_df['Model'] == model)]['MAE Mean'].mean()
                    improvement = ((midnight_mae - hour_mae) / midnight_mae) * 100
                    improvement_data.append({
                        'Model': model,
                        'Update Hour': hour,
                        'Improvement %': improvement
                    })
    
    if improvement_data:
        imp_df = pd.DataFrame(improvement_data)
        
        for model in models:
            model_imp = imp_df[imp_df['Model'] == model]
            ax3.plot(model_imp['Update Hour'], model_imp['Improvement %'],
                    marker='s', linewidth=3, markersize=10, label=model,
                    color=colors.get(model, 'gray'), alpha=0.8)
        
        ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax3.set_xlabel("Update Hour (Time of Day)", fontweight='bold', fontsize=11)
        ax3.set_ylabel("Improvement vs Midnight (%)", fontweight='bold', fontsize=11)
        ax3.set_title("Performance Improvement from Midnight Baseline", fontweight='bold', fontsize=12)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        hour_labels = [f"{int(h):02d}:00" for h in sorted(imp_df['Update Hour'].unique())]
        ax3.set_xticks(sorted(imp_df['Update Hour'].unique()))
        ax3.set_xticklabels(hour_labels)
    
    # 4. Distribution comparison (bottom right)
    ax4 = axes[1, 1]
    
    # Box plot by update hour
    update_hours = sorted(summary_df['Update Hour'].unique())
    data_for_box = []
    labels_for_box = []
    colors_for_box = []
    
    for hour in update_hours:
        for model in models:
            hour_model_data = summary_df[(summary_df['Update Hour'] == hour) & 
                                         (summary_df['Model'] == model)]['MAE Mean'].values
            if len(hour_model_data) > 0:
                data_for_box.append(hour_model_data)
                labels_for_box.append(f"{int(hour):02d}:00\n{model}")
                colors_for_box.append(colors.get(model, 'gray'))
    
    bp = ax4.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_for_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax4.set_ylabel("MAE Mean", fontweight='bold', fontsize=11)
    ax4.set_xlabel("Update Time & Model", fontweight='bold', fontsize=11)
    ax4.set_title("MAE Distribution by Update Time", fontweight='bold', fontsize=12)
    ax4.tick_params(axis='x', rotation=45, labelsize=8)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")

def plot_hourly_accuracy_by_update_time(mae_by_hour_df, summary_df, output_file):
    """Show how forecast accuracy varies by hour for different update times"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Hourly Forecast Accuracy by Update Time", fontsize=16, fontweight='bold')
    
    models = summary_df['Model'].unique()
    scenarios = summary_df['Scenario'].unique()
    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}
    
    # 1. TimesFM hourly MAE by scenario (top left)
    ax1 = axes[0, 0]
    for scenario in scenarios:
        scenario_data = mae_by_hour_df[(mae_by_hour_df['Model'] == 'TimesFM') & 
                                       (mae_by_hour_df['Scenario'] == scenario)]
        hourly_avg = scenario_data.groupby('Forecast Hour')['MAE'].mean()
        
        ax1.plot(hourly_avg.index, hourly_avg.values, 
                marker='o', linewidth=2.5, markersize=6, label=scenario, alpha=0.8)
    
    ax1.set_xlabel("Forecast Hour", fontweight='bold', fontsize=11)
    ax1.set_ylabel("Average MAE", fontweight='bold', fontsize=11)
    ax1.set_title("TimesFM: Hourly MAE by Scenario", fontweight='bold', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. SARIMAX hourly MAE by scenario (top right)
    ax2 = axes[0, 1]
    for scenario in scenarios:
        scenario_data = mae_by_hour_df[(mae_by_hour_df['Model'] == 'SARIMAX') & 
                                       (mae_by_hour_df['Scenario'] == scenario)]
        hourly_avg = scenario_data.groupby('Forecast Hour')['MAE'].mean()
        
        ax2.plot(hourly_avg.index, hourly_avg.values, 
                marker='s', linewidth=2.5, markersize=6, label=scenario, alpha=0.8)
    
    ax2.set_xlabel("Forecast Hour", fontweight='bold', fontsize=11)
    ax2.set_ylabel("Average MAE", fontweight='bold', fontsize=11)
    ax2.set_title("SARIMAX: Hourly MAE by Scenario", fontweight='bold', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. Heatmap: Scenario vs Forecast Hour (bottom left)
    ax3 = axes[1, 0]
    
    # Calculate average MAE by scenario and hour
    pivot_data = mae_by_hour_df.groupby(['Scenario', 'Forecast Hour'])['MAE'].mean().reset_index()
    pivot_table = pivot_data.pivot(index='Scenario', columns='Forecast Hour', values='MAE')
    
    im = ax3.imshow(pivot_table.values, cmap='RdYlGn_r', aspect='auto')
    ax3.set_xticks(np.arange(len(pivot_table.columns)))
    ax3.set_yticks(np.arange(len(pivot_table.index)))
    ax3.set_xticklabels(pivot_table.columns)
    ax3.set_yticklabels(pivot_table.index, fontsize=9)
    ax3.set_xlabel("Forecast Hour", fontweight='bold', fontsize=11)
    ax3.set_ylabel("Scenario", fontweight='bold', fontsize=11)
    ax3.set_title("MAE Heatmap: Scenario × Forecast Hour", fontweight='bold', fontsize=12)
    
    # Add text annotations for key cells
    for i in range(len(pivot_table.index)):
        for j in range(0, len(pivot_table.columns), 4):  # Every 4th hour
            text = ax3.text(j, i, f'{pivot_table.values[i, j]:.3f}',
                           ha="center", va="center", color="black", fontsize=7)
    
    plt.colorbar(im, ax=ax3, label='MAE')
    
    # 4. Hour-of-day performance (bottom right)
    ax4 = axes[1, 1]
    
    # Average MAE by absolute hour of day
    hour_of_day_avg = mae_by_hour_df.groupby(['Absolute Hour', 'Model'])['MAE'].mean().reset_index()
    
    for model in models:
        model_data = hour_of_day_avg[hour_of_day_avg['Model'] == model]
        ax4.plot(model_data['Absolute Hour'], model_data['MAE'],
                marker='o', linewidth=2.5, markersize=6, label=model,
                color=colors.get(model, 'gray'), alpha=0.8)
    
    ax4.set_xlabel("Hour of Day", fontweight='bold', fontsize=11)
    ax4.set_ylabel("Average MAE", fontweight='bold', fontsize=11)
    ax4.set_title("Forecast Accuracy by Hour of Day", fontweight='bold', fontsize=12)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(range(0, 24, 3))
    ax4.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)], rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")

def plot_scenario_comparison_matrix(summary_df, output_file):
    """Create comparison matrix showing which scenario performs best"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Scenario Performance Comparison Matrix", fontsize=16, fontweight='bold')
    
    scenarios = summary_df['Scenario'].unique()
    models = summary_df['Model'].unique()
    
    # 1. Win/Loss matrix (top left)
    ax1 = axes[0, 0]
    
    # For each configuration, determine which scenario won
    win_matrix = np.zeros((len(scenarios), len(scenarios)))
    
    configs = summary_df.groupby(['Context Hours', 'Num Covariates', 'Prediction Date', 'Model'])
    
    for config_key, config_group in configs:
        if len(config_group) > 1:
            best_scenario = config_group.loc[config_group['MAE Mean'].idxmin(), 'Scenario']
            for i, scenario_i in enumerate(scenarios):
                for j, scenario_j in enumerate(scenarios):
                    if i != j and scenario_i == best_scenario:
                        win_matrix[i, j] += 1
    
    im1 = ax1.imshow(win_matrix, cmap='Blues', aspect='auto')
    ax1.set_xticks(np.arange(len(scenarios)))
    ax1.set_yticks(np.arange(len(scenarios)))
    ax1.set_xticklabels(scenarios, rotation=45, ha='right', fontsize=9)
    ax1.set_yticklabels(scenarios, fontsize=9)
    ax1.set_xlabel("Lost To", fontweight='bold', fontsize=11)
    ax1.set_ylabel("Won Against", fontweight='bold', fontsize=11)
    ax1.set_title("Scenario Win/Loss Matrix", fontweight='bold', fontsize=12)
    
    for i in range(len(scenarios)):
        for j in range(len(scenarios)):
            if i != j:
                text = ax1.text(j, i, int(win_matrix[i, j]),
                               ha="center", va="center", color="white" if win_matrix[i, j] > 5 else "black",
                               fontweight='bold')
    
    plt.colorbar(im1, ax=ax1, label='Wins')
    
    # 2. Average rank by scenario (top right)
    ax2 = axes[0, 1]
    
    # Calculate rank for each configuration
    ranks = []
    for config_key, config_group in configs:
        config_group = config_group.sort_values('MAE Mean')
        for rank, (idx, row) in enumerate(config_group.iterrows(), 1):
            ranks.append({
                'Scenario': row['Scenario'],
                'Model': row['Model'],
                'Rank': rank
            })
    
    ranks_df = pd.DataFrame(ranks)
    avg_rank = ranks_df.groupby(['Scenario', 'Model'])['Rank'].mean().reset_index()
    
    x = np.arange(len(scenarios))
    width = 0.35
    
    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}
    for i, model in enumerate(models):
        model_ranks = []
        for scenario in scenarios:
            rank = avg_rank[(avg_rank['Scenario'] == scenario) & 
                           (avg_rank['Model'] == model)]['Rank'].values
            model_ranks.append(rank[0] if len(rank) > 0 else 0)
        
        offset = width * (i - 0.5)
        bars = ax2.bar(x + offset, model_ranks, width, label=model,
                      alpha=0.8, color=colors.get(model, 'gray'))
        
        for bar, val in zip(bars, model_ranks):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    
    ax2.set_xlabel("Scenario", fontweight='bold', fontsize=11)
    ax2.set_ylabel("Average Rank (lower = better)", fontweight='bold', fontsize=11)
    ax2.set_title("Average Performance Rank by Scenario", fontweight='bold', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=15, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.invert_yaxis()  # Lower rank is better
    
    # 3. Performance improvement heatmap (bottom left)
    ax3 = axes[1, 0]
    
    # Calculate improvement matrix: how much better is scenario i vs scenario j
    improvement_matrix = np.zeros((len(scenarios), len(scenarios)))
    
    for i, scenario_i in enumerate(scenarios):
        for j, scenario_j in enumerate(scenarios):
            if i != j:
                mae_i = summary_df[summary_df['Scenario'] == scenario_i]['MAE Mean'].mean()
                mae_j = summary_df[summary_df['Scenario'] == scenario_j]['MAE Mean'].mean()
                improvement = ((mae_j - mae_i) / mae_j) * 100
                improvement_matrix[i, j] = improvement
    
    im3 = ax3.imshow(improvement_matrix, cmap='RdYlGn', aspect='auto', vmin=-20, vmax=20)
    ax3.set_xticks(np.arange(len(scenarios)))
    ax3.set_yticks(np.arange(len(scenarios)))
    ax3.set_xticklabels(scenarios, rotation=45, ha='right', fontsize=9)
    ax3.set_yticklabels(scenarios, fontsize=9)
    ax3.set_xlabel("Compared To", fontweight='bold', fontsize=11)
    ax3.set_ylabel("This Scenario", fontweight='bold', fontsize=11)
    ax3.set_title("Improvement Matrix (% better/worse)", fontweight='bold', fontsize=12)
    
    for i in range(len(scenarios)):
        for j in range(len(scenarios)):
            if i != j:
                text = ax3.text(j, i, f'{improvement_matrix[i, j]:.1f}%',
                               ha="center", va="center", 
                               color="white" if abs(improvement_matrix[i, j]) > 10 else "black",
                               fontsize=9)
    
    plt.colorbar(im3, ax=ax3, label='% Improvement')
    
    # 4. Summary statistics table (bottom right)
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    
    # Create summary stats
    summary_stats = []
    for scenario in scenarios:
        scenario_data = summary_df[summary_df['Scenario'] == scenario]
        summary_stats.append([
            scenario,
            f"{scenario_data['MAE Mean'].mean():.4f}",
            f"{scenario_data['MAE Mean'].std():.4f}",
            f"{scenario_data['MAE Mean'].min():.4f}",
            f"{scenario_data['MAE Mean'].max():.4f}",
            f"{len(scenario_data)}"
        ])
    
    table = ax4.table(cellText=summary_stats,
                     colLabels=['Scenario', 'Mean MAE', 'Std', 'Min', 'Max', 'N'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.25, 0.15, 0.15, 0.15, 0.15, 0.1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color rows
    for i in range(1, len(summary_stats) + 1):
        for j in range(6):
            table[(i, j)].set_facecolor('#e8e8e8')
            table[(i, j)].set_alpha(0.5)
    
    ax4.set_title("Summary Statistics by Scenario", fontweight='bold', fontsize=11, pad=20)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")

def plot_context_and_update_time_interaction(summary_df, output_file):
    """Show how context window and update time interact"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Context Window × Update Time Interaction", fontsize=16, fontweight='bold')
    
    models = summary_df['Model'].unique()
    context_hours = sorted(summary_df['Context Hours'].unique())
    update_hours = sorted(summary_df['Update Hour'].unique())
    
    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}
    
    # 1. Context vs Update Time - TimesFM (top left)
    ax1 = axes[0, 0]
    timesfm_data = summary_df[summary_df['Model'] == 'TimesFM']
    
    for ctx in context_hours:
        ctx_data = timesfm_data[timesfm_data['Context Hours'] == ctx]
        update_avg = ctx_data.groupby('Update Hour')['MAE Mean'].mean()
        ax1.plot(update_avg.index, update_avg.values, 
                marker='o', linewidth=2.5, markersize=8, label=f'{ctx}h context', alpha=0.8)
    
    ax1.set_xlabel("Update Hour", fontweight='bold', fontsize=11)
    ax1.set_ylabel("Average MAE Mean", fontweight='bold', fontsize=11)
    ax1.set_title("TimesFM: Context × Update Time", fontweight='bold', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(update_hours)
    ax1.set_xticklabels([f"{int(h):02d}:00" for h in update_hours])
    
    # 2. Context vs Update Time - SARIMAX (top right)
    ax2 = axes[0, 1]
    sarimax_data = summary_df[summary_df['Model'] == 'SARIMAX']
    
    for ctx in context_hours:
        ctx_data = sarimax_data[sarimax_data['Context Hours'] == ctx]
        update_avg = ctx_data.groupby('Update Hour')['MAE Mean'].mean()
        ax2.plot(update_avg.index, update_avg.values, 
                marker='s', linewidth=2.5, markersize=8, label=f'{ctx}h context', alpha=0.8)
    
    ax2.set_xlabel("Update Hour", fontweight='bold', fontsize=11)
    ax2.set_ylabel("Average MAE Mean", fontweight='bold', fontsize=11)
    ax2.set_title("SARIMAX: Context × Update Time", fontweight='bold', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(update_hours)
    ax2.set_xticklabels([f"{int(h):02d}:00" for h in update_hours])
    
    # 3. Heatmap - TimesFM (bottom left)
    ax3 = axes[1, 0]
    pivot_timesfm = timesfm_data.pivot_table(
        values='MAE Mean',
        index='Context Hours',
        columns='Update Hour',
        aggfunc='mean'
    )
    
    im3 = ax3.imshow(pivot_timesfm.values, cmap='RdYlGn_r', aspect='auto')
    ax3.set_xticks(np.arange(len(pivot_timesfm.columns)))
    ax3.set_yticks(np.arange(len(pivot_timesfm.index)))
    ax3.set_xticklabels([f"{int(h):02d}:00" for h in pivot_timesfm.columns])
    ax3.set_yticklabels([f"{int(c)}h" for c in pivot_timesfm.index])
    ax3.set_xlabel("Update Hour", fontweight='bold', fontsize=11)
    ax3.set_ylabel("Context Hours", fontweight='bold', fontsize=11)
    ax3.set_title("TimesFM: Context × Update Heatmap", fontweight='bold', fontsize=12)
    
    for i in range(len(pivot_timesfm.index)):
        for j in range(len(pivot_timesfm.columns)):
            text = ax3.text(j, i, f'{pivot_timesfm.values[i, j]:.4f}',
                           ha="center", va="center", color="black", fontsize=9)
    
    plt.colorbar(im3, ax=ax3, label='MAE Mean')
    
    # 4. Heatmap - SARIMAX (bottom right)
    ax4 = axes[1, 1]
    pivot_sarimax = sarimax_data.pivot_table(
        values='MAE Mean',
        index='Context Hours',
        columns='Update Hour',
        aggfunc='mean'
    )
    
    im4 = ax4.imshow(pivot_sarimax.values, cmap='RdYlGn_r', aspect='auto')
    ax4.set_xticks(np.arange(len(pivot_sarimax.columns)))
    ax4.set_yticks(np.arange(len(pivot_sarimax.index)))
    ax4.set_xticklabels([f"{int(h):02d}:00" for h in pivot_sarimax.columns])
    ax4.set_yticklabels([f"{int(c)}h" for c in pivot_sarimax.index])
    ax4.set_xlabel("Update Hour", fontweight='bold', fontsize=11)
    ax4.set_ylabel("Context Hours", fontweight='bold', fontsize=11)
    ax4.set_title("SARIMAX: Context × Update Heatmap", fontweight='bold', fontsize=12)
    
    for i in range(len(pivot_sarimax.index)):
        for j in range(len(pivot_sarimax.columns)):
            text = ax4.text(j, i, f'{pivot_sarimax.values[i, j]:.4f}',
                           ha="center", va="center", color="black", fontsize=9)
    
    plt.colorbar(im4, ax=ax4, label='MAE Mean')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")

def main():
    """Generate all intraday comparison visualizations"""
    print("\n" + "="*60)
    print("Generating Intraday Forecast Comparison Visualizations")
    print("="*60 + "\n")
    
    # Load results
    summary_df, mae_by_hour_df, detailed_results = load_intraday_results()
    
    if summary_df is None:
        return
    
    print(f"Loaded {len(summary_df)} comparison results")
    print(f"Scenarios: {summary_df['Scenario'].unique()}")
    print(f"Models: {summary_df['Model'].unique()}")
    print(f"Update Hours: {sorted(summary_df['Update Hour'].unique())}\n")
    
    # Generate plots
    print("Generating visualizations...")
    
    plot_update_time_comparison(
        summary_df, 
        PLOTS_DIR / "update_time_comparison.png"
    )
    
    if mae_by_hour_df is not None:
        plot_hourly_accuracy_by_update_time(
            mae_by_hour_df, 
            summary_df,
            PLOTS_DIR / "hourly_accuracy_by_update_time.png"
        )
    
    plot_scenario_comparison_matrix(
        summary_df,
        PLOTS_DIR / "scenario_comparison_matrix.png"
    )
    
    plot_context_and_update_time_interaction(
        summary_df,
        PLOTS_DIR / "context_update_interaction.png"
    )
    
    print(f"\n{'='*60}")
    print("Visualization Complete!")
    print(f"{'='*60}")
    print(f"Plots saved to: {PLOTS_DIR.resolve()}")
    print("\nGenerated plots:")
    print("  1. update_time_comparison.png - Performance by time of day")
    print("  2. hourly_accuracy_by_update_time.png - Hour-by-hour analysis")
    print("  3. scenario_comparison_matrix.png - Win/loss and rankings")
    print("  4. context_update_interaction.png - Context × update time effects")

if __name__ == "__main__":
    main()
