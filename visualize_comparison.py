import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 7)

RESULTS_DIR = Path("comparison_results_intraday")
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)


def load_results():
    """Load comparison results"""
    summary_file = RESULTS_DIR / "comparison_summary.csv"
    mae_by_hour_file = RESULTS_DIR / "comparison_mae_by_hour.csv"
    detailed_file = RESULTS_DIR / "comparison_detailed.json"

    if not summary_file.exists():
        print(f"Error: {summary_file} not found. Run benchmark first.")
        return None, None, None

    summary_df = pd.read_csv(summary_file)
    mae_by_hour_df = pd.read_csv(mae_by_hour_file) if mae_by_hour_file.exists() else None

    with open(detailed_file, 'r') as f:
        detailed_results = json.load(f)

    return summary_df, mae_by_hour_df, detailed_results


def plot_model_comparison_bar(summary_df, output_file):
    """Side-by-side bar chart comparing models"""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    # Group by model
    model_stats = summary_df.groupby("Model").agg({
        "MAE Mean": ["mean", "std"],
        "RMSE Mean": ["mean", "std"],
        "Total Time (s)": "mean"
    })

    models = model_stats.index.tolist()
    x = np.arange(len(models))
    width = 0.6

    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}
    model_colors = [colors.get(m, 'gray') for m in models]

    # MAE comparison
    mae_means = model_stats[("MAE Mean", "mean")].values
    mae_stds = model_stats[("MAE Mean", "std")].values
    bars1 = ax1.bar(x, mae_means, width, yerr=mae_stds, capsize=5,
                    color=model_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel("MAE Mean", fontsize=12, fontweight='bold')
    ax1.set_title("Mean Absolute Error", fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars1, mae_means)):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + mae_stds[i],
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # RMSE comparison
    rmse_means = model_stats[("RMSE Mean", "mean")].values
    rmse_stds = model_stats[("RMSE Mean", "std")].values
    bars2 = ax2.bar(x, rmse_means, width, yerr=rmse_stds, capsize=5,
                    color=model_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel("RMSE Mean", fontsize=12, fontweight='bold')
    ax2.set_title("Root Mean Squared Error", fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')

    for i, (bar, val) in enumerate(zip(bars2, rmse_means)):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + rmse_stds[i],
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Execution time comparison
    times = model_stats[("Total Time (s)", "mean")].values
    bars3 = ax3.bar(x, times, width, color=model_colors, alpha=0.8,
                    edgecolor='black', linewidth=1.5)
    ax3.set_ylabel("Avg Execution Time (s)", fontsize=12, fontweight='bold')
    ax3.set_title("Computational Performance", fontsize=13, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars3, times):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{val:.2f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_mae_by_hour_comparison(mae_by_hour_df, summary_df, output_file):
    """Line plot comparing MAE by hour for both models"""
    fig, ax = plt.subplots(figsize=(14, 7))

    # Get best config for each model
    for model_type in summary_df["Model"].unique():
        model_summary = summary_df[summary_df["Model"] == model_type]
        best_config = model_summary.nsmallest(1, "MAE Mean")["Config ID"].iloc[0]

        config_data = mae_by_hour_df[mae_by_hour_df["Config ID"] == best_config]
        hourly_mae = config_data.groupby("Hour")["MAE"].mean()

        color = '#2E86AB' if model_type == 'TimesFM' else '#A23B72'
        marker = 'o' if model_type == 'TimesFM' else 's'

        ax.plot(hourly_mae.index, hourly_mae.values,
                marker=marker, label=f"{model_type} (Best Config)",
                linewidth=2.5, markersize=8, color=color, alpha=0.8)

    ax.set_xlabel("Forecast Hour", fontsize=13, fontweight='bold')
    ax.set_ylabel("MAE", fontsize=13, fontweight='bold')
    ax.set_title("MAE by Forecast Hour: TimesFM vs SARIMAX (Best Configurations)",
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_distribution_comparison(summary_df, output_file):
    """Box plot comparing error distributions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}

    # MAE distribution
    mae_data = [summary_df[summary_df["Model"] == m]["MAE Mean"].values
                for m in summary_df["Model"].unique()]
    bp1 = ax1.boxplot(mae_data, labels=summary_df["Model"].unique(),
                      patch_artist=True, widths=0.6)

    for patch, model in zip(bp1['boxes'], summary_df["Model"].unique()):
        patch.set_facecolor(colors.get(model, 'gray'))
        patch.set_alpha(0.7)

    ax1.set_ylabel("MAE Mean", fontsize=12, fontweight='bold')
    ax1.set_title("MAE Distribution Comparison", fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    # RMSE distribution
    rmse_data = [summary_df[summary_df["Model"] == m]["RMSE Mean"].values
                 for m in summary_df["Model"].unique()]
    bp2 = ax2.boxplot(rmse_data, labels=summary_df["Model"].unique(),
                      patch_artist=True, widths=0.6)

    for patch, model in zip(bp2['boxes'], summary_df["Model"].unique()):
        patch.set_facecolor(colors.get(model, 'gray'))
        patch.set_alpha(0.7)

    ax2.set_ylabel("RMSE Mean", fontsize=12, fontweight='bold')
    ax2.set_title("RMSE Distribution Comparison", fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_forecast_comparison(detailed_results, output_file):
    """Side-by-side forecast vs actual for best TimesFM and SARIMAX"""
    # Get best config for each model
    timesfm_results = [r for r in detailed_results if r['model_type'] == 'TimesFM']
    sarimax_results = [r for r in detailed_results if r['model_type'] == 'SARIMAX']

    if not timesfm_results or not sarimax_results:
        print("Need both TimesFM and SARIMAX results for comparison")
        return

    best_timesfm = min(timesfm_results, key=lambda x: x['mae_mean'])
    best_sarimax = min(sarimax_results, key=lambda x: x['mae_mean'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # TimesFM plot
    hours = range(1, best_timesfm['horizon_hours'] + 1)
    ax1.plot(hours, best_timesfm['actual_values'], 'o-',
             label='Actual', linewidth=2.5, markersize=7, color='black')
    ax1.plot(hours, best_timesfm['forecast_values'], 's--',
             label='TimesFM Forecast', linewidth=2.5, markersize=7,
             color='#2E86AB', alpha=0.8)
    ax1.fill_between(hours, best_timesfm['forecast_values'],
                     best_timesfm['actual_values'], alpha=0.2, color='#2E86AB')

    ax1.set_title(f"TimesFM Best Config\nMAE: {best_timesfm['mae_mean']:.4f}, "
                  f"RMSE: {best_timesfm['rmse_mean']:.4f}",
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel("Forecast Hour", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Value", fontsize=11, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # SARIMAX plot
    ax2.plot(hours, best_sarimax['actual_values'], 'o-',
             label='Actual', linewidth=2.5, markersize=7, color='black')
    ax2.plot(hours, best_sarimax['forecast_values'], 's--',
             label='SARIMAX Forecast', linewidth=2.5, markersize=7,
             color='#A23B72', alpha=0.8)
    ax2.fill_between(hours, best_sarimax['forecast_values'],
                     best_sarimax['actual_values'], alpha=0.2, color='#A23B72')

    ax2.set_title(f"SARIMAX Best Config\nMAE: {best_sarimax['mae_mean']:.4f}, "
                  f"RMSE: {best_sarimax['rmse_mean']:.4f}",
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel("Forecast Hour", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Value", fontsize=11, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_overlay_comparison(detailed_results, output_file):
    """Overlay best forecasts from both models on same plot"""
    timesfm_results = [r for r in detailed_results if r['model_type'] == 'TimesFM']
    sarimax_results = [r for r in detailed_results if r['model_type'] == 'SARIMAX']

    if not timesfm_results or not sarimax_results:
        return

    best_timesfm = min(timesfm_results, key=lambda x: x['mae_mean'])
    best_sarimax = min(sarimax_results, key=lambda x: x['mae_mean'])

    fig, ax = plt.subplots(figsize=(14, 7))

    hours = range(1, best_timesfm['horizon_hours'] + 1)

    # Plot all three lines
    ax.plot(hours, best_timesfm['actual_values'], 'o-',
            label='Actual', linewidth=3, markersize=8, color='black', zorder=3)
    ax.plot(hours, best_timesfm['forecast_values'], 's--',
            label=f"TimesFM (MAE: {best_timesfm['mae_mean']:.4f})",
            linewidth=2.5, markersize=7, color='#2E86AB', alpha=0.8, zorder=2)
    ax.plot(hours, best_sarimax['forecast_values'], '^--',
            label=f"SARIMAX (MAE: {best_sarimax['mae_mean']:.4f})",
            linewidth=2.5, markersize=7, color='#A23B72', alpha=0.8, zorder=1)

    ax.set_title("Model Comparison: Best Configurations Overlay",
                 fontsize=14, fontweight='bold')
    ax.set_xlabel("Forecast Hour", fontsize=12, fontweight='bold')
    ax.set_ylabel("Value", fontsize=12, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_context_comparison(summary_df, output_file):
    """Compare how context hours affect each model"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}

    for model_type in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model_type]
        context_avg = model_data.groupby("Context Hours")["MAE Mean"].mean()

        ax1.plot(context_avg.index, context_avg.values,
                 marker='o', label=model_type, linewidth=2.5, markersize=8,
                 color=colors.get(model_type, 'gray'), alpha=0.8)

    ax1.set_xlabel("Context Hours", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Average MAE Mean", fontsize=12, fontweight='bold')
    ax1.set_title("Impact of Context Window Length", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Covariates impact
    for model_type in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model_type]
        cov_avg = model_data.groupby("Num Covariates")["MAE Mean"].mean()

        ax2.plot(cov_avg.index, cov_avg.values,
                 marker='o', label=model_type, linewidth=2.5, markersize=8,
                 color=colors.get(model_type, 'gray'), alpha=0.8)

    ax2.set_xlabel("Number of Covariates", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Average MAE Mean", fontsize=12, fontweight='bold')
    ax2.set_title("Impact of Covariate Count", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_winner_matrix(summary_df, output_file):
    """Show which model wins for each configuration combination"""
    # Create pivot showing winner
    comparison = []

    for (ctx, cov, date), group in summary_df.groupby(["Context Hours", "Num Covariates", "Prediction Date"]):
        if len(group) >= 2:
            best_model = group.nsmallest(1, "MAE Mean")["Model"].iloc[0]
            mae_diff = group["MAE Mean"].max() - group["MAE Mean"].min()

            comparison.append({
                "Context Hours": ctx,
                "Num Covariates": cov,
                "Prediction Date": date,
                "Winner": best_model,
                "MAE Difference": mae_diff
            })

    if not comparison:
        print("Not enough data for winner matrix")
        return

    comp_df = pd.DataFrame(comparison)

    # Create summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Winner counts
    winner_counts = comp_df["Winner"].value_counts()
    colors_list = [{'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}.get(m, 'gray')
                   for m in winner_counts.index]

    bars = ax1.bar(winner_counts.index, winner_counts.values,
                   color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel("Number of Wins", fontsize=12, fontweight='bold')
    ax1.set_title("Model Wins Across All Configurations", fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars, winner_counts.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{val}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Average MAE difference when each model wins
    avg_diff = comp_df.groupby("Winner")["MAE Difference"].mean()
    bars2 = ax2.bar(avg_diff.index, avg_diff.values,
                    color=colors_list, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel("Average MAE Difference", fontsize=12, fontweight='bold')
    ax2.set_title("Average Margin of Victory", fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars2, avg_diff.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_average_performance_by_config(summary_df, output_file):
    """Comprehensive average performance charts for all configuration dimensions"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}

    # 1. By Model (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    model_avg = summary_df.groupby("Model").agg({
        "MAE Mean": "mean",
        "RMSE Mean": "mean"
    })
    x = np.arange(len(model_avg))
    width = 0.35
    bars1 = ax1.bar(x - width / 2, model_avg["MAE Mean"], width,
                    label='MAE Mean', alpha=0.8,
                    color=[colors.get(m, 'gray') for m in model_avg.index])
    bars2 = ax1.bar(x + width / 2, model_avg["RMSE Mean"], width,
                    label='RMSE Mean', alpha=0.8,
                    color=[colors.get(m, 'gray') for m in model_avg.index],
                    edgecolor='black', linewidth=1)
    ax1.set_xlabel("Model", fontweight='bold')
    ax1.set_ylabel("Average Error", fontweight='bold')
    ax1.set_title("Average Performance by Model", fontweight='bold', fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_avg.index)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.4f}', ha='center', va='bottom', fontsize=8)

    # 2. By Context Hours (top middle)
    ax2 = fig.add_subplot(gs[0, 1])
    for model_type in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model_type]
        context_avg = model_data.groupby("Context Hours")["MAE Mean"].mean()
        ax2.plot(context_avg.index, context_avg.values,
                 marker='o', label=model_type, linewidth=2.5, markersize=8,
                 color=colors.get(model_type, 'gray'), alpha=0.8)
    ax2.set_xlabel("Context Hours", fontweight='bold')
    ax2.set_ylabel("Average MAE Mean", fontweight='bold')
    ax2.set_title("Average Performance by Context Window", fontweight='bold', fontsize=11)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. By Number of Covariates (top right)
    ax3 = fig.add_subplot(gs[0, 2])
    for model_type in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model_type]
        cov_avg = model_data.groupby("Num Covariates")["MAE Mean"].mean()
        ax3.plot(cov_avg.index, cov_avg.values,
                 marker='s', label=model_type, linewidth=2.5, markersize=8,
                 color=colors.get(model_type, 'gray'), alpha=0.8)
    ax3.set_xlabel("Number of Covariates", fontweight='bold')
    ax3.set_ylabel("Average MAE Mean", fontweight='bold')
    ax3.set_title("Average Performance by Covariate Count", fontweight='bold', fontsize=11)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. By Specific Covariate Sets (middle left)
    ax4 = fig.add_subplot(gs[1, 0])
    cov_set_avg = summary_df.groupby(["Model", "Covariates"]).agg({
        "MAE Mean": "mean"
    }).reset_index()

    # Get unique covariate sets and limit to top 6 for readability
    unique_covs = summary_df["Covariates"].value_counts().head(6).index.tolist()
    plot_data = cov_set_avg[cov_set_avg["Covariates"].isin(unique_covs)]

    # Group by covariate set
    x_pos = np.arange(len(unique_covs))
    width = 0.35

    for i, model in enumerate(plot_data["Model"].unique()):
        model_vals = []
        for cov in unique_covs:
            val = plot_data[(plot_data["Model"] == model) &
                            (plot_data["Covariates"] == cov)]["MAE Mean"].values
            model_vals.append(val[0] if len(val) > 0 else 0)

        offset = width * (i - 0.5)
        ax4.bar(x_pos + offset, model_vals, width,
                label=model, alpha=0.8, color=colors.get(model, 'gray'))

    ax4.set_xlabel("Covariate Sets", fontweight='bold', fontsize=9)
    ax4.set_ylabel("Average MAE Mean", fontweight='bold', fontsize=9)
    ax4.set_title("Average Performance by Covariate Set (Top 6)", fontweight='bold', fontsize=10)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([c[:20] + '...' if len(c) > 20 else c for c in unique_covs],
                        rotation=45, ha='right', fontsize=7)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')

    # 5. By Prediction Date (middle middle)
    ax5 = fig.add_subplot(gs[1, 1])
    for model_type in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model_type]
        date_avg = model_data.groupby("Prediction Date")["MAE Mean"].mean()
        ax5.plot(range(len(date_avg)), date_avg.values,
                 marker='^', label=model_type, linewidth=2.5, markersize=8,
                 color=colors.get(model_type, 'gray'), alpha=0.8)
    ax5.set_xlabel("Prediction Date", fontweight='bold')
    ax5.set_ylabel("Average MAE Mean", fontweight='bold')
    ax5.set_title("Average Performance by Prediction Date", fontweight='bold', fontsize=11)
    ax5.set_xticks(range(len(date_avg)))
    ax5.set_xticklabels(date_avg.index, rotation=45, ha='right')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. SARIMAX Orders (middle right) - if present
    ax6 = fig.add_subplot(gs[1, 2])
    if "Config ID" in summary_df.columns:
        sarimax_data = summary_df[summary_df["Model"] == "SARIMAX"].copy()
        if len(sarimax_data) > 0:
            # Extract SARIMAX order from config ID
            sarimax_data["Order"] = sarimax_data["Config ID"].str.extract(r'\(([\d, ]+)\)_\(([\d, ]+)\)')[0] + "_" + \
                                    sarimax_data["Config ID"].str.extract(r'\(([\d, ]+)\)_\(([\d, ]+)\)')[1]

            order_avg = sarimax_data.groupby("Order")["MAE Mean"].mean().sort_values()

            if len(order_avg) > 0:
                bars = ax6.barh(range(len(order_avg)), order_avg.values,
                                color='#A23B72', alpha=0.8)
                ax6.set_yticks(range(len(order_avg)))
                ax6.set_yticklabels([o.replace('_', '\n') for o in order_avg.index], fontsize=8)
                ax6.set_xlabel("Average MAE Mean", fontweight='bold')
                ax6.set_title("Average Performance by SARIMAX Order", fontweight='bold', fontsize=11)
                ax6.grid(True, alpha=0.3, axis='x')

                # Add value labels
                for i, (bar, val) in enumerate(zip(bars, order_avg.values)):
                    ax6.text(val, i, f' {val:.4f}', va='center', fontsize=8)
            else:
                ax6.text(0.5, 0.5, "No SARIMAX\nOrders Found",
                         ha='center', va='center', transform=ax6.transAxes)
                ax6.set_title("SARIMAX Orders", fontweight='bold', fontsize=11)
        else:
            ax6.text(0.5, 0.5, "No SARIMAX\nResults",
                     ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title("SARIMAX Orders", fontweight='bold', fontsize=11)

    # 7. Model + Context Hours interaction (bottom left)
    ax7 = fig.add_subplot(gs[2, 0])
    interaction_data = summary_df.groupby(["Model", "Context Hours"])["MAE Mean"].mean().reset_index()
    pivot = interaction_data.pivot(index="Context Hours", columns="Model", values="MAE Mean")

    x = np.arange(len(pivot.index))
    width = 0.35
    for i, model in enumerate(pivot.columns):
        offset = width * (i - 0.5)
        ax7.bar(x + offset, pivot[model].values, width,
                label=model, alpha=0.8, color=colors.get(model, 'gray'))

    ax7.set_xlabel("Context Hours", fontweight='bold')
    ax7.set_ylabel("Average MAE Mean", fontweight='bold')
    ax7.set_title("Model × Context Hours Interaction", fontweight='bold', fontsize=11)
    ax7.set_xticks(x)
    ax7.set_xticklabels(pivot.index)
    ax7.legend()
    ax7.grid(True, alpha=0.3, axis='y')

    # 8. Model + Covariates interaction (bottom middle)
    ax8 = fig.add_subplot(gs[2, 1])
    interaction_data2 = summary_df.groupby(["Model", "Num Covariates"])["MAE Mean"].mean().reset_index()
    pivot2 = interaction_data2.pivot(index="Num Covariates", columns="Model", values="MAE Mean")

    x = np.arange(len(pivot2.index))
    width = 0.35
    for i, model in enumerate(pivot2.columns):
        offset = width * (i - 0.5)
        ax8.bar(x + offset, pivot2[model].values, width,
                label=model, alpha=0.8, color=colors.get(model, 'gray'))

    ax8.set_xlabel("Number of Covariates", fontweight='bold')
    ax8.set_ylabel("Average MAE Mean", fontweight='bold')
    ax8.set_title("Model × Covariate Count Interaction", fontweight='bold', fontsize=11)
    ax8.set_xticks(x)
    ax8.set_xticklabels(pivot2.index)
    ax8.legend()
    ax8.grid(True, alpha=0.3, axis='y')

    # 9. Summary Statistics Table (bottom right)
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('tight')
    ax9.axis('off')

    # Create summary statistics
    summary_stats = []
    for model in summary_df["Model"].unique():
        model_data = summary_df[summary_df["Model"] == model]
        summary_stats.append([
            model,
            f"{model_data['MAE Mean'].mean():.4f}",
            f"{model_data['MAE Mean'].std():.4f}",
            f"{model_data['MAE Mean'].min():.4f}",
            f"{model_data['MAE Mean'].max():.4f}",
            f"{len(model_data)}"
        ])

    table = ax9.table(cellText=summary_stats,
                      colLabels=['Model', 'Mean', 'Std', 'Min', 'Max', 'N'],
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.15, 0.15, 0.15, 0.15, 0.15, 0.1])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # Style header
    for i in range(6):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Color rows by model
    for i, model in enumerate(summary_df["Model"].unique(), 1):
        for j in range(6):
            table[(i, j)].set_facecolor(colors.get(model, 'gray'))
            table[(i, j)].set_alpha(0.3)

    ax9.set_title("Summary Statistics (MAE Mean)", fontweight='bold', fontsize=11, pad=20)

    plt.suptitle("Comprehensive Average Performance Analysis",
                 fontsize=16, fontweight='bold', y=0.995)

    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def plot_detailed_config_breakdown(summary_df, output_file):
    """Detailed breakdown showing average performance for each unique configuration aspect"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("Detailed Configuration Performance Breakdown", fontsize=16, fontweight='bold')

    colors = {'TimesFM': '#2E86AB', 'SARIMAX': '#A23B72'}

    # 1. Context Hours - Detailed (top left)
    ax1 = axes[0, 0]
    context_detail = summary_df.groupby(["Context Hours", "Model"]).agg({
        "MAE Mean": ["mean", "std", "count"]
    }).reset_index()
    context_detail.columns = ["Context Hours", "Model", "Mean", "Std", "Count"]

    for model in context_detail["Model"].unique():
        model_data = context_detail[context_detail["Model"] == model]
        ax1.errorbar(model_data["Context Hours"], model_data["Mean"],
                     yerr=model_data["Std"], marker='o', markersize=10,
                     label=f"{model} (n={model_data['Count'].iloc[0]})",
                     linewidth=2.5, capsize=5, capthick=2,
                     color=colors.get(model, 'gray'), alpha=0.8)

    ax1.set_xlabel("Context Hours", fontsize=12, fontweight='bold')
    ax1.set_ylabel("MAE Mean (± Std)", fontsize=12, fontweight='bold')
    ax1.set_title("Performance by Context Window (with error bars)", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 2. Covariate Count - Detailed (top right)
    ax2 = axes[0, 1]
    cov_detail = summary_df.groupby(["Num Covariates", "Model"]).agg({
        "MAE Mean": ["mean", "std", "count"]
    }).reset_index()
    cov_detail.columns = ["Num Covariates", "Model", "Mean", "Std", "Count"]

    for model in cov_detail["Model"].unique():
        model_data = cov_detail[cov_detail["Model"] == model]
        ax2.errorbar(model_data["Num Covariates"], model_data["Mean"],
                     yerr=model_data["Std"], marker='s', markersize=10,
                     label=f"{model} (n={model_data['Count'].iloc[0]})",
                     linewidth=2.5, capsize=5, capthick=2,
                     color=colors.get(model, 'gray'), alpha=0.8)

    ax2.set_xlabel("Number of Covariates", fontsize=12, fontweight='bold')
    ax2.set_ylabel("MAE Mean (± Std)", fontsize=12, fontweight='bold')
    ax2.set_title("Performance by Covariate Count (with error bars)", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 3. All Context Hours - Box plot (bottom left)
    ax3 = axes[1, 0]
    context_vals = summary_df["Context Hours"].unique()
    context_vals.sort()

    data_for_box = []
    labels_for_box = []
    colors_for_box = []

    for ctx in context_vals:
        for model in summary_df["Model"].unique():
            model_ctx_data = summary_df[(summary_df["Context Hours"] == ctx) &
                                        (summary_df["Model"] == model)]["MAE Mean"].values
            if len(model_ctx_data) > 0:
                data_for_box.append(model_ctx_data)
                labels_for_box.append(f"{ctx}h\n{model}")
                colors_for_box.append(colors.get(model, 'gray'))

    bp = ax3.boxplot(data_for_box, labels=labels_for_box, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors_for_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax3.set_ylabel("MAE Mean", fontsize=12, fontweight='bold')
    ax3.set_title("MAE Distribution by Context Hours and Model", fontsize=13, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45, labelsize=8)
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. All Covariate Counts - Box plot (bottom right)
    ax4 = axes[1, 1]
    cov_vals = summary_df["Num Covariates"].unique()
    cov_vals.sort()

    data_for_box2 = []
    labels_for_box2 = []
    colors_for_box2 = []

    for cov in cov_vals:
        for model in summary_df["Model"].unique():
            model_cov_data = summary_df[(summary_df["Num Covariates"] == cov) &
                                        (summary_df["Model"] == model)]["MAE Mean"].values
            if len(model_cov_data) > 0:
                data_for_box2.append(model_cov_data)
                labels_for_box2.append(f"{int(cov)} cov\n{model}")
                colors_for_box2.append(colors.get(model, 'gray'))

    bp2 = ax4.boxplot(data_for_box2, labels=labels_for_box2, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors_for_box2):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax4.set_ylabel("MAE Mean", fontsize=12, fontweight='bold')
    ax4.set_title("MAE Distribution by Covariate Count and Model", fontsize=13, fontweight='bold')
    ax4.tick_params(axis='x', rotation=45, labelsize=8)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_file}")


def main():
    """Generate all comparison visualizations"""
    print("\n" + "=" * 60)
    print("Generating TimesFM vs SARIMAX Comparison Visualizations")
    print("=" * 60 + "\n")

    # Load results
    summary_df, mae_by_hour_df, detailed_results = load_results()

    if summary_df is None:
        return

    print(f"Loaded {len(summary_df)} comparison results\n")

    # Generate plots
    plot_model_comparison_bar(summary_df, PLOTS_DIR / "model_comparison_bar.png")
    plot_distribution_comparison(summary_df, PLOTS_DIR / "distribution_comparison.png")
    plot_context_comparison(summary_df, PLOTS_DIR / "context_covariate_comparison.png")
    plot_winner_matrix(summary_df, PLOTS_DIR / "winner_analysis.png")

    # NEW: Comprehensive average performance charts
    plot_average_performance_by_config(summary_df, PLOTS_DIR / "average_performance_comprehensive.png")
    plot_detailed_config_breakdown(summary_df, PLOTS_DIR / "config_breakdown_detailed.png")

    if mae_by_hour_df is not None:
        plot_mae_by_hour_comparison(mae_by_hour_df, summary_df,
                                    PLOTS_DIR / "mae_by_hour_comparison.png")

    if detailed_results:
        plot_forecast_comparison(detailed_results, PLOTS_DIR / "forecast_comparison.png")
        plot_overlay_comparison(detailed_results, PLOTS_DIR / "forecast_overlay.png")

    print(f"\n{'=' * 60}")
    print("Visualization Complete!")
    print(f"{'=' * 60}")
    print(f"Plots saved to: {PLOTS_DIR.resolve()}")


if __name__ == "__main__":
    main()