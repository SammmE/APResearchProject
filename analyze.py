import sqlite3
import pandas as pd
import numpy as np
import os
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def calc_eta_squared(df, group_col, val_col):
    formula = f"{val_col} ~ C({group_col})"
    model = ols(formula, data=df).fit()
    aov_table = sm.stats.anova_lm(model, typ=2)
    # SSR / SST
    ssr = aov_table['sum_sq'].iloc[0]
    sst = sum(aov_table['sum_sq'])
    return ssr / sst if sst != 0 else 0

def main():
    ensure_dir('results')
    
    conn = sqlite3.connect('data.db')
    
    # 1. Load Data
    df_games = pd.read_sql_query("SELECT * FROM games WHERE ended_at IS NOT NULL", conn)
    df_strats = pd.read_sql_query("SELECT * FROM strats", conn)
    df_judge = pd.read_sql_query("SELECT * FROM judge_scores", conn)
    conn.close()
    
    print(f"Loaded {len(df_games)} completed games.")
    
    if len(df_games) == 0:
        print("No completed games found. Exiting.")
        return
        
    with open("results/analysis_results.md", "w") as f:
        f.write("# Catan Research Data Analysis Results\n\n")
        f.write(f"Total Games Analyzed: {len(df_games)}\n\n")
        
        # --- Strategic Persistence Analysis ---
        print("Running Strategic Persistence Analysis...")
        f.write("## 1. Strategic Persistence\n\n")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        game_persistence = []
        trajectories = []
        
        for game_id, group in df_strats.groupby('game_id'):
            group = group.sort_values('turn_checkpoint')
            if len(group) == 0:
                continue
            
            strats = group['strategy_text'].tolist()
            turns = group['turn_checkpoint'].tolist()
            embeddings = model.encode(strats)
            
            # Pairwise similarity
            if len(strats) > 1:
                sim_matrix = cosine_similarity(embeddings)
                idx = np.triu_indices(len(strats), k=1)
                mean_sim = np.mean(sim_matrix[idx])
            else:
                mean_sim = np.nan
            
            # Handle potential mismatch if game is not in df_games
            cond_matches = df_games[df_games['game_id'] == game_id]['memory_type'].values
            if len(cond_matches) == 0:
                continue
            cond = cond_matches[0]
                
            game_persistence.append({'game_id': game_id, 'condition': cond, 'mean_sim': mean_sim})
            
            # Trajectory
            base_emb = embeddings[0].reshape(1, -1)
            for i in range(1, len(strats)):
                sim = cosine_similarity(base_emb, embeddings[i].reshape(1, -1))[0, 0]
                trajectories.append({'game_id': game_id, 'condition': cond, 'turn': turns[i], 'sim_to_base': sim})
                
        df_persist = pd.DataFrame(game_persistence).dropna()
        df_traj = pd.DataFrame(trajectories)
        
        if not df_persist.empty and len(df_persist['condition'].unique()) > 1:
            groups = [group['mean_sim'].values for name, group in df_persist.groupby('condition')]
            f_stat, p_val = stats.f_oneway(*groups)
            eta_sq = calc_eta_squared(df_persist, 'condition', 'mean_sim')
            
            f.write(f"**Mean Pairwise Cosine Similarity ANOVA**: F = {f_stat:.4f}, p = {p_val:.4g}, $\\eta^2$ = {eta_sq:.4f}\n\n")
            
            tukey = pairwise_tukeyhsd(endog=df_persist['mean_sim'], groups=df_persist['condition'], alpha=0.05)
            f.write("**Tukey's HSD Post-hoc Test**:\n```text\n")
            f.write(str(tukey))
            f.write("\n```\n\n")
        else:
            f.write("Not enough data to run ANOVA for Strategic Persistence.\n\n")
            
        if not df_traj.empty:
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=df_traj, x='turn', y='sim_to_base', hue='condition', marker='o')
            plt.title('Strategy-to-Baseline Cosine Similarity Trajectory')
            plt.ylabel('Cosine Similarity to Turn 0')
            plt.xlabel('Turn Checkpoint')
            plt.savefig('results/strategic_persistence_trajectory.png')
            plt.close()
        
        # --- Action Alignment Analysis ---
        print("Running Action Alignment Analysis...")
        f.write("## 2. Action Alignment\n\n")
        df_align = df_judge.merge(df_games[['game_id', 'memory_type']], on='game_id')
        
        if not df_align.empty:
            df_align_agg = df_align.groupby(['game_id', 'memory_type'])['alignment_score'].mean().reset_index()
            
            if len(df_align_agg['memory_type'].unique()) > 1:
                groups_align = [group['alignment_score'].values for name, group in df_align_agg.groupby('memory_type')]
                f_stat_a, p_val_a = stats.f_oneway(*groups_align)
                eta_sq_a = calc_eta_squared(df_align_agg, 'memory_type', 'alignment_score')
                
                f.write(f"**Action Alignment Score ANOVA**: F = {f_stat_a:.4f}, p = {p_val_a:.4g}, $\\eta^2$ = {eta_sq_a:.4f}\n\n")
                
                tukey_a = pairwise_tukeyhsd(endog=df_align_agg['alignment_score'], groups=df_align_agg['memory_type'], alpha=0.05)
                f.write("**Tukey's HSD Post-hoc Test**:\n```text\n")
                f.write(str(tukey_a))
                f.write("\n```\n\n")
            
            plt.figure(figsize=(8, 6))
            sns.boxplot(data=df_align_agg, x='memory_type', y='alignment_score')
            plt.title('Mean Action Alignment Score per Trial')
            plt.ylabel('Alignment Score')
            plt.xlabel('Condition')
            plt.savefig('results/action_alignment_boxplot.png')
            plt.close()
        else:
            f.write("No action alignment data available.\n\n")
        
        # --- Win Efficiency Analysis ---
        print("Running Win Efficiency Analysis...")
        f.write("## 3. Win Efficiency\n\n")
        if 'timed_out' not in df_games.columns:
            df_games['timed_out'] = 0
            
        df_games['win'] = (df_games['agent_final_vp'] >= 10) & (df_games['timed_out'] == 0) & (df_games['total_turns'] <= 150)
        
        win_rates = df_games.groupby('memory_type')['win'].mean().reset_index()
        f.write("**Win Rates by Condition**:\n")
        for _, row in win_rates.iterrows():
            f.write(f"- {row['memory_type']}: {row['win']*100:.2f}%\n")
        f.write("\n")
        
        # Win Rate Chi-Square Test
        win_counts = df_games.groupby(['memory_type', 'win']).size().unstack(fill_value=0)
        for col in [True, False]:
            if col not in win_counts.columns:
                win_counts[col] = 0
        observed = np.array([win_counts[True].values, win_counts[False].values]).T
        if len(win_counts) > 1:
            chi2, p_chi2, dof, expected = stats.chi2_contingency(observed)
            f.write(f"**Win Rate Chi-Square Test**: $\\chi^2$ = {chi2:.4f}, p = {p_chi2:.4g}, dof = {dof}\n\n")
        
        df_winners = df_games[df_games['win']].copy()
        
        if len(df_winners['memory_type'].unique()) > 1:
            groups_turns = [group['total_turns'].values for name, group in df_winners.groupby('memory_type') if len(group)>0]
            f_stat_w, p_val_w = stats.f_oneway(*groups_turns)
            
            eta_sq_w = calc_eta_squared(df_winners, 'memory_type', 'total_turns')
            
            f.write(f"**Turns-to-Win ANOVA (Winning Games Only)**: F = {f_stat_w:.4f}, p = {p_val_w:.4g}, $\\eta^2$ = {eta_sq_w:.4f}\n\n")
            
            try:
                tukey_w = pairwise_tukeyhsd(endog=df_winners['total_turns'], groups=df_winners['memory_type'], alpha=0.05)
                f.write("**Tukey's HSD Post-hoc Test**:\n```text\n")
                f.write(str(tukey_w))
                f.write("\n```\n")
            except Exception as e:
                f.write(f"Could not perform Tukey: {e}\n")
        else:
            f.write("Not enough groups with winning games to run ANOVA for turns-to-win.\n\n")
            
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        sns.barplot(data=win_rates, x='memory_type', y='win', ax=axes[0])
        axes[0].set_title('Win Rate by Condition')
        axes[0].set_ylabel('Win Rate (Proportion)')
        axes[0].set_ylim(0, 1)
        axes[0].set_xlabel('Condition')
        
        if not df_winners.empty:
            sns.boxplot(data=df_winners, x='memory_type', y='total_turns', ax=axes[1])
            axes[1].set_title('Turns to Win by Condition (Winning Trials)')
            axes[1].set_ylabel('Total Turns')
            axes[1].set_xlabel('Condition')
        else:
            axes[1].set_visible(False)
            
        plt.tight_layout()
        plt.savefig('results/win_efficiency_bar.png')
        plt.close()

    print("Analysis complete. Results saved in 'results/'.")

if __name__ == "__main__":
    main()
