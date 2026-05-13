#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code must be run after 2_analysis_refinement_streamline_similarity.py. It plots the AUC achieved at various percentiles of excluded streamlines based on 
1) streamline-similarity-based exclusion, and 
2) random exclusion of streamlines. Random exclusion of streamlines is performed 100 times and the standard deviation of AUCs per random exclusion percentile is plotted. 

part A) read in streamline similarity scores from 2_analysis_refinement_streamline_colinearity.py
part B) perform random exclusion of streamlines and calculate AUC
part C) plot AUCs achieved with similarity-based and random streamline exclusion
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pickle


path = '/path/to/parent/folder/'

cst = 'noBundle' # options: bundle, noBundle
model = 'sqrt' # options: sqrt, linear
retrieve = 'YYMMDD' # data is saved by date, use this to read in dataframes 

# load data 
pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 

alg_list = ['ifod2', 'ifod2_tms', 
            'trekker', 'trekker_tms', 
            'fact', 'fact_tms',
            'sdstream', 'sdstream_tms']

# read in dataframe
data = pd.read_csv(path+f'results/80_20_{cst}_{model}/data_raw/stim_{retrieve}.txt', sep="\t")

# inspect data
print(f"\nNumber of unique patients: {data['patient'].nunique()}")
print(f"\nNumber of unique algorithms: {data['algorithm'].nunique()}")
print(f"\nNumber of unique stimulation points per patient: {data.groupby('patient')['stim_point'].nunique().mean():.1f}")

if data.isna().any().any():
    print('There are NaN values in your data. Fix this before proceeding') 
    exit()



# PART A
# read in streamline similarity scores 
test_sim = pd.read_csv(path+f'results/80_20_{cst}_{model}/part_A/A_similarity_test_sub_{retrieve}.txt', sep="\t")
train_sim = pd.read_csv(path+f'results/80_20_{cst}_{model}/part_A/A_similarity_train_sub_{retrieve}.txt', sep="\t")



# PART B
# determine optimal similarity percentage and alpha (only using decision-critical alphas that move the ROC forward)
def find_best_similarity_and_alpha(df, alg_list, percentiles=np.linspace(0, 0.99, 101), random_exclusion=False, random_state=None): 
    results = {}

    for alg in alg_list:
        print(f"\nAnalyzing {alg}")
        data_alg = df[df["algorithm"] == alg].copy()
        if data_alg.empty:
            continue

        if model == 'sqrt':
            data_alg["alpha_row"] = data_alg["dist_raw"] / np.sqrt(data_alg["strength"])  
        elif model == 'linear':
            data_alg["alpha_row"] = data_alg["dist_raw"] / data_alg["strength"]  
        else:
            print('no valid model selected. Options are sqrt and linear.')

        percentile_results = []  

        for cutoff in percentiles:
            selected_rows = []  
            for pat, pat_grp in data_alg.groupby("patient"):
                if cutoff > 0:  
                    if random_exclusion:
                        pat_filt = pat_grp.sample(
                            frac=1 - cutoff,
                            random_state=random_state
                        )
                    else:
                        thr = pat_grp["similarity"].quantile(cutoff)
                        pat_filt = pat_grp[pat_grp["similarity"] > thr]
                        if pat_filt.empty:
                            pat_filt = pat_grp
                else:
                    pat_filt = pat_grp

                for stim, stim_grp in pat_filt.groupby("stim_point"):  
                    row = stim_grp.sort_values("dist_raw").iloc[0]
                    selected_rows.append(row)

            row_df = pd.DataFrame(selected_rows)

            roc_df = row_df[["alpha_row", "valence"]].copy()
            roc_df["label"] = roc_df["valence"] == "p"
            roc_df = roc_df.sort_values("alpha_row")

            P = roc_df["label"].sum()
            N = len(roc_df) - P

            if P == 0 or N == 0:
                roc_curve = pd.DataFrame()
                auc_val = np.nan
            else:
                tp = np.cumsum(roc_df["label"])
                fp = np.cumsum(~roc_df["label"])

                tpr = tp / P
                fpr = fp / N

                roc_curve = pd.DataFrame({
                    "alpha": roc_df["alpha_row"].values,
                    "TPR": tpr.values,
                    "FPR": fpr.values
                })

                roc_curve = roc_curve.sort_values("FPR", kind="mergesort")
                auc_val = np.trapz(roc_curve["TPR"], roc_curve["FPR"])

            percentile_results.append({
                "cutoff": cutoff,
                "roc_curve": roc_curve,
                "AUC": auc_val
            })

        per_df = pd.DataFrame(percentile_results) 
                
        # global max AUC
        best_row = per_df.loc[per_df["AUC"].idxmax()]
        best_percentile = best_row["cutoff"]  
        best_auc = best_row["AUC"]
        best_curve = best_row["roc_curve"].copy()
        
        # best global alpha by largest distance to diagonal
        tpr = best_curve["TPR"]
        fpr = best_curve["FPR"]
        best_curve["dist"] = (tpr - fpr) / np.sqrt(2)
        best_alpha_row = best_curve.loc[best_curve["dist"].idxmax()]
        best_alpha = best_alpha_row["alpha"]
        
        # first cutoff percentile within 5% of global max AUC 
        within_5pct = per_df[per_df["AUC"] >= 0.95 * best_auc] 
        first_within_5pct_row = within_5pct.iloc[0]
        first_within_5pct_percentile = first_within_5pct_row["cutoff"]
        first_curve = first_within_5pct_row["roc_curve"].copy()

        # compute best alpha for this first-within-5%-percentile
        tpr = first_curve["TPR"]
        fpr = first_curve["FPR"]
        first_curve["dist"] = (tpr - fpr) / np.sqrt(2)
        first_alpha_row = first_curve.loc[first_curve["dist"].idxmax()]
        first_alpha = first_alpha_row["alpha"]
       
        results[alg] = {
            "best_percentile": best_percentile,
            "best_auc": best_auc,
            "best_alpha": best_alpha,
            "best_alpha_point": best_alpha_row,
            "first_within_5pct_percentile": first_within_5pct_percentile,
            "first_within_5pct_alpha": first_alpha,
            "first_within_5pct_alpha_point": first_alpha_row,
            "all_percentile_results": per_df
        }

    return results

n_iter = 100
rand_results_train = []
for i in range(n_iter):
    res = find_best_similarity_and_alpha(train_sim, alg_list, random_exclusion=True, random_state=i)
    rand_results_train.append(res)

def aggregate_random_results(rand_results, alg_list):
    aggregated = {}

    for alg in alg_list:
        dfs = [res[alg]["all_percentile_results"] for res in rand_results]
        auc_matrix = np.vstack([df["AUC"].values for df in dfs])
        percentiles = dfs[0]["cutoff"].values

        mean_auc = auc_matrix.mean(axis=0)
        std_auc  = auc_matrix.std(axis=0)

        per_df = pd.DataFrame({
            "cutoff": percentiles,
            "AUC": mean_auc,
            "AUC_std": std_auc
        })

        aggregated[alg] = {
            "all_percentile_results": per_df
        }

    return aggregated

rand_results_train_agg = aggregate_random_results(rand_results_train, alg_list)

# save dataframes
date_suffix = datetime.now().strftime("%y%m%d")
with open(os.path.join(path, f"results/80_20_rand_{cst}_{model}/part_A/A_resultsTrain_sub_{date_suffix}.pkl"), "wb") as f:
    pickle.dump(rand_results_train, f)

# read in dataframes (not random; based on 2_analysis_refinement_streamline_colinearity)
with open(path+f'results/80_20_{cst}_{model}/part_B/B_resultsTrain_{retrieve}.pkl', 'rb') as f:
    results_train = pickle.load(f)



# PART C
def plot_auc_panel(sim_data, rand_data, alg_list, save_path):
    fig, axes = plt.subplots(2, 4, figsize=(22, 10), sharex=True, sharey=True)
    fig.suptitle("AUC vs Similarity Exclusion Percentile", fontsize=18)

    for col in range(4):
        alg     = alg_list[2*col]
        alg_tms = alg_list[2*col + 1]

        for ax, a in zip([axes[0, col], axes[1, col]], [alg, alg_tms]):
            df_rand = rand_data[a]["all_percentile_results"]
            df_sim  = sim_data[a]["all_percentile_results"]

            # random ±1 SD band
            ax.fill_between(
                df_rand["cutoff"],
                df_rand["AUC"] - df_rand["AUC_std"],
                df_rand["AUC"] + df_rand["AUC_std"],
                alpha=0.35,
                color='grey',
                label='Random ±1 SD'
            )

            # similarity curve
            ax.plot(
                df_sim["cutoff"],
                df_sim["AUC"],
                marker='o',
                color='black',
                label='Similarity-based'
            )

            # best cutoff + AUC from sim_data
            best_cutoff = sim_data[a]["best_percentile"]
            best_auc    = sim_data[a]["best_auc"]

            # red dot at peak
            ax.scatter(
                best_cutoff, best_auc,
                color='red', s=120, zorder=5,
                linewidths=3.5, marker='+', 
                label=f'Best cutoff: {best_cutoff*100:.0f}%\nMax AUC: {best_auc:.2f}'
            )

            ax.set_title(a)
            ax.grid(True, linestyle='--', alpha=0.4)
            ax.legend(loc='lower left', fontsize=9)

            if col == 0:
                ax.set_ylabel("AUC")

        axes[1, col].set_xlabel("Exclusion Percentile")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    plt.show()

plot_auc_panel(
    results_train,             # similarity-based
    rand_results_train_agg,    # random-based 
    alg_list,
    path + f'results/80_20_rand_{cst}_{model}/part_B/auc_vs_similarity.svg'
)
