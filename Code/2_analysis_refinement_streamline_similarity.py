#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code must be run after 1_prepro.py. It optimises tractography by calculating the similarity score of one streamline relative to all other streamlines and 
excludes those streamlines with a small similarity score in a step-wise manner until the best AUC is reached. The AUC is evaluated using the MEP- and non-MEP-evoking direct electrical stimulation points.
Simultaneously, an alpha variable is fitted to model a linear and square root relationship between stimulation strength and volume of stimulated tissue. 

### Analysis approach 
aim: evaluate which percentage of non-colinear streamlines should be omitted to achieve the best AUC (with the best alpha)

procedure: 
A) generate similarity scores: each streamline is subdivided into 100 segments; for each streamline s, calculate the vector between point i and point i+1; calculate the vector product; 
    for each streamline, calculate the cosine similarity for each segment with the corresponding segment of another streamline; sum the similarity scores per segment for each streamline 
B) for each similarity score, vary alpha and calculate AUC and maximum distance to line of no discrimination 
C) plot AUC vs similarity percentile 
D) calculate accuracy metrics 
E) plot ROC curves 
F) visualise optimised tracts 
G) visualise the similarity scores per streamline
"""

import os
import pandas as pd
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from nibabel.streamlines.tractogram import Tractogram
import time
from datetime import datetime
import pickle
import torch
from torchmetrics.functional import pairwise_euclidean_distance



cst = 'noBundle' # options: bundle, noBundle
model = 'sqrt' # options: sqrt, linear

path = '/path/to/parent/folder/'
path_fol = os.path.join(f'results/80_20_{cst}_{model}/') # 80_20_bundles_sqrt, 80_20_bundles_linear, 80_20_noBundles_sqrt, 80_20_noBundles_linear

retrieve = 'YYMMDD' # data is saved by date, use this to read in dataframes 


# load data 
pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 

alg_list = ['ifod2', 'ifod2_tms', 
            'trekker', 'trekker_tms', 
            'fact', 'fact_tms',
            'sdstream', 'sdstream_tms',
            'dual_tensor', 'dual_tensor_tms']

# read in stimulation strength and valence from text files per patient
stim_str = []
for fol in pat_folders:  
    pat_path = os.path.join(path, fol)
    for alg in alg_list:
        for coords in os.listdir(pat_path):
            if coords.startswith('stim_vals') and coords.endswith('.txt'):
                path_coords = os.path.join(pat_path, coords)
                try:
                    df = pd.read_csv(path_coords, header=None, sep=' ', comment='#')
                    for idx, row in df.iterrows():
                        stim_point = idx+1
                        strength = row[0]
                        val = row[1]
                        mus = row[2]
                        stim_str.append((fol, alg, stim_point, strength, val, mus))
                except: 
                    print(f'There are white spaces after one or more rows in stim_coords.txt in {fol}. Please remove white spaces.')

stim = pd.DataFrame(stim_str, columns=['patient', 'algorithm', 'stim_point', 'strength', 'valence', 'muscles']) 

# read in distance between tractography and DES points from text files
dists = []
for fol in pat_folders: 
    for alg in ['dual_tensor', 'dual_tensor_tms']: 
        path_alg = os.path.join(path, fol+'/dist_dti_'+ alg) 
        for fil in os.listdir(path_alg):
            if fil[0].isdigit() and fil.endswith('.txt'): 
                fil_path = os.path.join(path_alg, fil)  
                if os.path.getsize(fil_path) > 0: 
                    df = pd.read_csv(fil_path, header=None, sep=' ')
                    for idx, row in df.iterrows():
                        dist_raw = row[0]  
                        streamline_rank = idx + 1  
                        dists.append((fol, alg, fil, dist_raw, streamline_rank)) 
                else:
                    print(f'File {fil} in {alg} in {fol} is empty.')
            else: 
                print(f'.txt file {fil} for {alg} in {fol} not found')

dual_tensor_dist = pd.DataFrame(dists, columns=['patient', 'algorithm', 'stim_point', 'dist_raw', 'streamline_rank'])
dual_tensor_dist['stim_point'] = (dual_tensor_dist['stim_point'].str.replace('.txt', '', regex=False).str.replace('_bundle', '', regex=False).astype(int)) 
dual_tensor_dist['similarity'] = np.nan # add a dummy similarity score for binary Brainlab-based tracts 
dual_tensor_dist = pd.merge(dual_tensor_dist, stim, on=['patient', 'algorithm', 'stim_point'], how='left') 


# save dataframe
date_suffix = datetime.now().strftime("%y%m%d")
stim.to_csv(os.path.join(path+path_fol, f"data_raw/stim_{date_suffix}.txt"), sep="\t", index=False)
dual_tensor_dist.to_csv(os.path.join(path+path_fol, f"data_raw/dist_{date_suffix}.txt"), sep="\t", index=False)
# # read in dataframe
# stim = pd.read_csv(path+path_fol+f'data_raw/stim_{retrieve}.txt', sep="\t")
# dual_tensor_dist = pd.read_csv(path+path_fol+f'data_raw/dist_{retrieve}.txt', sep="\t")

print(f"\nNumber of unique patients: {stim['patient'].nunique()}")
print(f"\nNumber of unique algorithms: {stim['algorithm'].nunique()}")
print(f"\nNumber of unique stimulation points per patient: {stim.groupby('patient')['stim_point'].nunique().mean():.1f}")

if stim.isna().any().any():
    print('There are NaN values in your data. Fix this before proceeding') 
    exit()



# PART A
start = time.time()
def point_str(path, alg_list, segments=101):
    segments = str(segments)
    for fol in pat_folders:
        print(fol)
        for alg in alg_list:
            if alg in ["dual_tensor", "dual_tensor_tms"]: 
                continue
            prefix = 'dti' if alg in ['fact', 'fact_tms'] else 'fod'
            path_tract = os.path.join(path + fol + f'/{prefix}_{alg}')
            print(f'Calculating similarity index for {alg} in {fol}...')
            for tr in os.listdir(path_tract):
                if tr == "CST.tck":
                    os.system('tckresample -num_points '+segments+' '+path_tract+'/CST.tck '+path_tract+'/CST_100.tck')
                if tr == "CST_bundle.tck": 
                    os.system('tckresample -num_points '+segments+' '+path_tract+'/CST_bundle.tck '+path_tract+'/CST_bundle_100.tck')

point_str(path,alg_list)

def streamline_similarity(data, path, patient_list, alg_list, cst, sub):
    results = []
    results_sub = []             
    similarity_per_segment = {}
    similarity_per_segment_10 = {} 
    patients = patient_list
    
    for fol in patients:
        stim_coords_np = np.genfromtxt(path + fol + '/stim_coords_T.txt')
        stim_coords_np = np.atleast_2d(stim_coords_np)[:, :3]
        stim_coords = torch.tensor(stim_coords_np, dtype=torch.float32)
        n_stim = len(stim_coords)
        
        for alg in alg_list:
            if alg in ["dual_tensor", "dual_tensor_tms"]: 
                continue
            prefix = 'dti' if alg in ['fact', 'fact_tms'] else 'fod'
            path_tract = os.path.join(path + fol + f'/{prefix}_{alg}')
            print(f'Calculating similarity index for {alg} in {fol}...')
        
            if cst == 'bundle':
                path_strm = os.path.join(path_tract, 'CST_bundle_100.tck')
                strm = nib.streamlines.load(path_strm).streamlines
            elif cst == 'noBundle':
                path_strm = os.path.join(path_tract, 'CST_100.tck')
                strm = nib.streamlines.load(path_strm).streamlines
            else:
                print('No valid .tck file name entered. Options are CST_100.tck and CST_bundle_100.tck')
                
            if len(strm) < 5000:
                print(f"{fol} – {alg}: skipping as number of streamlines = {len(strm)}")
                continue
            n=len(strm)
            # 1) vector segments 
            vecs = np.array([s[1:] - s[:-1] for s in strm])

            # 2) normalize 
            norms = np.linalg.norm(vecs, axis=2, keepdims=True) 
            norms = np.where(norms == 0, 1e-9, norms) 
            normed_vecs = vecs / norms 
            K = normed_vecs.shape[1]
            
            # 3) calculate similarity score per strm pair and per strm increment
            sim_pair = np.zeros([n,n]) 
            sim_inc = np.zeros(K)       
            for i in range(n):
                sim = [np.sum(normed_vecs[i,:,:]*normed_vecs[j,:,:],axis=1) for j in range(n)]
                sim_pair[i,:]=np.mean(sim,axis=1)
                sim_pair[i,i]=0
                sim_inc += np.sum(sim,axis=0)
            sim_inc = (sim_inc-n)/(n**2-n)
            score = sim_pair.sum(axis=1)/(n-1)  
            
            k_top = max(1, int(np.floor(sub * (n - 1)))) 
            score_sub = np.zeros(n)
            for i in range(n):
                row = sim_pair[i, :].copy()
                row[i] = -np.inf                            
                top_indices = np.argpartition(row, -k_top)[-k_top:]
                score_sub[i] = np.mean(row[top_indices])

            sim_inc_10 = np.zeros(K)
            for i in range(n):
                row = sim_pair[i, :].copy()
                row[i] = -np.inf
                top_indices = np.argpartition(row, -k_top)[-k_top:]
                sim_top = np.array([np.sum(normed_vecs[i,:,:]*normed_vecs[j,:,:],axis=1) for j in top_indices])
                sim_inc_10 += np.sum(sim_top, axis=0)
            sim_inc_10 = sim_inc_10 / (n * k_top)
                     
            # Save sim_inc and sim_pair for later plots 
            if alg not in similarity_per_segment:
                similarity_per_segment[alg] = []
            similarity_per_segment[alg].append((fol, sim_inc))
            
            if alg not in similarity_per_segment_10: 
                similarity_per_segment_10[alg] = []
            similarity_per_segment_10[alg].append((fol, sim_inc_10))
            
            # distances
            dist_s = torch.zeros([n_stim, n], dtype=torch.float32)
            for i in range(n):
                strm_coords = torch.tensor(strm[i], dtype=torch.float32)
                dists = pairwise_euclidean_distance(stim_coords, strm_coords)
                dist_s[:, i] = dists.min(dim=1).values  
            
            for kappa in range(n_stim): # ranking per stimulation point based on distance 
                dist_k = dist_s[kappa, :].numpy()
                ranks = pd.Series(dist_k).rank(method='first').astype(int).to_numpy()
                
                assert len(score) == len(dist_k) == len(ranks)
                
                for i in range(n):
                    results.append((
                        fol,
                        alg,
                        kappa + 1,          
                        ranks[i],           
                        dist_k[i],          
                        float(score[i])     
                    ))

                    results_sub.append((
                        fol, alg, kappa + 1, ranks[i], dist_k[i], float(score_sub[i])
                    ))
                    
    rows = []
    rows_sub = []   
    for alg, vals in similarity_per_segment.items():
        for fol, sim_inc in vals:
            row = {'patient': fol, 'algorithm': alg}
            for k in range(len(sim_inc)):
                row[f'segment_{k}'] = sim_inc[k]
            rows.append(row)
            
    for alg, vals in similarity_per_segment_10.items():
        for fol, sim_inc_10 in vals:
            row = {'patient': fol, 'algorithm': alg}
            for k in range(len(sim_inc_10)):
                row[f'segment_{k}'] = sim_inc_10[k]
            rows_sub.append(row)
    
    sim_seg_df = pd.DataFrame(rows)
    sim_seg_df_sub = pd.DataFrame(rows_sub)  
    
    sim_df = pd.DataFrame(
        results,
        columns=['patient', 'algorithm', 'stim_point', 'streamline_rank', 'dist_raw', 'similarity'])
    
    sim_df_sub = pd.DataFrame(
        results_sub,
        columns=['patient', 'algorithm', 'stim_point', 'streamline_rank', 'dist_raw', 'similarity'])
    
    # merge on ranks  
    merged = pd.merge(data, sim_df, on=['patient', 'algorithm', 'stim_point'], how='left')
    merged = merged[~merged['algorithm'].isin(['dual_tensor', 'dual_tensor_tms'])].reset_index(drop=True) 
    
    merged_sub = pd.merge(data, sim_df_sub, on=['patient', 'algorithm', 'stim_point'], how='left')
    merged_sub = merged_sub[~merged_sub['algorithm'].isin(['dual_tensor', 'dual_tensor_tms'])].reset_index(drop=True)
    
    return merged, sim_seg_df, merged_sub, sim_seg_df_sub


all_sim, all_sim_per_seg, all_sim_sub, all_sim_per_seg_sub = streamline_similarity(stim, path, pat_folders, alg_list, cst, sub=0.3) # sub: allows subsets of bundles for similarity score calculation

def clean(df, dual_tensor_dist): 
    nan_rows = df[df['dist_raw'].isna()]
    bad_pairs = nan_rows[['patient', 'algorithm']].drop_duplicates()
    print("Excluded pairs:", bad_pairs)
    df = df.merge(bad_pairs.assign(drop=True), on=['patient', 'algorithm'], how='left')
    df = df[df['drop'].isna()].drop(columns='drop').reset_index(drop=True)
    df = pd.concat([df, dual_tensor_dist], ignore_index=True) 
    return df

all_sim = clean(all_sim, dual_tensor_dist)
all_sim_sub = clean (all_sim_sub, dual_tensor_dist)

end = time.time()
print(f'Elapsed time: {end - start:.2f}sec')


# check all tracts have 5k streamlines 
avg_per_algorithm = (all_sim.groupby(['algorithm', 'patient', 'stim_point'])['streamline_rank'].max().groupby('algorithm').mean())
for algorithm, value in avg_per_algorithm.items():
    print(f"Average number of streamlines per stimulation point ({algorithm}): {value:.1f}")


# create training and test dataframes with 80/20 split
uniq_pat = all_sim['patient'].unique() 
np.random.seed(42)
shuffled_pat = np.random.permutation(uniq_pat) 
n_pat = len(shuffled_pat) 
split_ind = int(n_pat * 0.8)  
train = shuffled_pat[:split_ind]
test = shuffled_pat[split_ind:]

train_sim = all_sim_sub[all_sim_sub['patient'].isin(train)].copy() 
test_sim = all_sim_sub[all_sim_sub['patient'].isin(test)].copy() 


# save dataframes 
all_sim.to_csv(os.path.join(path+path_fol, f"part_A/A_similarity_all_{date_suffix}.txt"), sep="\t", index=False)
all_sim_sub.to_csv(os.path.join(path+path_fol, f"part_A/A_similarity_sub_{date_suffix}.txt"), sep="\t", index=False)
train_sim.to_csv(os.path.join(path+path_fol, f"part_A/A_similarity_train_sub_{date_suffix}.txt"), sep="\t", index=False)
test_sim.to_csv(os.path.join(path+path_fol, f"part_A/A_similarity_test_sub_{date_suffix}.txt"), sep="\t", index=False)

with open(os.path.join(path+path_fol, f"part_A/A_simPerSeg_all_{date_suffix}.pkl"), "wb") as f:
    pickle.dump(all_sim_per_seg, f)
with open(os.path.join(path+path_fol, f"part_A/A_simPerSeg_sub_{date_suffix}.pkl"), "wb") as f:
    pickle.dump(all_sim_per_seg_sub, f)

# # read in dataframes
# all_sim = pd.read_csv(path+path_fol+f'part_A/A_similarity_all_{retrieve}.txt', sep="\t")
# all_sim_sub = pd.read_csv(path+path_fol+f'part_A/A_similarity_sub_{retrieve}.txt', sep="\t")

# with open(path+path_fol+f'part_A/A_simPerSeg_all_{retrieve}.pkl', 'rb') as f:
#     all_sim_per_seg = pickle.load(f)
# with open(path+path_fol+f'part_A/A_simPerSeg_sub_{retrieve}.pkl', 'rb') as f:
#     all_sim_per_seg_sub = pickle.load(f)



# PART B
# determine optimal similarity percentage and alpha (only using decision-critical alphas that move the ROC forward)
def find_best_similarity_and_alpha(df, alg_list, model, percentiles=np.linspace(0, 0.99, 101)): 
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
            print('No valid model selected. Options are sqrt and linear.')

        percentile_results = []  

        for cutoff in percentiles:
            selected_rows = []  
            for pat, pat_grp in data_alg.groupby("patient"):
                if cutoff > 0:  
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
                
                roc_curve = pd.concat([             
                    pd.DataFrame({"alpha": [np.inf], "TPR": [0.0], "FPR": [0.0]}),
                    roc_curve
                ], ignore_index=True)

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
        tpr5 = first_curve["TPR"]
        fpr5 = first_curve["FPR"]
        first_curve["dist"] = (tpr5 - fpr5) / np.sqrt(2)
        first_alpha_row = first_curve.loc[first_curve["dist"].idxmax()]
        first_alpha = first_alpha_row["alpha"]
        
        # compute best alpha for 0%-percentile
        zero_row = per_df[per_df["cutoff"] == 0].iloc[0]
        zero_curve = zero_row["roc_curve"].copy()
        tpr = zero_curve["TPR"]
        fpr = zero_curve["FPR"]
        zero_curve["dist"] = tpr - fpr
        zero_alpha = zero_curve.loc[zero_curve["dist"].idxmax(), "alpha"]
       
        results[alg] = {
            "best_percentile": best_percentile,
            "best_auc": best_auc,
            "best_alpha": best_alpha,
            "best_alpha_point": best_alpha_row,
            "first_within_5pct_percentile": first_within_5pct_percentile,
            "first_within_5pct_alpha": first_alpha,
            "first_within_5pct_alpha_point": first_alpha_row,
            "zero_pct_alpha": zero_alpha,
            "all_percentile_results": per_df
        }

    return results

results_train = find_best_similarity_and_alpha(train_sim, alg_list, model)
results_all = find_best_similarity_and_alpha(all_sim_sub, alg_list, model)

# save dataframes
with open(os.path.join(path+path_fol, f"part_B/B_resultsTrain_{date_suffix}.pkl"), "wb") as f:
    pickle.dump(results_train, f)
with open(os.path.join(path+path_fol, f"part_B/B_resultsAllsub_{date_suffix}.pkl"), "wb") as f:
    pickle.dump(results_all, f)


# read in dataframes
# with open(path+path_fol+f'part_B/B_resultsTrain_{retrieve}.pkl', 'rb') as f:
#     results_train = pickle.load(f)
# with open(path+path_fol+f'part_B/B_resultsAllsub_{retrieve}.pkl', 'rb') as f:
#     results_all = pickle.load(f)



# PART C
def plot_auc_panel(roc_data,alg_list, save_path):
    fig, axes = plt.subplots(2, 4, figsize=(22, 10), sharex=True, sharey=True)
    fig.suptitle("AUC vs Similarity Exclusion Percentile", fontsize=18)

    for col in range(4):
        alg = alg_list[2*col]
        alg_tms = alg_list[2*col + 1]

        ax_top = axes[0, col]
        df = roc_data[alg]["all_percentile_results"]
        percentiles = df["cutoff"].tolist()
        aucs = df["AUC"].tolist()

        ax_top.plot(percentiles, aucs, marker='o', color='dimgrey')
        ax_top.set_title(alg)
        ax_top.grid(True, linestyle='--', alpha=0.4)
        if col == 0:
            ax_top.set_ylabel("AUC")

        ax_bottom = axes[1, col]  
        df_tms = roc_data[alg_tms]["all_percentile_results"]
        percentiles_tms = df_tms["cutoff"].tolist()
        aucs_tms = df_tms["AUC"].tolist()
        
        ax_bottom.plot(percentiles_tms, aucs_tms, marker='o', color='dimgrey')
        ax_bottom.set_title(alg_tms)
        ax_bottom.grid(True, linestyle='--', alpha=0.4)
        ax_bottom.set_xlabel("Exclusion Percentile")
        if col == 0:
            ax_bottom.set_ylabel("AUC")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300)
    plt.show()
    
plot_auc_panel(results_train, alg_list, path+path_fol+'part_C/auc_vs_similarity_sub30.svg')



# PART D
def evaluate_performance_similarity(data, alg, model, best_percentile, best_alpha):
    data_alg = data[data['algorithm'] == alg].copy()
    if data_alg.empty:
        return {
            'TP': np.nan, 'FP': np.nan, 'TN': np.nan, 'FN': np.nan,
            'sensitivity': np.nan, 'specificity': np.nan,
            'PPV': np.nan, 'NPV': np.nan, 'Youden': np.nan
        }

    selected_rows = []

    for pat, pat_grp in data_alg.groupby("patient"):
        if best_percentile > 0:
            thr = pat_grp["similarity"].quantile(best_percentile)
            pat_filt = pat_grp[pat_grp["similarity"] > thr]
            if pat_filt.empty:
                pat_filt = pat_grp
        else:
            pat_filt = pat_grp

        for stim, stim_grp in pat_filt.groupby("stim_point"):
            row = stim_grp.sort_values("dist_raw").iloc[0]
            selected_rows.append(row)

    df = pd.DataFrame(selected_rows)
    if df.empty:
        return {
            'alg': alg, 'TP': np.nan, 'FP': np.nan, 'TN': np.nan, 'FN': np.nan,
            'sensitivity': np.nan, 'specificity': np.nan,
            'PPV': np.nan, 'NPV': np.nan, 'Youden': np.nan
        }

    # Compute confusion matrix and metrics
    if model == 'sqrt':
        stim_dist = best_alpha * np.sqrt(df["strength"]) # square root
    elif model == 'linear':
        stim_dist = best_alpha * df["strength"] # linear 
    else:
        print('no valid model selected. Options are sqrt and linear.')

    pred_pos = df["dist_raw"] < stim_dist

    tp = (pred_pos & (df["valence"] == "p")).sum()
    fp = (pred_pos & (df["valence"] == "n")).sum()
    fn = (~pred_pos & (df["valence"] == "p")).sum()
    tn = (~pred_pos & (df["valence"] == "n")).sum()

    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv  = tp / (tp + fp) if (tp + fp) else np.nan
    npv  = tn / (tn + fn) if (tn + fn) else np.nan
    youden = sens + spec - 1 if not np.isnan(sens) and not np.isnan(spec) else np.nan

    return {
        'alg': alg, 'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn,
        'sensitivity': sens, 'specificity': spec,
        'PPV': ppv, 'NPV': npv, 'Youden': youden
    }


def evaluate_dataset_best_perc(data, model, optimization_results): # evaluate data with best exclusion percentile and best alpha
    summary = {}

    for alg, res in optimization_results.items():
        best_percentile = res["best_percentile"]
        best_alpha      = res["best_alpha"]

        metrics = evaluate_performance_similarity(
            data=data,
            alg=alg,
            best_percentile=best_percentile,
            best_alpha=best_alpha, 
            model = model
        )
        summary[alg] = metrics

    return pd.DataFrame(summary).T


def evaluate_dataset_0(data, model, optimization_results): # evaluate data with 0% exclusion and best alpha
    summary = {}

    for alg, res in optimization_results.items():
        best_alpha = res["zero_pct_alpha"]

        metrics_0 = evaluate_performance_similarity(
            data=data,
            alg=alg,
            best_percentile=0,   
            best_alpha=best_alpha, 
            model = model
        )
        summary[alg] = metrics_0

    return pd.DataFrame(summary).T


def evaluate_dataset_within5(data, model, optimization_results): # evaluate data with exclusion percentile within 5% of maximum AUC and corresponding alpha
    summary = {}

    for alg, res in optimization_results.items():
        best_percentile = res["first_within_5pct_percentile"]
        best_alpha      = res["first_within_5pct_alpha"]

        metrics = evaluate_performance_similarity(
            data=data,
            alg=alg,
            best_percentile=best_percentile,
            best_alpha=best_alpha, 
            model = model
        )
        summary[alg] = metrics

    return pd.DataFrame(summary).T


# evaluate with best exclusion percentile and best alpha
summary_best_train = evaluate_dataset_best_perc(train_sim, model, results_train)
summary_best_test = evaluate_dataset_best_perc(test_sim, model, results_train)
summary_best_all = evaluate_dataset_best_perc(all_sim_sub, model, results_all)

# save dataframes
summary_best_train.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_best_train_{date_suffix}.txt"), sep="\t", index=False)
summary_best_test.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_best_test_{date_suffix}.txt"), sep="\t", index=False)
summary_best_all.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_best_all_sub_{date_suffix}.txt"), sep="\t", index=False)

# evaluate with 0% exclusion and best alpha 
summary_0_train = evaluate_dataset_0(train_sim, model, results_train)
summary_0_test = evaluate_dataset_0(test_sim, model, results_train)
summary_0_all = evaluate_dataset_0(all_sim_sub, model, results_all)

summary_0_train.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_0_train_{date_suffix}.txt"), sep="\t", index=False)
summary_0_test.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_0_test_{date_suffix}.txt"), sep="\t", index=False)
summary_0_all.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_0_all_sub_{date_suffix}.txt"), sep="\t", index=False)

# evaluate with first percentile within 5% of max AUC
summary_within5_train = evaluate_dataset_within5(train_sim, model, results_train)
summary_within5_test  = evaluate_dataset_within5(test_sim, model, results_train)
summary_within5_all   = evaluate_dataset_within5(all_sim_sub, model, results_all)

# Save results
summary_within5_train.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_within5_train_{date_suffix}.txt"), sep="\t", index=False)
summary_within5_test.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_within5_test_{date_suffix}.txt"), sep="\t", index=False)
summary_within5_all.to_csv(os.path.join(path+path_fol, f"part_D/D_summary_within5_all_sub_{date_suffix}.txt"), sep="\t", index=False)

# # read in dataframes
# summary_best_train = pd.read_csv(f"{path+path_fol}part_D/D_summary_best_train_{retrieve}.txt", sep="\t")
# summary_best_test = pd.read_csv(f"{path+path_fol}part_D/D_summary_best_test_{retrieve}.txt", sep="\t")
# summary_best_all = pd.read_csv(f"{path+path_fol}part_D/D_summary_best_all_sub_{retrieve}.txt", sep="\t")

# summary_0_train = pd.read_csv(f"{path+path_fol}part_D/D_summary_0_train_{retrieve}.txt", sep="\t")
# summary_0_test = pd.read_csv(f"{path+path_fol}part_D/D_summary_0_test_{retrieve}.txt", sep="\t")
# summary_0_all = pd.read_csv(f"{path+path_fol}part_D/D_summary_0_all_sub_{retrieve}.txt", sep="\t")

# summary_within5_train = pd.read_csv(f"{path+path_fol}part_D/D_summary_within5_train_{retrieve}.txt", sep="\t")
# summary_within5_test = pd.read_csv(f"{path+path_fol}part_D/D_summary_within5_test_{retrieve}.txt", sep="\t")
# summary_within5_all = pd.read_csv(f"{path+path_fol}part_D/D_summary_within5_all_sub_{retrieve}.txt", sep="\t")



# PART E
def mean_streamlines_after_cutoff(df, alg, cutoff): 
    counts = []
    thresholds = []

    for pat, pat_grp in df[df["algorithm"] == alg].groupby("patient"):
        pat_grp = pat_grp[pat_grp["stim_point"] == 1]

        sims = pat_grp["similarity"]
        if sims.isna().all():
            continue  # e.g. dual_tensor

        sims = sims.dropna()
        if len(sims) < 2:
            continue

        thr = sims.quantile(cutoff)

        counts.append((sims > thr).sum())
        thresholds.append(thr)

    return np.mean(counts), np.mean(thresholds)

def prepend_origin(curve):
    origin = pd.DataFrame({"FPR": [0.0], "TPR": [0.0], "alpha": [np.inf]})
    return pd.concat([origin, curve], ignore_index=True)

def plot_similarity_roc(results, df_full, save_path, results_test=None, df_test=None):
    base_order = ["ifod2", "trekker", "fact", "sdstream", "dual_tensor"]

    desired_order = [
        b for b in base_order
        if any(alg.startswith(b) for alg in results.keys())
    ]

    def sort_key(alg):
        base = next((d for d in desired_order if alg.startswith(d)), None)
        if base is None:
            return (999, alg)
        is_tms = "tms" in alg.lower()
        base_index = desired_order.index(base)
        return (1 if is_tms else 0, base_index, alg)

    ordered_algs = sorted(results.keys(), key=sort_key)
    ordered_results = {alg: results[alg] for alg in ordered_algs}

    n_cols = len(desired_order)
    n_plots = len(ordered_results)
    fig, axes = plt.subplots(2, n_cols, figsize=(6 * n_cols, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    axes = axes[:n_plots]

    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 14, 'axes.labelsize': 14})

    for i, (alg, res) in enumerate(ordered_results.items()):
        ax = axes[i]
        ax.plot([0, 1], [0, 1], '--', color='lightgrey')

        per_df = res["all_percentile_results"]
        best_cutoff = res["best_percentile"]
        fivepct_cutoff = res["first_within_5pct_percentile"]
        best_auc = res["best_auc"]
        mean_n_best, mean_sim_at_cutoff = mean_streamlines_after_cutoff(df_full, alg, best_cutoff)

        # all curves (light grey)
        for _, row in per_df.iterrows():
            cutoff = row["cutoff"]
            if cutoff in [0, best_cutoff]:
                continue
            curve = row["roc_curve"].copy()
            curve = prepend_origin(curve)
            ax.plot(curve["FPR"], curve["TPR"], color="lightgrey", alpha=0.5)

        # 0% curve (dark grey)
        df0 = per_df.loc[per_df["cutoff"] == 0, "roc_curve"].iloc[0].copy()
        dist0 = (df0["TPR"] - df0["FPR"]) / np.sqrt(2)
        best_idx_0 = dist0.idxmax()
        zero_alpha = df0["alpha"].loc[best_idx_0]
        zero_fpr   = df0["FPR"].loc[best_idx_0]
        zero_tpr   = df0["TPR"].loc[best_idx_0]
        zero_auc   = per_df.loc[per_df["cutoff"] == 0, "AUC"].iloc[0]
        zero_label = f"0% cutoff: α={zero_alpha:.1f}, AUC={zero_auc:.2f}"

        df0 = prepend_origin(df0)
        ax.plot(df0["FPR"], df0["TPR"], color="dimgray", linewidth=2)
        ax.scatter(zero_fpr, zero_tpr, color="dimgray", s=60, zorder=5)

        # first-within-5% curve (red dashed)
        if "dual_tensor" not in alg.lower():
            df_5pct = per_df.loc[per_df["cutoff"] == fivepct_cutoff, "roc_curve"].iloc[0].copy()
            dist_5 = (df_5pct["TPR"] - df_5pct["FPR"]) / np.sqrt(2)
            best_idx_5    = dist_5.idxmax()
            fivepct_alpha = df_5pct["alpha"].loc[best_idx_5]
            fivepct_fpr   = df_5pct["FPR"].loc[best_idx_5]
            fivepct_tpr   = df_5pct["TPR"].loc[best_idx_5]
            fivepct_auc   = per_df.loc[per_df["cutoff"] == fivepct_cutoff, "AUC"].iloc[0]
            fivepct_label = f"{fivepct_cutoff*100:.0f}% cutoff: α={fivepct_alpha:.1f}, AUC={fivepct_auc:.2f}"

            df_5pct = prepend_origin(df_5pct)
            ax.plot(df_5pct["FPR"], df_5pct["TPR"], color="red", linestyle="--", linewidth=2)
            ax.scatter(fivepct_fpr, fivepct_tpr, facecolors='none', edgecolors='red', s=60, linewidths=2, zorder=5)

        # best percentile curve (red solid)
        if "dual_tensor" not in alg.lower():
            df_best = per_df.loc[per_df["cutoff"] == best_cutoff, "roc_curve"].iloc[0].copy()
            dist_b     = (df_best["TPR"] - df_best["FPR"]) / np.sqrt(2)
            best_idx_b = dist_b.idxmax()
            best_alpha = df_best["alpha"].loc[best_idx_b]
            best_fpr   = df_best["FPR"].loc[best_idx_b]
            best_tpr   = df_best["TPR"].loc[best_idx_b]
            best_label = f"{best_cutoff*100:.0f}% cutoff: α={best_alpha:.1f}, AUC={best_auc:.2f}"

            df_best = prepend_origin(df_best)
            ax.plot(df_best["FPR"], df_best["TPR"], color="red", linewidth=2)
            ax.scatter(best_fpr, best_tpr, color="red", s=70, zorder=6)

            # test set cross (black)
            test_label = "Test set" 
            if results_test is not None:
                test_row = results_test.loc[results_test.index == alg] if hasattr(results_test, 'loc') else None
                if test_row is not None and not test_row.empty:
                    sens = test_row["sensitivity"].values[0]
                    spec = test_row["specificity"].values[0]
                    ppv  = test_row["PPV"].values[0]
                    npv  = test_row["NPV"].values[0]
                    ppv = 0 if pd.isna(ppv) else ppv
                    npv = 0 if pd.isna(npv) else npv
                    if np.isfinite(sens) and np.isfinite(spec):
                        ax.scatter(1 - spec, sens, marker='+', color='black', s=120, linewidths=2.5, zorder=7)
                    if np.isfinite(ppv) and np.isfinite(npv):
                        test_label = f"Test set: PPV={ppv:.2f}, NPV={npv:.2f}"

            ax.legend([plt.Line2D([], [], color='dimgray', marker='o', linestyle='-', markersize=6),
                       plt.Line2D([], [], color='red', marker='o', linestyle='--', markerfacecolor='none', markersize=6),
                       plt.Line2D([], [], color='red', marker='o', linestyle='-', markersize=6),
                       plt.Line2D([], [], marker='+', color='black', linestyle='None', markersize=10, markeredgewidth=2.5)],
                      [zero_label, fivepct_label, best_label, test_label],
                      loc='lower right', bbox_to_anchor=(0.99, 0.02), fontsize=12, borderaxespad=0.0)
        else:
            ax.legend([plt.Line2D([], [], color='dimgray', linewidth=2)],
                      [zero_label],
                      loc='lower right', bbox_to_anchor=(0.99, 0.02), fontsize=12, borderaxespad=0.0)

        ax.set_title(alg)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")

    fig.suptitle("ROC Curves per Algorithm (Similarity Filtering)", fontsize=20, y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3.0, w_pad=2.5)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()

plot_similarity_roc(results_train, train_sim, path+path_fol+"part_E/roc_train_sub30.svg", results_test=summary_best_test)



# PART F
def convert_results_to_df(results):
    rows = []
    for alg, res in results.items():
        rows.append({
            "algorithm": alg,
            "optimal_percentile": res["best_percentile"],
            "optimal_alpha": res["best_alpha"],
            "optimal_auc": res["best_auc"]
        })
    return pd.DataFrame(rows)

def drop_low_similarity_streamlines(df, path, path_fol, pat_folders, alg_list, drop_percent=None, opt_results_df=None): 

    for pat in pat_folders:
        for alg in alg_list:
            if alg in ["dual_tensor", "dual_tensor_tms"]:
                continue
            if opt_results_df is not None: 
                drop_p = opt_results_df.loc[opt_results_df['algorithm'] == alg, 'optimal_percentile'].values
                if len(drop_p) == 0:
                    print(f"Warning: No optimal percentile found for {alg}. Skipping.")
                    continue
                drop_p = drop_p[0]
            elif drop_percent is not None:
                drop_p = drop_percent
            else:
                raise ValueError("Must provide either drop_percent or opt_results_df.")

            prefix = 'dti' if alg in ['fact', 'fact_tms'] else 'fod'
            path_tract = os.path.join(path + pat + f'/{prefix}_{alg}')

            if cst == 'bundle':
                path_strm = os.path.join(path_tract, 'CST_bundle_100.tck')
                strm = nib.streamlines.load(path_strm)
            elif cst == 'noBundle':
                path_strm = os.path.join(path_tract, 'CST_100.tck')
                strm = nib.streamlines.load(path_strm)
            else:
                print('No valid .tck file name entered. Options are CST_100.tck and CST_bundle_100.tck')

            subset = df[(df["patient"] == pat) & (df["algorithm"] == alg) & (df["stim_point"] == 1)]  

            thr = subset["similarity"].quantile(drop_p)
            keep = subset["similarity"] > thr
            keep_ids = subset.loc[keep, "streamline_rank"].astype(int).values - 1

            streamlines = strm.streamlines
            kept_strms = [streamlines[i] for i in keep_ids]

            out_dir = os.path.join(path+path_fol, 'part_F/tract_refinement', pat)
            os.makedirs(out_dir, exist_ok=True)
            kept_frac = 1 - drop_p
            out_path = os.path.join(out_dir, f"CST_{alg}_{int(kept_frac*100)}.tck")

            tractogram = Tractogram(kept_strms, affine_to_rasmm=np.eye(4))
            new_tck = nib.streamlines.tck.TckFile(tractogram, header=strm.header)
            nib.streamlines.save(new_tck, out_path)

            print(f"Saved {len(kept_strms)} streamlines to {out_path}")

opt_results = convert_results_to_df(results_train)
drop_low_similarity_streamlines(df=all_sim_sub, path=path, path_fol=path_fol, pat_folders=pat_folders, alg_list=alg_list, opt_results_df=opt_results) # using optimal percentile calculated in part B
# drop_low_similarity_streamlines(df=all_sim_sub, path=path, path_fol=path_fol, pat_folders=pat_folders, alg_list=alg_list, drop_percent=5) # manually select percentile 



# PART G
# histogram of similarity scores for each alorithm 
def plot_similarity_histograms(similarity_df, alg_list, save_path, bins=100):
    similarity_df = similarity_df[~similarity_df['algorithm'].isin(['dual_tensor', 'dual_tensor_tms'])]
    similarity_df = similarity_df.groupby(['patient', 'algorithm', 'streamline_rank'], as_index=False).first()

    base_algs = ["ifod2", "trekker", "fact", "sdstream"]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5), sharex=True, sharey=True)

    for i, alg in enumerate(base_algs):
        ax = axes[i]
        data_non_tms = similarity_df[similarity_df['algorithm'] == alg]['similarity']
        data_tms = similarity_df[similarity_df['algorithm'] == f"{alg}_tms"]['similarity']

        ax.hist(data_non_tms, bins=bins, color='orange', alpha=0.6, edgecolor='black', linewidth=0.5, label='anatomy-based')
        ax.hist(data_tms, bins=bins, color='blue', alpha=0.6, edgecolor='black', linewidth=0.5, label='function-based')

        ax.set_title(alg, fontsize=14)
        ax.set_xlabel("Similarity score")

        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend()

    fig.suptitle("Histogram of Streamline Similarity Scores per Algorithm (all patients)", y=1.05)
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

plot_similarity_histograms(all_sim_sub, alg_list, save_path=path+path_fol+'part_G/all_sim_hist_sub30.svg', bins=100)


def plot_similarity_per_segment(similarity_data_per_segment, alg_list, save_path, segments=100):
    fig, ax = plt.subplots(figsize=(12, 6))

    segment_cols = [f'segment_{k}' for k in range(segments)]

    base_colors = {
        'ifod2':       'steelblue',
        'trekker':     'darkorange',
        'fact':        'forestgreen',
        'sdstream':    'mediumpurple',
    }

    def get_style(alg):
        base = next((b for b in base_colors if alg.startswith(b)), None)
        color = base_colors.get(base, 'grey')
        linestyle = '--' if alg.endswith('_tms') else '-'
        return color, linestyle

    for alg in alg_list:
        if alg in ["dual_tensor", "dual_tensor_tms"]:
            continue

        alg_df = similarity_data_per_segment[similarity_data_per_segment["algorithm"] == alg]
        if alg_df.empty:
            print(f"No data for {alg}, skipping.")
            continue

        scores = alg_df[segment_cols].values
        median_scores = np.median(scores, axis=0)

        color, linestyle = get_style(alg)
        ax.plot(np.arange(1, segments + 1), median_scores,
                label=alg, color=color, linestyle=linestyle, linewidth=2)

    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Segment")
    ax.set_ylabel("Similarity score")
    ax.set_title("Median similarity per segment across all patients")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(np.arange(0, segments + 1, 10))
    ax.legend(fontsize=9, loc='lower right', framealpha=0.9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show() 

plot_similarity_per_segment(all_sim_per_seg_sub, alg_list, save_path = path+path_fol+'part_G/all_sim_per_seg_sub30.svg', segments = 100) # number of segments must match those specified in part A
# segment 1 is at the cortex and 100 at the brainstem
