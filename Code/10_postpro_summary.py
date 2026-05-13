#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script must be run after postprocessing is completeed. It reads in the output files created by the postprocessing scripts (scripts 7, 8, and 9) and performs descriptive statistics on the output data.
"""

import os
import pandas as pd
from datetime import datetime
import re


path = '/path/to/parent/folder/'

pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 

path_p = 'nonOpt_Bundle'
# path_p = 'nonOpt_noBundle'
# path_p = 'opt_bundle_sqrt'
# path_p = 'opt_noBundle_sqrt'
# path_p = 'opt_bundle_linear'
# path_p = 'opt_noBundle_linear'



# overlap scores of tracts and resection cavity 
overlap_records = []
for pat in pat_folders:
    postpro_dir = os.path.join(path, pat, 'postpro', 'overlap_scores', path_p)
    if not os.path.isdir(postpro_dir):
        print(f"Directory not found: {postpro_dir}")
        continue

    for fil in os.listdir(postpro_dir):
        if fil.startswith('overlap_scores_') and fil.endswith('.txt'):
            fil_path = os.path.join(postpro_dir, fil)
            
            alg = fil        
            alg = re.sub(r'\.(nii\.)?txt$', '', alg)
            alg = re.sub(r'^overlap_scores_', '', alg)
            alg = re.sub(r'^CST_', '', alg)
            alg = re.sub(r'(?:_\d+)?_CST$', '', alg)
            alg = re.sub(r'_\d+$', '', alg)

            if os.path.getsize(fil_path) > 0:
                with open(fil_path, 'r') as f:
                    vals = {}
                    for line in f:
                        if '#' in line:
                            val_str, key = line.split('#', 1)
                            key = key.strip()
                            val_str = val_str.strip()
                            try:
                                if '.' in val_str:
                                    val = float(val_str)
                                else:
                                    val = int(val_str)
                            except ValueError:
                                val = val_str  

                            key_map = {
                                "Dice Coefficient": "dice",
                                "Jaccard Index": "jaccard",
                                "Overlap of Tract in Cavity (%)": "tract_in_cavity",
                                "Overlap of Cavity in Tract (%)": "cavity_in_tract",
                                "Mutual Overlap (%)": "mutual_overlap",
                                "Voxel Counts Cavity": "vox_count_cavity",
                                "Voxel Counts Tract": "vox_count_tract",
                                "Intersection": "vox_intersection",
                                "Union": "vox_union",
                                "Tract in Cavity Ratio": "tract_in_cavity_ratio"
                            }
                            col_name = key_map.get(key, key)  
                            vals[col_name] = val
                
                vals['patient'] = pat
                vals['algorithm'] = alg
                overlap_records.append(vals)
            else:
                print(f"File {fil_path} is empty.")

overlap_scores_df = pd.DataFrame(overlap_records)



# overlap scores of anatomy- and function-based tractography  
overlap_records = []
for pat in pat_folders:
    postpro_dir = os.path.join(path, pat, 'postpro', 'overlap_scores_tracts', path_p)
    if not os.path.isdir(postpro_dir):
        print(f"Directory not found: {postpro_dir}")
        continue

    for fil in os.listdir(postpro_dir):
        if fil.startswith('overlap_scores_') and fil.endswith('.txt'):
            fil_path = os.path.join(postpro_dir, fil)
            
            alg = fil.replace('overlap_scores_', '').replace('CST_', '').replace('.txt', '') 

            if os.path.getsize(fil_path) > 0:
                with open(fil_path, 'r') as f:
                    vals = {}
                    for line in f:
                        if '#' in line:
                            val_str, key = line.split('#', 1)
                            key = key.strip()
                            val_str = val_str.strip()
                            try:
                                # Try convert float or int
                                if '.' in val_str:
                                    val = float(val_str)
                                else:
                                    val = int(val_str)
                            except ValueError:
                                val = val_str  

                            key_map = {
                                "General dice score": "dice_tract",
                                "Dice Bottom": "dice_low",
                                "Dice Middle": "dice_mid",
                                "Dice Top": "dice_top"
                            }
                            col_name = key_map.get(key, key)  
                            vals[col_name] = val
                
                vals['patient'] = pat
                vals['algorithm'] = alg
                overlap_records.append(vals)
            else:
                print(f"File {fil_path} is empty.")

overlap_scores_tracts_df = pd.DataFrame(overlap_records)



# distance between tracts and resection cavity
dists=[]
for pat in pat_folders:
    cavity_dir = os.path.join(path, pat, 'postpro', 'distances', path_p)
    if not os.path.isdir(cavity_dir):
        print(f"Directory not found: {cavity_dir}")
        continue

    for fil in os.listdir(cavity_dir):
        if fil.startswith('dist_') and fil.endswith('.txt'):
            fil_path = os.path.join(cavity_dir, fil)
            if path_p == 'nonOpt_noBundle' or path_p == 'nonOpt_Bundle':
                match = re.match(r"dist_(.+?)_CST\.txt$", fil)
            else: 
                match = re.match(r"dist_CST_(.+?)_\d+_CST\.txt$", fil)
            
            if not match:
                print(f"Unexpected filename format: {fil}")
                continue
            alg = match.group(1)

            if os.path.getsize(fil_path) > 0:
                df_single = pd.read_csv(fil_path, header=None)
                dist = int(df_single.iloc[0, 0])

                dists.append({
                    'patient': pat,
                    'algorithm': alg,
                    'dist_cav_tract': dist
                })
            else:
                print(f"File {fil_path} is empty.")

distances_df = pd.DataFrame(dists)



# number of streamlines traversing the resection cavity 
n_strm_records=[]
for pat in pat_folders:
    cavity_dir = os.path.join(path, pat, 'postpro', 'traverse_cavity', path_p)
    if not os.path.isdir(cavity_dir):
        print(f"Directory not found: {cavity_dir}")
        continue

    for fil in os.listdir(cavity_dir):
        if fil.startswith('n_strm_in_cavity') and fil.endswith('.txt'):
            fil_path = os.path.join(cavity_dir, fil)

            alg = fil        
            alg = re.sub(r'\.txt$', '', alg)
            alg = re.sub(r'\.tck$', '', alg)
            alg = re.sub(r'^n_strm_in_cavity_', '', alg)
            alg = re.sub(r'^(fod_|dti_)', '', alg)
            alg = re.sub(r'^CST_', '', alg)
            alg = re.sub(r'_\d+$', '', alg)

            if os.path.getsize(fil_path) > 0:
                df_single = pd.read_csv(fil_path, header=None)
                n_strm = int(df_single.iloc[0, 0])

                n_strm_records.append({
                    'patient': pat,
                    'algorithm': alg,
                    'n_strm_in_cavity': n_strm
                })
            else:
                print(f"File {fil_path} is empty.")

n_strm_in_cavity_df = pd.DataFrame(n_strm_records)



# merge dataframes
data = (
    overlap_scores_tracts_df
    .merge(overlap_scores_df, on=['patient', 'algorithm'], how='outer')
    .merge(n_strm_in_cavity_df, on=['patient', 'algorithm'], how='outer')
    .merge(distances_df, on=['patient', 'algorithm'], how='outer')
)
print(data.head())



# descriptive statistics 
def descriptive_stats(data, base_path):
    out_dir = os.path.join(base_path, 'results', 'postpro', path_p)
    os.makedirs(out_dir, exist_ok=True)
    date = datetime.now().strftime("%y%m%d")

    results = {}
    for alg, df_alg in data.groupby('algorithm'):
        cols = [col for col in df_alg.columns if col not in ['patient', 'algorithm'] and pd.api.types.is_numeric_dtype(df_alg[col])] 

        stats = {}
        for col in cols:
            col_data = df_alg[col]
            stats[col] = {
                'mean': col_data.mean(),
                'std': col_data.std(),
                'median': col_data.median(),
                'IQR': col_data.quantile(0.75) - col_data.quantile(0.25)
            }

        stats_df = pd.DataFrame(stats).T 
        results[alg] = stats_df

        out_file = os.path.join(out_dir, f"{alg}_{date}.txt")
        stats_df.to_csv(out_file, sep="\t")
        print(f"Saved: {out_file}")

    return results

results = descriptive_stats(data, path)
print(results)
