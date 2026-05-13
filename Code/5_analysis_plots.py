#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code reads in the distances values (DES points-to-tract) saved in the .txt files that were created using 1_prepro.py; further, it calculates the distances between DES points and optimised tractography.

Part A) plot of correlations between distances and DES stimulation strength
Part B) plot of distances between DES points and tractography
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import spearmanr, pearsonr
import numpy as np
import torch
import nibabel as nib
from torchmetrics.functional import pairwise_euclidean_distance
import re
import matplotlib.patches as mpatches

path = '/path/to/parent/folder/'
cst = 'bundle' # options: bundle, noBundle

pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 
alg_dist = ['dist_fod_sdstream', 'dist_fod_sdstream_tms', 
            'dist_fod_ifod2', 'dist_fod_ifod2_tms', 
            'dist_fod_trekker', 'dist_fod_trekker_tms', 
            'dist_dti_fact', 'dist_dti_fact_tms', 
            'dist_dti_dual_tensor', 'dist_dti_dual_tensor_tms']

dists = []
for fol in pat_folders: 
    for alg in alg_dist: 
        path_alg = os.path.join(path, fol, alg) 
        
        for fil in os.listdir(path_alg):
            if cst == 'noBundle':
                if not (fil[0].isdigit() and len(fil) < 10 and fil.endswith('.txt')):
                    continue
            elif cst == 'bundle':
                if not (fil[0].isdigit() and len(fil) > 7 and fil.endswith('_bundle.txt')):
                    continue
            else:
                print('No valid cst selected. Options are "bundle" and "noBundle".')
                continue  
        
            fil_path = os.path.join(path_alg, fil)  
        
            if os.path.getsize(fil_path) > 0: 
                df = pd.read_csv(fil_path, header=None, sep=' ')
                dist_raw = df.iloc[0, 0]
                dists.append((fol, alg, fil, dist_raw))
            else:
                print(f'File {fil} in {alg} in {fol} is empty.')

dist = pd.DataFrame(dists, columns=['patient', 'algorithm', 'stim_point', 'dist_raw'])
dist['algorithm'] = dist['algorithm'].str.replace('dist_fod_', '') 
dist['algorithm'] = dist['algorithm'].str.replace('dist_dti_', '') 
dist['stim_point'] = dist['stim_point'].str.replace('_bundle.txt', '', regex=False).str.replace('.txt', '', regex=False).astype(int) 

stim_str = []
for fol in pat_folders:  
    path_fol = os.path.join(path, fol)
    for coords in os.listdir(path_fol):
        if coords.startswith('stim_vals') and coords.endswith('.txt'):
            path_coords = os.path.join(path_fol, coords)
            try:
                df = pd.read_csv(path_coords, header=None, sep=' ', comment='#')
                for idx, row in df.iterrows():
                    stim_point = idx+1
                    strength = row[0]
                    val = row[1]
                    mus = row[2]
                    stim_str.append((fol, stim_point, strength, val, mus))
            except: 
                print(f'There are white spaces after one or more rows in stim_coords.txt in {fol}. Please remove white spaces.')

stim = pd.DataFrame(stim_str, columns=['patient', 'stim_point', 'strength', 'valence', 'muscles']) 

data = pd.merge(dist, stim, on=['patient', 'stim_point'], how='left') 
data['dist_cor'] = (data['dist_raw']-data['strength']).clip(lower=0) 

if data.isna().any().any():
    print('There are NaN values in your data. Fix this before proceeding') 
    exit()


# assess normality of distribution 
sns.histplot(x=data['dist_raw'], binwidth=1)                              
stats.probplot(data['dist_raw'], dist='norm', plot=plt)                   

def sw_test(data):
    shapiro_stat, p_val = stats.shapiro(data)
    if p_val > 0.05:
        print('Data are normally distributed.')
    else: 
        print('Data are not normally distributed.')
    return (f"Shapiro-Wilk test statistic: {shapiro_stat}, p-value: {p_val}")
print(sw_test(data['dist_cor']))



# PART A
# correlation of stimulation strength and distance between stimulation point and native/optimised tract

# for optimised tracts, run the data through the preparation functions to calculate the distances between the opt_tacts and stim points
# cave: for opt_tracts, ensure that the correct model and alpha dicts are used when calling plot_correlations_refined
# for non-opt tracts, plot the correlations directly using plot_correlations_refined 

# prepare data for plotting
def _clean_alg_name(fname):
    alg = re.sub(r'^CST_', '', fname)            
    alg = re.sub(r'\.tck$', '', alg)             
    alg = re.sub(r'_[0-9]+$', '', alg)           
    return alg

def compute_refined_distances(sources, path, pat_folders):
    rows = []
    missing = []
    pat_folders_sorted = sorted(pat_folders, key=lambda x: int(x) if x.isdigit() else x)  

    for pat in pat_folders_sorted:
        stim_file = os.path.join(path, pat, "stim_coords_T.txt")
        if not os.path.exists(stim_file):
            print(f"Warning: stim file not found for patient {pat}: {stim_file}")
            continue

        stim_coords_np = np.genfromtxt(stim_file)
        stim_coords_np = np.atleast_2d(stim_coords_np)[:, :3]  
        stim_coords = torch.tensor(stim_coords_np, dtype=torch.float32)
        n_stim = stim_coords.shape[0]

        for input_dir, tracts_dir in sources:
            for tract_file in tracts_dir:
                tract_path = os.path.join(input_dir, pat, tract_file)
                alg = _clean_alg_name(tract_file)

                tck = nib.streamlines.load(tract_path).streamlines
                if len(tck) == 0:
                    print(f"{alg} - patient {pat} skipped (0 streamlines)")
                    continue
               
                min_per_stim = torch.full((n_stim,), float('inf'))

                for strm in tck:
                    if len(strm) == 0:
                        continue
                    strm_coords = torch.tensor(strm, dtype=torch.float32)
                    dists = pairwise_euclidean_distance(stim_coords, strm_coords)  
                    min_per_stim = torch.minimum(min_per_stim, dists.min(dim=1).values)

                for k in range(n_stim):
                    val = float(min_per_stim[k].item())
                    rows.append((pat, alg, k+1, val))

    df_ref = pd.DataFrame(rows, columns=['patient', 'algorithm', 'stim_point', 'dist_refined'])
    if missing:
        print(f"{len(missing)} tract files were missing (see prints above).")
    return df_ref

# combine sources
sources = [(os.path.join(path, 'results/80_20_bundle_linear/part_F/tract_refinement/'),                             # bundles_linear
               ['CST_ifod2_1.tck', 'CST_ifod2_tms_28.tck', 'CST_trekker_70.tck', 'CST_trekker_tms_4.tck', 
                'CST_fact_68.tck', 'CST_fact_tms_16.tck', 'CST_sdstream_1.tck', 'CST_sdstream_tms_5.tck'])]
# sources = [(os.path.join(path, 'results/80_20_bundle_sqrt/part_F/tract_refinement/'),                             # bundles_sqrt
#                ['CST_ifod2_1.tck', 'CST_ifod2_tms_57.tck', 'CST_trekker_1.tck', 'CST_trekker_tms_4.tck', 
#                 'CST_fact_55.tck', 'CST_fact_tms_11.tck', 'CST_sdstream_1.tck', 'CST_sdstream_tms_5.tck'])]
# sources = [(os.path.join(path, 'results/80_20_noBundle_linear/part_F/tract_refinement/'),                         # noBundles_linear
#                ['CST_ifod2_51.tck', 'CST_ifod2_tms_1.tck', 'CST_trekker_63.tck', 'CST_trekker_tms_1.tck', 
#                 'CST_fact_84.tck', 'CST_fact_tms_62.tck', 'CST_sdstream_48.tck', 'CST_sdstream_tms_51.tck'])]
# sources = [(os.path.join(path, 'results/80_20_noBundle_sqrt/part_F/tract_refinement/'),                           # noBundles_sqrt
#                ['CST_ifod2_15.tck', 'CST_ifod2_tms_1.tck', 'CST_trekker_1.tck', 'CST_trekker_tms_2.tck', 
#                 'CST_fact_35.tck', 'CST_fact_tms_62.tck', 'CST_sdstream_6.tck', 'CST_sdstream_tms_38.tck'])]


# compute refined distances for all sources
df_ref = compute_refined_distances(sources, path, pat_folders)
# merge with old data
df_ref_merged = pd.merge(data, df_ref, on=['patient','algorithm','stim_point'], how='left')
# create df for boxplot
df_box = (
    df_ref_merged
    .drop(columns=['dist_raw'], errors='ignore')  
    .rename(columns={'dist_refined': 'dist_raw'})  
)


def plot_correlations_refined(data, alg_list, alg_list_tms, model_type='sqrt', alpha_dict=None):
    """
    model_type : 'sqrt'   → radius = alpha*sqrt(x), Spearman, requires alpha_dict
                 'linear' → radius = alpha*x,        Pearson,  requires alpha_dict
                 'raw'    → no radius line,           Spearman, alpha_dict ignored
    """
    sns.set(style="whitegrid")

    ncols = max(len(alg_list), len(alg_list_tms))
    fig, axes = plt.subplots(2, ncols, figsize=(5 * ncols, 8), sharey=True)

    def plot_alg(ax, alg, data_alg, first_col=False, last_col=False):
        if data_alg.empty:
            ax.set_title(f"{alg}\n(no data)", fontsize=18)
            ax.axis('off')
            return

        data_pos = data_alg[data_alg['valence'] == 'p']
        data_neg = data_alg[data_alg['valence'] == 'n']

        # plot negative DES points in red (visualisation only, not used for correlation analysis)
        if not data_neg.empty:
            ax.scatter(data_neg['strength'], data_neg['dist_raw'],
                       color='red', alpha=0.4, s=30, zorder=2, label='Negative')

        # plot positive DES points
        if not data_pos.empty:
            ax.scatter(data_pos['strength'], data_pos['dist_raw'],
                       color='steelblue', alpha=0.6, s=30, zorder=3, label='Positive')

        # correlation on positive DES points only
        if len(data_pos) >= 3:
            if model_type == 'linear':
                r, p = pearsonr(data_pos['strength'], data_pos['dist_raw'])
                corr_label = 'r'
            else:  # 'sqrt' and 'raw' both use Spearman
                r, p = spearmanr(data_pos['strength'], data_pos['dist_raw'])
                corr_label = 'ρ'

            p_text = "$p$<0.001" if p < 0.001 else f"$p$={p:.3f}"
            title_str = f"{alg}\n ${corr_label}$={r:.2f}, {p_text}"
        else:
            title_str = f"{alg}\n(insufficient positive points)"

        # radius curve — only for sqrt and linear
        if model_type != 'raw' and alpha_dict is not None:
            alpha_val = alpha_dict.get(alg, None)
            if alpha_val is not None:
                x_range = np.linspace(0.1, 16, 300)
                y_radius = alpha_val * np.sqrt(x_range) if model_type == 'sqrt' else alpha_val * x_range
                ax.plot(x_range, y_radius, color='gray', linestyle='--',
                        linewidth=1.5, zorder=1, label=f'Model (α={alpha_val})')

        ax.set_xlim(0, 16)
        ax.set_ylim(0, 45)
        ax.set_xticks([0, 3, 6, 9, 12, 15])
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_title(title_str, fontsize=14, pad=15)
        ax.set_xlabel("Stimulation strength (mA)", fontsize=13)
        ax.set_ylabel("Distance (mm)" if first_col else "", fontsize=13)
        ax.tick_params(axis='both', which='major', labelsize=12)

        if last_col:
            ax.tick_params(axis='y', which='both', labelright=True)

        ax.legend(fontsize=8, loc='upper left', frameon=False)

    for i, alg in enumerate(alg_list):
        data_alg = data[(data['algorithm'] == alg) & data['dist_raw'].notna()]
        plot_alg(axes[0, i], alg, data_alg,
                 first_col=(i == 0), last_col=(i == len(alg_list) - 1))

    for i, alg in enumerate(alg_list_tms):
        data_alg = data[(data['algorithm'] == alg) & data['dist_raw'].notna()]
        plot_alg(axes[1, i], alg, data_alg,
                 first_col=(i == 0), last_col=(i == len(alg_list_tms) - 1))

    plt.subplots_adjust(hspace=0.8)
    model_label = {'sqrt': 'Sqrt model', 'linear': 'Linear model', 'raw': 'Raw distances'}[model_type]
    plt.suptitle(f"Distance vs Stimulation Strength — {model_label}", fontsize=16, y=1.03)
    plt.savefig('/path/to/folder/correlation.svg')
    plt.show()

# alpha dicts 
alpha_bundles_linear = {
    'ifod2': 2.2, 'ifod2_tms': 1.3,
    'trekker': 0.9, 'trekker_tms': 1.1,
    'fact': 2.4, 'fact_tms': 1.2,
    'sdstream': 1.4, 'sdstream_tms': 1.0,
}

# alpha_bundles_sqrt = {
#     'ifod2': 5.4, 'ifod2_tms': 4.8,
#     'trekker': 4.7, 'trekker_tms': 5.3,
#     'fact': 5.8, 'fact_tms': 6.1,
#     'sdstream': 6.3, 'sdstream_tms': 4.2,
# }

# alpha_noBundles_linear = {
#     'ifod2': 0.8, 'ifod2_tms': 0.8,
#     'trekker': 0.8, 'trekker_tms': 0.5,
#     'fact': 1.0, 'fact_tms': 1.7,
#     'sdstream': 1.1, 'sdstream_tms': 1.5,
#     'dual_tensor': 1.5, 'dual_tensor_tms': 2.0
# }

# alpha_noBundles_sqrt = {
#     'ifod2': 3.2, 'ifod2_tms': 4.6,
#     'trekker': 3.7, 'trekker_tms': 3.5,
#     'fact': 3.9, 'fact_tms': 4.5,
#     'sdstream': 4.6, 'sdstream_tms': 4.5,
#     'dual_tensor': 5.4, 'dual_tensor_tms': 6.2
# }

# # Raw distances (no model, no alpha)
# plot_correlations_refined(
#     data,
#     ['ifod2', 'trekker', 'fact', 'sdstream', 'dual_tensor'],
#     ['ifod2_tms', 'trekker_tms', 'fact_tms', 'sdstream_tms', 'dual_tensor_tms'],
#     model_type='raw'
# )

# Optimised — sqrt model
# plot_correlations_refined(
#     df_box,
#     ['ifod2', 'trekker', 'fact', 'sdstream'],
#     ['ifod2_tms', 'trekker_tms', 'fact_tms', 'sdstream_tms'],
#     alpha_dict=alpha_bundles_sqrt, # options: alpha_noBundles_sqrt, alpha_bundles_sqrt
#     model_type='sqrt'
# )

# # Optimised — linear model
plot_correlations_refined(
    df_box,
    ['ifod2', 'trekker', 'fact', 'sdstream'],
    ['ifod2_tms', 'trekker_tms', 'fact_tms', 'sdstream_tms'],
    alpha_dict=alpha_bundles_linear, # options: alpha_noBundles_linear, alpha_bundles_sqrt
    model_type='linear'
)



# PART B
# boxplot of raw distances between MEP- and non-MEP-evoking DES points and tract

# compute refined distances 
def compute_refined_distances_from_sources(path, pat_folders, sources):
    rows = []

    for source_dir, tracts_dir in sources:
        for pat in pat_folders:
            stim_file = os.path.join(path, pat, "stim_coords_T.txt")
            stim_coords_np = np.genfromtxt(stim_file)
            stim_coords_np = np.atleast_2d(stim_coords_np)[:, :3]
            stim_coords = torch.tensor(stim_coords_np, dtype=torch.float32)
            n_stim = stim_coords.shape[0]

            for tract_file in tracts_dir:
                tract_path = os.path.join(source_dir, pat, tract_file)
                alg = _clean_alg_name(tract_file)

                tck = nib.streamlines.load(tract_path).streamlines
                min_per_stim = torch.full((n_stim,), float('inf'))

                for strm in tck:
                    strm_coords = torch.tensor(strm, dtype=torch.float32)
                    dists = torch.cdist(stim_coords, strm_coords)
                    min_per_stim = torch.minimum(
                        min_per_stim, dists.min(dim=1).values
                    )

                for k in range(n_stim):
                    val = float(min_per_stim[k].item())

                    # convert inf → NaN
                    if np.isinf(val):
                        val = np.nan

                    rows.append((pat, alg, k + 1, val))

    df_ref = pd.DataFrame(
        rows,
        columns=['patient', 'algorithm', 'stim_point', 'dist_refined']
    )
    return df_ref


# merge
df_ref = compute_refined_distances_from_sources(path, pat_folders, sources)

df_ref_merged = pd.merge(
    data,
    df_ref,
    on=['patient', 'algorithm', 'stim_point'],
    how='left'
)

df_opt = (
    df_ref_merged
    .drop(columns=['dist_raw'])
    .rename(columns={'dist_refined': 'dist_raw'})
)


# plot
def plot_dist_boxplots(data_nat, data_opt, alg_list):

    sns.set(style="whitegrid")
    rng = np.random.default_rng(42)

    data_nat = data_nat.copy()
    data_nat['source'] = 'native'

    data_opt = data_opt.copy()
    data_opt['source'] = 'optimised'

    full = pd.concat([data_nat, data_opt], ignore_index=True)

    full['dist_raw'] = full['dist_raw'].replace([np.inf, -np.inf], np.nan)

    full['valence'] = full['valence'].replace({'p': 'pos', 'n': 'neg'})
    full = full[full['dist_raw'].notna() & full['valence'].notna()]

    full['tract_type'] = full['algorithm'].apply(
        lambda a: 'functional' if '_tms' in a else 'anatomy'
    )
    full['alg_base'] = full['algorithm'].str.replace('_tms$', '', regex=True)

    alg_bases = [a.replace('_tms', '') for a in alg_list]

    palette   = {'pos': 'orange', 'neg': 'royalblue'}
    hatch_map = {'anatomy': '', 'functional': '///'}

    box_w      = 0.5
    inner_gap  = 0.08
    type_gap   = 0.40
    source_gap = 0.65

    width_ratios = []
    for alg in alg_bases:
        df_alg = full[full['alg_base'] == alg]

        has_opt = (
            df_alg[df_alg['source'] == 'optimised']['dist_raw']
            .notna()
            .any()
        )

        n_sources = 2 if has_opt else 1
        width_ratios.append(n_sources)

    ncols = len(alg_bases)
    fig, axes = plt.subplots(
        1, ncols,
        figsize=(5.5 * ncols, 7),
        sharey=True,
        gridspec_kw={'width_ratios': width_ratios}
    )

    if ncols == 1:
        axes = [axes]

    for ax_i, (ax, alg) in enumerate(zip(axes, alg_bases)):

        df_alg = full[full['alg_base'] == alg]

        has_opt = (
            df_alg[df_alg['source'] == 'optimised']['dist_raw']
            .notna()
            .any()
        )

        sources = ['native', 'optimised'] if has_opt else ['native']
        types   = ['anatomy', 'functional']
        vals    = ['pos', 'neg']

        positions    = {}
        source_spans = {}
        type_spans   = {}

        x = 0
        for src in sources:
            src_start = x
            for tt in types:
                tt_start = x
                for val in vals:
                    positions[(src, tt, val)] = x
                    x += box_w + inner_gap
                x -= inner_gap
                type_spans[(src, tt)] = (tt_start, x)
                x += type_gap
            x -= type_gap
            source_spans[src] = (src_start, x)
            x += source_gap
        x -= source_gap
        total_width = x

        for (src, tt, val), x_center in positions.items():

            df_sub = df_alg[
                (df_alg['source']     == src) &
                (df_alg['tract_type'] == tt) &
                (df_alg['valence']    == val)
            ]['dist_raw']

            df_sub = df_sub.replace([np.inf, -np.inf], np.nan).dropna()

            if df_sub.empty:
                continue

            bp = ax.boxplot(
                df_sub,
                positions=[x_center],
                widths=box_w,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color='black', linewidth=2),
                whiskerprops=dict(color='dimgrey', linewidth=1.5),
                capprops=dict(color='dimgrey', linewidth=1.5),
                boxprops=dict(linewidth=1.5),
            )

            for patch in bp['boxes']:
                patch.set_facecolor(palette[val])
                patch.set_alpha(0.75)
                patch.set_hatch(hatch_map[tt])
                patch.set_edgecolor('dimgrey')

            jitter = rng.uniform(-0.12, 0.12, size=len(df_sub))
            ax.scatter(
                x_center + jitter,
                df_sub,
                color='black',
                alpha=0.4,
                s=10,
                zorder=3
            )

        ax.set_title(alg.upper(), fontsize=13, fontweight='bold', pad=10)
        ax.set_xlim(-0.6, total_width + 0.4)
        ax.set_ylim(0, 50)

        if ax_i == 0:
            ax.set_ylabel("Distance in mm", fontsize=13)

        ax.tick_params(axis='y', labelsize=12)
        ax.tick_params(axis='x', length=0)

        for spine in ['top', 'right', 'bottom', 'left']:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_linewidth(1.0)
            ax.spines[spine].set_color('#cccccc')

        ax.yaxis.grid(True, color='#e5e5e5')
        ax.xaxis.grid(False)

        ax.set_xticks(list(positions.values()))
        ax.set_xticklabels(
            [v.capitalize() for (_, _, v) in positions.keys()],
            fontsize=8,
            rotation=45,
            ha='right'
        )

        for (src, tt), (x0, x1) in type_spans.items():
            ax.text(
                (x0 + x1) / 2,
                -0.10,
                tt.capitalize(),
                ha='center',
                va='top',
                fontsize=8,
                color='dimgrey',
                transform=ax.get_xaxis_transform()
            )

        for src, (x0, x1) in source_spans.items():
            ax.text(
                (x0 + x1) / 2,
                -0.18,
                src.capitalize(),
                ha='center',
                va='top',
                fontsize=9,
                fontweight='bold',
                transform=ax.get_xaxis_transform()
            )

    legend_elements = [
        mpatches.Patch(facecolor='orange', edgecolor='dimgrey',
                       label='Positive stimulation points'),
        mpatches.Patch(facecolor='royalblue', edgecolor='dimgrey',
                       label='Negative stimulation points'),
        mpatches.Patch(facecolor='white', edgecolor='dimgrey',
                       hatch='', label='Anatomy'),
        mpatches.Patch(facecolor='white', edgecolor='dimgrey',
                       hatch='///', label='Functional'),
    ]

    fig.legend(handles=legend_elements, loc='lower center',
               ncol=4, fontsize=12, frameon=False,
               bbox_to_anchor=(0.5, -0.01))

    plt.suptitle(
        "Raw Distances Between Stimulation Points and Tract",
        fontsize=16, y=1.01
    )

    plt.subplots_adjust(wspace=0.08, bottom=0.30)
    plt.savefig('/path/to/folder/distance.svg')
    plt.show()


plot_dist_boxplots(
    data,
    df_opt,
    ['ifod2', 'trekker', 'fact', 'sdstream', 'dual_tensor'],
)
