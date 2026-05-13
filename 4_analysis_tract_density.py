#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code 
A) creates tracts with 20,000 streamlines 
B) calculates the similarity score per streamline based on 2_analysis_refinement_streamline_similarity.py
C) calculates the number of voxels that each tractography passes through 
D) plots the tracts volume at different percentiles of excluded streamlines (incremental exclusion of streamlines with low similarity score)
"""

import os
import pandas as pd
import numpy as np
import nibabel as nib
import time
from dipy.tracking.streamline import set_number_of_points
from datetime import datetime
import subprocess
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


date_suffix = datetime.now().strftime("%y%m%d")
patients = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 
# retrieve = 'YYMMDD' # data is saved by date, use this to read in dataframes 

# PART A
for pat in patients: 
    path = os.path.join('/path/to/parent/folder/'+pat+'/' )

    struc = np.zeros([3,3,3]) # process tms points (see 1_prepro.py)
    struc[:,0,0]=1
    struc[:,-1,0]=1
    struc[:,0,-1]=1
    struc[:,-1,-1]=1
    struc[0,:,0]=1
    struc[0,:,-1]=1
    struc[-1,:,0]=1
    struc[-1,:,-1]=1
    struc[0,0,:]=1
    struc[0,-1,:]=1
    struc[-1,0,:]=1
    struc[-1,-1,:]=1
    
    dat = nib.load(path+'tms.nii')
    tms_raw = dat.get_fdata()
    tms = np.zeros(np.shape(tms_raw))
    x,y,z = np.where(tms_raw > 0)
    for i in range(np.shape(x)[0]):
        if np.sum(np.multiply(tms_raw[x[i]:x[i]+3,y[i]:y[i]+3,z[i]:z[i]+3],struc))==20:
            tms[x[i]:x[i]+3,y[i]:y[i]+3,z[i]:z[i]+3]=1 
    tms_ind=np.where(tms>0) 
    lr=np.mean(tms_ind[0]) 
    if lr < np.shape(tms)[0]/2: 
        side = 'left'
    else:
        side = 'right'  


    # streamline generation using anatomy- and TMS-based seeding regions for SD_Stream, iFOD2, FACT, and PTT
    tract_alg = [
        ('SD_Stream', 'sdstream', 'wm_tournier_c.mif'),
        ('iFOD2', 'ifod2', 'wm_tournier_c.mif'),  
        ('FACT', 'fact', 'peaks.nii.gz') 
        ]

    out_path = '/path/to/parent/folder/tract_density/'
    
    for alg, out, diff in tract_alg: 
        if os.path.isdir('/mediapath/to/parent/folder/tract_density/'+out) == False:  
                os.system('mkdir /path/to/parent/folder/tract_density/'+out)
        os.system('tckgen -algorithm '+alg+' '+path+diff+' '+out_path+out+'/'+pat+'_CST.tck -select 200000 -seeds 10000000000 -exclude '+path+
                  'exclusion_mask_c.nii -seed_unidirectional -seed_image '+path+'m1_roi.nii.gz -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')
        
        if os.path.isdir('/path/to/parent/folder/tract_density/'+out+'_tms') == False:  
                os.system('mkdir /path/to/parent/folder/tract_density/'+out+'_tms')
        os.system('tckgen -algorithm '+alg+' '+path+diff+' '+out_path+out+'_tms/'+pat+'_CST.tck -select 200000 -seeds 10000000000 -exclude '+path+
                  'exclusion_mask_c.nii -seed_unidirectional -seed_image '+path+'tms.nii -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')


    # anatomy-based ptt  
    if os.path.isdir('/path/to/parent/folder/tract_density/ptt') == False:  
        os.system('mkdir /path/to/parent/folder/tract_density/ptt')
    fod = path+'wm_tournier.nii.gz'
    seed_m1 = path+'m1_roi.nii.gz'
    seed_stem = path+'brainstem_roi.nii.gz'
    exclusion_mask = path+'exclusion_mask_c.nii'
    output_tck = '/path/to/parent/folder/tract_density/ptt/'+pat+'_CST.tck'
    
    command = [
        '/path/to/trekker_linux', 
        'track',
        fod, 
        '--seed', seed_m1,
        '--seed_count', '200000',
        '--seed_trials', '2000000', 
        '--pathway', 'require_entry_A', seed_m1,
        '--pathway', 'require_entry_B', seed_stem,
        '--pathway', 'discard_if_enters_A', exclusion_mask,
        '--pathway', 'discard_if_enters_B', exclusion_mask,
        '--minlength', '80', 
        '--maxlength', '180', 
        '--stopAtMax',
        '--output', output_tck,
        '-n', '80',
        '--force']
    subprocess.run(command, check=True)
    
    # tms-based ptt  
    if os.path.isdir('/path/to/parent/folder/tract_density/ptt_tms') == False:  
        os.system('mkdir /path/to/parent/folder/tract_density/ptt_tms')
    seed_tms = path+'tms.nii'
    output_tms_tck = '/path/to/parent/folder/tract_density/ptt_tms/'+pat+'_CST.tck'

    command = [
        '/path/to/trekker_linux', 
        'track',
        fod, 
        '--seed', seed_tms,
        '--seed_count', '200000', 
        '--seed_trials', '2000000', 
        '--pathway', 'require_entry_A', seed_tms,
        '--pathway', 'require_entry_B', seed_stem,
        '--pathway', 'discard_if_enters_A', exclusion_mask,
        '--pathway', 'discard_if_enters_B', exclusion_mask,
        '--minlength', '80', 
        '--maxlength', '180', 
        '--stopAtMax',
        '--output', output_tms_tck,
        '-n', '80',
        '--force']
    subprocess.run(command, check=True)

    print(f'Tractography for {pat} completed...')



# PART B
start = time.time()
alg_list = ['fact', 'fact_tms', 'sdstream', 'sdstream_tms', 'ifod2', 'ifod2_tms', 'ptt', 'ptt_tms']

def streamline_similarity(patients, alg_list, sub, segments=101):
    results_sub = []             
    
    for pat in patients:       
        for alg in alg_list:
            path_strm = os.path.join('/path/to/parent/folder/tract_density/'+alg+'/'+pat+'_CST.tck')
            if not os.path.exists(path_strm):
                continue
            print(f'Calculating similarity index for {alg} in {pat}...')
            strm_total = nib.streamlines.load(path_strm).streamlines
            
            if len(strm_total) < 20000:
                print(f"{pat} – {alg}: skipping as number of streamlines = {len(strm_total)}")
                continue
            
            os.makedirs(f'tmp/{alg}', exist_ok=True)
            # create subsamples
            sizes = [2000, 5000, 10000, 15000, 20000]
            
            for siz in sizes:
                out = f'tmp/{alg}/{pat}_{siz}.tck'
                if not os.path.exists(out):
                    os.system(f'tckedit {path_strm} -number {siz} {out}')
            
            for tck in os.listdir(f'tmp/{alg}'):
                if not tck.startswith(pat):
                    continue
                tck_path = os.path.join(f'tmp/{alg}', tck)
                strm = nib.streamlines.load(tck_path).streamlines
                n = len(strm)
                           
                resampled = [set_number_of_points(s, segments) for s in strm]
                # 1) vector segments 
                vecs = np.array([s[1:] - s[:-1] for s in resampled])
    
                # 2) normalize 
                norms = np.linalg.norm(vecs, axis=2, keepdims=True) 
                norms = np.where(norms == 0, 1e-9, norms) 
                normed_vecs = vecs / norms
                
                # 3) calculate similarity score per strm pair and per strm increment
                sim_pair = np.zeros([n,n]) 
                for i in range(n):
                    sim = [np.sum(normed_vecs[i,:,:]*normed_vecs[j,:,:],axis=1) for j in range(n)]
                    sim_pair[i,:]=np.mean(sim,axis=1)
                    sim_pair[i,i]=0
                
                k_top = max(1, int(np.floor(sub * (n - 1)))) 
                score_sub = np.zeros(n)
                for i in range(n):
                    row = sim_pair[i, :].copy()
                    row[i] = -np.inf                            
                    top_indices = np.argpartition(row, -k_top)[-k_top:]
                    score_sub[i] = np.mean(row[top_indices])
                
                for i in range(n):
                    results_sub.append((pat, alg, tck, i, float(score_sub[i])))
                                    
    return pd.DataFrame(results_sub, columns=['patient', 'alg', 'subsample', 'strm_id', 'similarity'])

all_sim_sub = streamline_similarity(patients, alg_list, sub=0.3) # sub: allows subsets of bundles for similarity score calculation
end = time.time()
print(f'Elapsed time: {end - start:.2f}sec')

# save dataframes 
all_sim_sub.to_csv(f'/path/to/parent/folder/tract_density/A_similarity_sub_{date_suffix}.txt', sep="\t", index=False)

# # read in dataframes
# all_sim_sub = pd.read_csv(f'/media/nas/Johannes/EPTIIN/tract_density/A_similarity_sub_{retrieve}.txt', sep="\t")



# PART C 
start = time.time()
def get_reference_image(pat):
    base = f'/path/to/parent/folder/{pat}'
    ref = os.path.join(base+'/t1.nii')
    
    res = subprocess.run(
        ['mrinfo', ref, '-spacing'],
        capture_output=True, text=True, check=True
    )
    voxel_size = list(map(float, res.stdout.strip().split()))
    
    # check if already 1x1x1
    if all(abs(v - 1.0) < 1e-3 for v in voxel_size):
        return ref

    # otherwise regrid
    os.makedirs('tempfile', exist_ok=True)
    ref_img = f'tempfile/{pat}_t1_1mm.nii'

    if not os.path.exists(ref_img):
        subprocess.run([
            'mrgrid',
            ref,
            'regrid',
            ref_img,
            '-voxel', '1,1,1'
        ], check=True)

    return ref_img

def compute_volume_python(streamlines, ref_img):
    img = nib.load(ref_img)
    affine = img.affine
    inv_affine = np.linalg.inv(affine)
    voxel_size = np.prod(img.header.get_zooms()[:3])

    # concatenate all streamline points into one array
    all_points = np.vstack(streamlines)  

    # map points to voxel coordinates
    vox_coords = nib.affines.apply_affine(inv_affine, all_points)
    vox_coords = np.round(vox_coords).astype(int)

    # Count unique voxel coordinates
    structured = np.ascontiguousarray(vox_coords).view(
        np.dtype((np.void, vox_coords.dtype.itemsize * 3))
    )
    unique_voxels = np.unique(structured).view(vox_coords.dtype).reshape(-1, 3)

    volume_mm3 = unique_voxels.shape[0] * voxel_size
    return volume_mm3

def volume_per_sim(df, alg_list, patients,percentiles=np.append(np.arange(0,1.0,0.1),0.99)):
    results = []

    for pat in patients:
        for alg in alg_list:
            print(f'\nAnalysing {alg} for {pat}')

            data = df[(df['patient']==pat) & (df['alg']==alg)]
            if data.empty:
                print('df empty')
                continue

            for tck in data['subsample'].unique():

                tck_path = os.path.join(f'tmp/{alg}', tck)
                if not os.path.exists(tck_path):
                    print(f'tck_path issue for {tck} in {pat}')
                    continue

                tractogram_file = nib.streamlines.load(tck_path)
                strm = tractogram_file.streamlines
                data_sub = data[data['subsample']==tck]

                for cutoff in percentiles:

                    if cutoff > 0:
                        thr = data_sub['similarity'].quantile(cutoff)
                        keep_df = data_sub[data_sub['similarity'] > thr]
                        if keep_df.empty:
                            keep_df = data_sub
                    else:
                        keep_df = data_sub

                    keep_ids = keep_df['strm_id'].values
                    selected = [strm[i] for i in keep_ids]

                    ref_img = get_reference_image(pat)
                    print(f"Patient: {pat}, Algorithm: {alg}, TCK: {tck}, #streamlines: {len(strm)}, cutoff: {cutoff}, keep_ids: {len(keep_ids)}")
                    volume = compute_volume_python(selected, ref_img)

                    results.append({
                        'patient': pat,
                        'alg': alg,
                        'subsample': tck,
                        'cutoff': cutoff,
                        'volume': volume
                    })
    return pd.DataFrame(results)


vol_df = volume_per_sim(all_sim_sub, alg_list, patients)
end = time.time()
print(f'Elapsed time: {end - start:.2f}sec')

# save dataframes 
vol_df.to_csv(f'/path/to/parent/folder/tract_density/B_volume_sub_{date_suffix}.txt', sep="\t", index=False)



# PART D
def plot_volume_panels(df):
    alg_order = ['ifod2', 'ptt', 'fact', 'sdstream',
                 'ifod2_tms', 'ptt_tms', 'fact_tms', 'sdstream_tms']

    df = df.copy()
    df['subsample_size'] = df['subsample'].str.extract(r'_(\d+)\.tck$').astype(int)
    sizes = sorted(df['subsample_size'].unique())

    palette = sns.color_palette('tab10', n_colors=len(sizes))
    size_to_color = {s: palette[i] for i, s in enumerate(sizes)}

    cutoff_vals = sorted(df['cutoff'].unique())
    cutoff_pcts = [int(c * 100) for c in cutoff_vals]
    x_positions = np.arange(len(cutoff_vals))
    box_width = 0.12
    n_sizes = len(sizes)
    offsets = np.linspace(-(n_sizes - 1) / 2, (n_sizes - 1) / 2, n_sizes) * box_width * 1.2

    fig, axes = plt.subplots(2, 4, figsize=(22, 10), sharey=True)
    axes = axes.flatten()

    for ax_idx, alg in enumerate(alg_order):
        ax = axes[ax_idx]
        data_alg = df[df['alg'] == alg]

        legend_patches = []

        for s_idx, siz in enumerate(sizes):
            color = size_to_color[siz]
            color_alpha = (*color, 0.35)   
            offset = offsets[s_idx]

            data_siz = data_alg[data_alg['subsample_size'] == siz]

            box_data = []
            scatter_x = []
            scatter_y = []

            for x_pos, cutoff in zip(x_positions, cutoff_vals):
                vals = data_siz[data_siz['cutoff'] == cutoff]['volume'].values
                box_data.append(vals)
                scatter_x.extend([x_pos + offset] * len(vals))
                scatter_y.extend(vals.tolist())

            ax.boxplot(
                box_data,
                positions=x_positions + offset,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                medianprops=dict(color='black', linewidth=1.5),
                whiskerprops=dict(color='black', linewidth=0.8),
                capprops=dict(color='black', linewidth=0.8),
                boxprops=dict(facecolor=color_alpha, edgecolor='black', linewidth=0.8),
            )

            ax.scatter(
                scatter_x, scatter_y,
                color=color, alpha=0.4, s=18, zorder=3, linewidths=0
            )

            legend_patches.append(
                mpatches.Patch(facecolor=(*color, 0.5), edgecolor='black', linewidth=0.8,
                               label=str(siz))
            )

        ax.set_title(alg, fontsize=11)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(cutoff_pcts, fontsize=8)
        ax.set_xlabel('Exclusion percentile (%)', fontsize=9)
        ax.set_ylabel('Volume (mm³)', fontsize=9)
        ax.legend(handles=legend_patches, title='Subsample size', fontsize=7,
                  title_fontsize=8, loc='upper right')
        sns.despine(ax=ax)

    plt.suptitle('Tract volume vs. exclusion percentile by algorithm', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig('/path/to/parent/folder/tract_density/volume.svg')
    plt.show()

plot_volume_panels(vol_df)

# os.system('rm -rf tmp')
