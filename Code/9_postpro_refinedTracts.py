#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script is to be run after 1_prepro.py, 2_analysis_refinement_streamline_similarity.py, and 7_postpro_nobundleTracts.py. As input it requires cavity masks, t1 image, and optimised tractography.
It calculates:
A) overlap scores between tractography and the resection cavity 
B) overlap scores of anatomy- and function-based tractography
C) the distance between tractography and the border of the resection cavity 
D) the number of streamlines passing throught the resection cavity 
"""

import nibabel as nib
import numpy as np
import os
import tempfile
import re
import subprocess
import glob
import torch
from torchmetrics.functional import pairwise_euclidean_distance

pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 

patient_path = input("Enter the patient's folder name: ")
parent_path = '/path/to/parent/folder/'
path = os.path.join(parent_path, patient_path+'/')

if os.path.isdir(path+'postpro') == True: 
    path_p = os.path.join(parent_path, patient_path+'/postpro/')
else: 
    print('postpro folder is missing. Folder must be named _postpro_ and contain cavity.nii.gz and t1p.nii (post-op T1).')


opt_path = 'opt_noBundle_sqrt' # options: opt_noBundle_sqrt, opt_noBundle_linear, opt_Bundle_sqrt, opt_Bundle_linear
opt_tract_path = '80_20_noBundle_sqrt'


tract_alg =  [ # noBundle_sqrt
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_ifod2_15'), 
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_ifod2_tms_1'),          
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_trekker_1'),            
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_trekker_tms_2'),        
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_fact_35'),              
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_fact_tms_62'),           
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_sdstream_6'),           
    ('results/80_20_noBundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_sdstream_tms_38')]

# tract_alg =  [ # noBundle_linear
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_ifod2_51'), 
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_ifod2_tms_1'),          
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_trekker_63'),            
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_trekker_tms_1'),        
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_fact_84'),              
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_fact_tms_62'),           
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_sdstream_48'),           
#     ('results/80_20_noBundle_linear/part_F/tract_refinement/'+patient_path, 'CST_sdstream_tms_51')]      

# tract_alg =  [ # Bundle_sqrt
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_ifod2_1'), 
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_ifod2_tms_57'),          
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_trekker_1'),            
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_trekker_tms_4'),        
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_fact_55'),              
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_fact_tms_11'),           
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_sdstream_1'),           
#     ('results/80_20_bundle_sqrt/part_F/tract_refinement/'+patient_path, 'CST_sdstream_tms_5')]   

# tract_alg =  [ # Bundle_linear
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_ifod2_1'), 
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_ifod2_tms_28'),          
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_trekker_70'),            
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_trekker_tms_4'),        
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_fact_68'),              
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_fact_tms_16'),           
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_sdstream_1'),           
#     ('results/80_20_bundle_linear/part_F/tract_refinement/'+patient_path, 'CST_sdstream_tms_5')]   


t = os.path.join(path_p, opt_path)
os.makedirs(t, exist_ok=True)

with tempfile.TemporaryDirectory() as s_path:
    print('created temporary directory', s_path)

    print('Converting tck to nii...')
    for input_dir, alg in tract_alg:
        tck_path = os.path.join(parent_path, input_dir, alg+'.tck')
        result = subprocess.run(
            ['tckinfo', tck_path],
            capture_output=True,
            text=True
        )
        n_streamlines = 0  
        for line in result.stdout.splitlines():
            if 'count:' in line:
                n_streamlines = int(line.split()[-1])
                break
        if n_streamlines < 1:
            print(f"Skipping {alg}, only {n_streamlines} streamlines")
            continue

        os.system('tckmap '+parent_path+input_dir+'/'+alg+'.tck '+path_p+opt_path+'/'+alg+'_CST.nii -template '+path+'t1.nii -force')



# PART A
print('Calculating overlap between tractography and resection cavity...')

def calculate_overlap(img1_path, img2_path):
    img1_nib = nib.load(img1_path)
    img2_nib = nib.load(img2_path)

    img1_data = img1_nib.get_fdata().astype(bool)
    img2_data = img2_nib.get_fdata().astype(bool)

    if img1_data.shape != img2_data.shape:
        raise ValueError("The two images have different dimensions and cannot be compared directly.")

    intersection = np.logical_and(img1_data, img2_data)
    union = np.logical_or(img1_data, img2_data)

    vol_intersection = np.sum(intersection)
    vol_img1 = np.sum(img1_data)
    vol_img2 = np.sum(img2_data)
    vol_union = np.sum(union)

    dice_coefficient = 2 * vol_intersection / (vol_img1 + vol_img2) if (vol_img1 + vol_img2) > 0 else 0
    jaccard_index = vol_intersection / vol_union if vol_union > 0 else 0
    overlap_percentage_1 = (vol_intersection / vol_img1 * 100) if vol_img1 > 0 else 0
    overlap_percentage_2 = (vol_intersection / vol_img2 * 100) if vol_img2 > 0 else 0
    mutual_overlap_percentage = jaccard_index * 100
    tract_in_cavity_ratio = vol_intersection / vol_img1

    results = {
        "Dice Coefficient": float(f'{dice_coefficient:.8f}'),
        "Jaccard Index": float(f'{jaccard_index:.8f}'),
        "Overlap of Tract in Cavity (%)": float(f'{overlap_percentage_1:.8f}'),
        "Overlap of Cavity in Tract (%)": float(f'{overlap_percentage_2:.8f}'),
        "Mutual Overlap (%)": float(f'{mutual_overlap_percentage:.8f}'),
        "Voxel Counts Cavity": int(vol_img1),
        "Voxel Counts Tract": int(vol_img2),
        "Intersection": int(vol_intersection),
        "Union": int(vol_union),
        "Tract in Cavity Ratio": float(tract_in_cavity_ratio)
    }
    
    return results


tracts = os.listdir(path_p+opt_path)

o = os.path.join(path_p, 'overlap_scores/'+opt_path)
os.makedirs(o, exist_ok=True)

for tract in tracts:
    print(f'Results for {tract}')
    overlap_score = calculate_overlap(path_p+'cavity_r.nii', path_p+opt_path+'/'+tract)
    print(overlap_score)
    tract_name = tract.replace('.nii', '')
    out_file = path_p+ 'overlap_scores/'+opt_path+'/' + f'overlap_scores_{tract_name}.txt' 
    with open(out_file, 'w') as f:
        for key, value in overlap_score.items():
            f.write(f"{value} # {key}\n")



# PART B
print('Calculating overlap between anatomy- and function-based tractography...')

output_dir = os.path.join(path_p, 'overlap_scores_tracts/'+opt_path)
os.makedirs(output_dir, exist_ok=True)

mask_mif = os.path.join(path, "mask_r.mif")

files = os.listdir(path_p+opt_path)
names = [f.replace("_CST.nii", "") for f in files]
names_clean = [re.sub(r'_\d+$', '', n) for n in names] 

tracts_anat = [n for n in names_clean if not "_tms" in n]
tracts_func = [n for n in names_clean if "_tms" in n]

valid_pairs = []
for anat in tracts_anat:
    func = anat + "_tms"
    if func in tracts_func:
        valid_pairs.append((anat, func))

print("Using tracts:", valid_pairs)

def load_mask_from_mif(mif_path):
    """Convert mask.mif to NIfTI only temporarily and load it into memory."""
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as tmpfile:
        subprocess.run(['mrconvert', mif_path, tmpfile.name, '-force'], check=True)
        mask_img = nib.load(tmpfile.name)
        mask_data = mask_img.get_fdata()
    return mask_img, mask_data

def find_mask_z_range(mask_data): 
    mask_bool = mask_data > 0
    z_idxs = np.where(np.any(mask_bool, axis=(0,1)))[0]
    if z_idxs.size == 0:
        raise ValueError("Mask is empty.")
    return int(z_idxs.min()), int(z_idxs.max())

def dice_between_images(img1_bool, img2_bool):
    v1 = img1_bool.sum()
    v2 = img2_bool.sum()
    inter = np.logical_and(img1_bool, img2_bool).sum()
    return (2.0 * inter / (v1 + v2)) if (v1 + v2) > 0 else 0.0


mask_img, mask_data = load_mask_from_mif(mask_mif)
min_z, max_z = find_mask_z_range(mask_data)

z_indices = np.arange(min_z, max_z + 1)
z_groups = np.array_split(z_indices, 3)

part_names = ["Bottom 1/3", "Middle 1/3", "Top 1/3"] 

for tract_anat, tract_func in valid_pairs:
    img_anat_path = glob.glob(os.path.join(path_p+opt_path+'/', f"{tract_anat}_*_CST.nii"))[0]
    img_func_path = glob.glob(os.path.join(path_p+opt_path+'/', f"{tract_func}_*_CST.nii"))[0]
    
    if not (os.path.exists(img_anat_path) and os.path.exists(img_func_path)):
        print(f"Skipping {tract_anat}, missing files.")
        continue
    anat_img = nib.load(img_anat_path)
    func_img = nib.load(img_func_path)

    if anat_img.shape != mask_img.shape or func_img.shape != mask_img.shape:
        print(f"Skipping {tract_anat}, shape mismatch with mask.")
        continue

    anat_bool = anat_img.get_fdata().astype(bool)
    func_bool = func_img.get_fdata().astype(bool)

    dice_global = dice_between_images(anat_bool, func_bool)

    per_third = []
    for g, name in zip(z_groups, part_names):
        if g.size == 0:
            d = 0.0
        else:
            s, e = int(g[0]), int(g[-1]) + 1
            d = dice_between_images(anat_bool[:, :, s:e], func_bool[:, :, s:e])
        per_third.append((name, d))

    out_scores = os.path.join(output_dir+'/', f"overlap_scores_{tract_anat}.txt")
    with open(out_scores, "w") as f:
        f.write(f"{dice_global:.8f} # General dice score\n")
        for name, d in per_third:
            f.write(f"{d:.8f} # Dice {name}\n")

    print(f"Saved scores for {tract_anat}")



# PART C
print('Calculating distance between resection cavity and tract...')

img_cav = nib.load(path_p+'cavity_r.nii')
cav = img_cav.get_fdata()
cav[cav<0.5]=0
cav[cav>0]=1
cav_ind = np.argwhere(cav != 0)
    
cav_surf = np.zeros(np.shape(cav))
for i in range(np.shape(cav_ind)[0]):
    c = cav_ind[i]
    if cav[c[0],c[1],c[2]+1]+cav[c[0],c[1],c[2]-1]+cav[c[0],c[1]+1,c[2]]+cav[c[0],c[1]-1,c[2]]+cav[c[0]+1,c[1],c[2]]+cav[c[0]-1,c[1],c[2]] != 6:
        cav_surf[c[0],c[1],c[2]] = 1
nft_img_cav = nib.Nifti1Image(cav_surf, img_cav.affine)
cav_coords = torch.tensor(nib.affines.apply_affine(img_cav.affine, np.argwhere(cav_surf > 0)), dtype=torch.float32) 


tracts = os.listdir(path_p + opt_path+'/') 

d = os.path.join(path_p, 'distances/'+opt_path)
os.makedirs(d, exist_ok=True)

s = os.path.join(path_p, 'tract_surface/'+opt_path)
os.makedirs(s, exist_ok=True)

for t in tracts:
    img_tract = nib.load(path_p+opt_path+'/'+t)
    tract = img_tract.get_fdata()
    tract[tract<0.5]=0
    tract[tract>0]=1
    tract_ind = np.argwhere(tract != 0)
    
    tract_surf = np.zeros(np.shape(tract))
    for i in range(np.shape(tract_ind)[0]):
        c = tract_ind[i]
        if tract[c[0],c[1],c[2]+1]+tract[c[0],c[1],c[2]-1]+tract[c[0],c[1]+1,c[2]]+tract[c[0],c[1]-1,c[2]]+tract[c[0]+1,c[1],c[2]]+tract[c[0]-1,c[1],c[2]] != 6:
            tract_surf[c[0],c[1],c[2]] = 1
    nft_img_tract = nib.Nifti1Image(tract_surf, img_tract.affine)
    nib.save(nft_img_tract, path_p+'tract_surface/'+opt_path+'/surface_'+t)
    tract_coords = torch.tensor(nib.affines.apply_affine(img_tract.affine, np.argwhere(tract_surf > 0)), dtype=torch.float32)
    
    distances = pairwise_euclidean_distance(tract_coords, cav_coords)
    min_dists = distances.min()
    np.savetxt(path_p+'distances/'+opt_path+'/dist_'+t.replace('.nii', '')+'.txt',  np.array([min_dists]))
    print(f'Distance from tract to resection cavity calculated for {t}...')
    
    
    
# PART D
print('Counting number of streamlines that pass through the resection cavity...')

t = os.path.join(path_p, 'traverse_cavity/'+opt_path)
os.makedirs(t, exist_ok=True)

tracts = os.listdir(parent_path+'results/'+opt_tract_path+'/part_F/tract_refinement/'+patient_path+'/')
for tr in tracts:
    tract_name = tr.replace('.tck', '')
    strm_in_cavity = 0
    tck_path = os.path.join(parent_path,'results', opt_tract_path,'part_F', 'tract_refinement', patient_path, tr)
    result = subprocess.run(
        ['tckinfo', tck_path],
        capture_output=True,
        text=True
    )
    n_streamlines = 0  
    for line in result.stdout.splitlines():
        if 'count:' in line:
            n_streamlines = int(line.split()[-1])
            break
    if n_streamlines < 1:
        print(f"Skipping {tract_name}, only {n_streamlines} streamlines")
        continue

    tck = nib.streamlines.load(parent_path+'results/'+opt_tract_path+'/part_F/tract_refinement/'+patient_path+'/' + tr).streamlines

    for n in range(len(tck)):
        strm_coords = torch.tensor(tck[n], dtype=torch.float32)
        dists = torch.cdist(strm_coords, cav_coords)
        if torch.any(dists <= 1): 
            strm_in_cavity += 1
    
    np.savetxt(path_p+'traverse_cavity/'+opt_path+'/n_strm_in_cavity_'+tract_name+'.txt', [strm_in_cavity])
    
    print(f'{strm_in_cavity} streamlines intersect with cavity for {tr}.')

print('Analyses completed!')
