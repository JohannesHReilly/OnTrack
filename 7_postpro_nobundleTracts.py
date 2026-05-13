#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script is to be run after 1_prepro.py and 2_analysis_refinement_streamline_similarity.py. As input it requires cavity masks, t1 image, and native (non-optimised) non-bundle-based tractography.
It calculates:
A) overlap scores between tractography and the resection cavity 
B) overlap scores of anatomy- and function-based tractography
C) the distance between tractography and hte border of the resection cavity 
D) the number of streamlines passing throught the resection cavity 
"""

import nibabel as nib
import numpy as np
import os
import tempfile
import subprocess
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



# create a mask of tractography
tract_alg = [
    ('fod_sdstream', 'sdstream'),
    ('fod_sdstream_tms', 'sdstream_tms'),
    ('fod_ifod2', 'ifod2'), 
    ('fod_ifod2_tms', 'ifod2_tms'),  
    ('fod_trekker', 'trekker'), 
    ('fod_trekker_tms', 'trekker_tms'), 
    ('dti_fact', 'fact'), 
    ('dti_fact_tms', 'fact_tms') 
]

t = os.path.join(path_p, "nonOpt_noBundle")
os.makedirs(t, exist_ok=True)

with tempfile.TemporaryDirectory() as s_path:
    print('created temporary directory', s_path)

    print ('Specifying strides...')
    if os.path.isfile(path+'t1.nii') and os.path.isfile(path_p+'t1p.nii') and os.path.isfile(path_p+'cavity.nii.gz'):
        os.system('mv '+path_p+'t1p.nii '+s_path+'t1p_.nii')
        os.system('mrconvert -strides 1,2,3 -clear_property comments '+s_path+'t1p_.nii '+path_p+'t1p.nii -force')
    else:
        print('T1 and/or T1p and/or cavity image is missing. File has to be t1.nii, t1_p.nii, or cavity.gz.nii')
        exit()

    print('Converting tck to nii...')
    for input_dir, alg in tract_alg:
        tck_path = os.path.join(path, input_dir, 'CST.tck') 
        result = subprocess.run(
            ['tckinfo', tck_path],
            capture_output=True,
            text=True
        )
        for line in result.stdout.splitlines():
            if 'count:' in line:
                n_streamlines = int(line.split()[-1])
                break
        if n_streamlines < 5000:
            print(f"Skipping {alg}, only {n_streamlines} streamlines")
            continue
        
        os.system('tckmap '+path+input_dir+'/CST.tck '+path_p+'/nonOpt_noBundle/'+alg+'_CST.nii -template '+path+'t1.nii -force') 


# copying binarised Brainlab-based tracts (processed with 1_prepro.py)
os.system('cp '+path+'dti_dual_tensor/dti.nii '+path_p+'/nonOpt_noBundle/'+'dual_tensor_CST.nii')
os.system('cp '+path+'dti_dual_tensor_tms/dti_tms.nii '+path_p+'/nonOpt_noBundle/'+'dual_tensor_tms_CST.nii')



# print('Co-registering t1_post to t1...')
# os.system('flirt -dof 6 -cost normmi -in  '+path_p+'t1p.nii -ref  '+path+'t1.nii -omat  '+path_p+'T_fsl.txt')
# os.system('transformconvert  '+path_p+'T_fsl.txt  '+path_p+'t1p.nii  '+path+'t1.nii flirt_import '+path_p+'T_t1p_to_t1.txt')
# os.system('mrtransform -linear  '+path_p+'T_t1p_to_t1.txt  '+path_p+'t1p.nii  '+path_p+'t1p_c.nii -force')
# os.system('mrtransform -linear '+path_p+'T_t1p_to_t1.txt  '+path_p+'cavity.nii.gz  '+path_p+'cavity_c.mif -force')


print('Co-registering t1_post to t1...')
os.system('antsRegistrationSyN.sh -d 3 -f '+path+'t1.nii -m '+path_p+'t1p.nii -o '+path_p+'t1p_to_t1_')
os.system('antsApplyTransforms -d 3 -i '+path_p+'t1p.nii -r '+path+'t1.nii -o '+path_p+'t1p_c.nii -t '+path_p+'t1p_to_t1_1Warp.nii.gz -t '+path_p+'t1p_to_t1_0GenericAffine.mat')
os.system('antsApplyTransforms -d 3 -i '+path_p+'cavity.nii.gz -r '+path+'t1.nii -o '+path_p+'cavity_c.nii -t '+path_p+'t1p_to_t1_1Warp.nii.gz -t '+path_p+'t1p_to_t1_0GenericAffine.mat')

os.system('mrgrid '+path_p+'cavity_c.nii regrid -template '+path+'t1.nii '+path_p+'cavity_r.nii')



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

tracts = os.listdir(path_p+'/nonOpt_noBundle/')

o = os.path.join(path_p, "overlap_scores/nonOpt_noBundle")
os.makedirs(o, exist_ok=True)

for tract in tracts:
    print(f'Results for {tract}')
    overlap_score = calculate_overlap(path_p+'cavity_r.nii', path_p+'nonOpt_noBundle/'+tract)
    print(overlap_score)
    tract_name = tract.replace('.nii', '')
    out_file = path_p+ 'overlap_scores/nonOpt_noBundle/' + f'overlap_scores_{tract_name}.txt'            
    with open(out_file, 'w') as f:
        for key, value in overlap_score.items():
            f.write(f"{value} # {key}\n")



# PART B
print('Calculating overlap between anatomy- and function-based tractography...')

output_dir = os.path.join(path_p, "overlap_scores_tracts/nonOpt_noBundle")
os.makedirs(output_dir, exist_ok=True)

mask_mif = os.path.join(path, "mask_r.mif")

files = os.listdir(path_p+"nonOpt_noBundle")
names = [f.replace("_CST.nii", "") for f in files]

tracts_anat = [n for n in names if not n.endswith("_tms")]
tracts_func = [n for n in names if n.endswith("_tms")]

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
    img_anat_path = os.path.join(path_p+'nonOpt_noBundle/', f"{tract_anat}_CST.nii")
    img_func_path = os.path.join(path_p+'nonOpt_noBundle/', f"{tract_func}_CST.nii")
        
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

    out_scores = os.path.join(output_dir, f"overlap_scores_{tract_anat}.txt")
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
nib.save(nft_img_cav, path_p+'cavity_surface.nii')
cav_coords = torch.tensor(nib.affines.apply_affine(img_cav.affine, np.argwhere(cav_surf > 0)), dtype=torch.float32) 


tracts = os.listdir(path_p+'/nonOpt_noBundle/')

d = os.path.join(path_p, "distances/nonOpt_noBundle")
os.makedirs(d, exist_ok=True)

s = os.path.join(path_p, "tract_surface/nonOpt_noBundle")
os.makedirs(s, exist_ok=True)
    
for t in tracts:
    img_tract = nib.load(path_p+'nonOpt_noBundle/'+t)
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
    nib.save(nft_img_tract, path_p+'tract_surface/nonOpt_noBundle/surface_'+t)
    tract_coords = torch.tensor(nib.affines.apply_affine(img_tract.affine, np.argwhere(tract_surf > 0)), dtype=torch.float32)
    
    distances = pairwise_euclidean_distance(tract_coords, cav_coords)
    min_dists = distances.min()
    np.savetxt(path_p+'distances/nonOpt_noBundle/dist_'+t.replace('.nii', '')+'.txt',  np.array([min_dists]))
    print(f'Distance from tract to resection cavity calculated for {t}...')



# PART D
print('Counting number of streamlines that pass through the resection cavity...')

tract_dirs = [
     ('fod_sdstream'),
     ('fod_sdstream_tms'),
     ('fod_ifod2'),
     ('fod_ifod2_tms'), 
     ('fod_trekker'), 
     ('fod_trekker_tms'), 
     ('dti_fact'), 
     ('dti_fact_tms')
]

t = os.path.join(path_p, "traverse_cavity/nonOpt_noBundle")
os.makedirs(t, exist_ok=True)

for input_dir in tract_dirs:

    tck = nib.streamlines.load(path + input_dir + '/' + 'CST.tck').streamlines
    strm_in_cavity = 0
    if len(tck) < 5000:
        continue
    for n in range(len(tck)):
        strm_coords = torch.tensor(tck[n], dtype=torch.float32)
        dists = torch.cdist(strm_coords, cav_coords)
        if torch.any(dists <= 1):
            strm_in_cavity += 1

    np.savetxt(path_p+'traverse_cavity/nonOpt_noBundle/n_strm_in_cavity_'+input_dir+'.txt', [strm_in_cavity])

    print(f'{strm_in_cavity} streamlines intersect with cavity for {input_dir}.')

print('Analyses completed!')
