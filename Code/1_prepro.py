#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This script preprocesses the raw diffusion data (incl. denoising, unringing, motion and distortion correction, bias field correction) 
and co-registers the diffusion image with the T1 image. Further, it performs CST tractography using TMS- and anatomy-based ROIs, 
and moves the direct electrical stimulation points from ultrasound space to MRI space using the transformation matrix extracted from Brainlab. 
Lastly, the distance between stimulation points and tractography is calculated and saved in .txt files. 
Required software is MRtrix3, ants and fsl. 
This script is run per patient folder which should contain the TMS points, dwi and t1 image, DES stimulation coordinates, the ultrasound-to-t1 transformation matrix, and the tracts created in Brainlab.
"""

import nibabel as nib
import numpy as np
import os
import subprocess
import torch
from torchmetrics.functional import pairwise_euclidean_distance
import tempfile



# Specifying patient's folder with user input and constructing that path used for analysis
patient_path = input("Enter the patient's folder name: ")
parent_path = '/path/to/parent/folder/'
path = os.path.join(parent_path, patient_path+'/')

# create scratch path
with tempfile.TemporaryDirectory() as s_path:
    print('created temporary directory', s_path)



# check if all required files are present 
print('Pre-processing data...')

tms_files=[fil
                for fil in os.listdir(path) 
                    if fil.startswith("tms") and fil.endswith(".nii") and len(fil)==9]

tms_tracts=[fil
                for fil in os.listdir(path)
                    if fil.startswith("dti_tms") and fil.endswith(".nii") and len(fil)==13]

if os.path.isfile(path+'tms.nii') == False and not tms_files:
    print('No TMS spots found. Please provide tms.nii or, in case of multiple data, tms_1.nii, tms_2.nii...')
    exit()
if os.path.isfile(path+'dwi.mif') == False:
    print('No DWI image found. Please provide dwi.mif')
    exit()
if os.path.isfile(path+'t1.nii') == False:
    print('No T1 image found. Please provide t1.nii')
    exit()  
if os.path.isfile(path+'dti.nii') == False: 
    print('No anatomical tract from Brainlab found. Please provide dti.nii')
    exit()
if os.path.isfile(path+'dti_tms.nii') == False and not tms_tracts: 
    print('No tractography-based tract from Brainlab found. Please provide dti_tms.nii or dti_tms_1.nii, dti_tms_2.nii, etc.')
    exit()
if os.path.isfile(path+'t1_m1.nii') == False:
    print('M1 ROI from Brainlab not found. Please provide t1_m1.nii')
    exit()
if os.path.isfile(path+'stim_coords.txt') == False:
    print('Stimulation coordinates not found. Please provide stim_coords.txt')
    exit()
if os.path.isfile(path+'tmat_us2t1.txt') == False:
    print('Transformation matrix (US to T1) not found. Please provide tmat_us2t1.txt')
    exit()



# Specify image strides 
os.system('mv '+path+'dwi.mif '+s_path+'dwi_.mif')
os.system('mv '+path+'t1.nii '+s_path+'t1_.nii')
os.system('mrconvert -strides 1,2,3,4 -clear_property comments '+s_path+'dwi_.mif '+path+'dwi.mif -force') 
os.system('mrconvert -strides 1,2,3 -clear_property comments '+s_path+'t1_.nii '+path+'t1.nii -force') 



# Perform dwi denoising, unringing, motion and distortion correction, bias field correction
print("Preprocessing DWI...")
if os.path.isfile(path+'dwi.mif'):
    os.system('dwidenoise '+path+'dwi.mif '+path+'dwi_den.mif -force ')
else:
    print('Error, no diffusion weighted images available. File has to be dwi_b0_c.mif')
    exit()
os.system('mrdegibbs '+path+'dwi_den.mif '+path+'dwi_den_unr.mif -force')
os.system('dwifslpreproc -rpe_none -pe_dir AP '+path+'dwi_den_unr.mif '+path+'dwi_den_unr_pre.mif -eddy_options " --slm=linear --repol" -force')
os.system('dwibiascorrect ants '+path+'dwi_den_unr_pre.mif '+path+'dwi_den_unr_pre_unbia.mif -force')
os.system('dwi2mask '+path+'dwi_den_unr_pre_unbia.mif '+path+'mask.mif -force')
os.system('dwi2response tournier '+path+'dwi_den_unr_pre_unbia.mif '+path+'wm_tournier.txt -force')
os.system('dwi2fod csd -mask '+path+'mask.mif '+path+'dwi_den_unr_pre_unbia.mif '+path+'wm_tournier.txt '+path+'wm_tournier.mif -force')



# co-registering dwi to t1 since stimulation points are in t1 space 
print("Co-registering dwi to t1...") 
if os.path.isfile(path+'t1.nii') and os.path.isfile(path+'dwi.mif'):
    os.system('mrconvert '+path+'dwi.mif -coord 3 0 -axes 0,1,2 '+path+'dwi_b0.nii -force') 
else:
    print('T1 and/or dwi image is missing. File has to be t1.nii')
    exit()
os.system('flirt -dof 6 -cost normmi -in  '+path+'dwi_b0.nii -ref  '+path+'t1.nii -omat  '+path+'T_fsl.txt') 
os.system('transformconvert  '+path+'T_fsl.txt  '+path+'dwi_b0.nii  '+path+'t1.nii flirt_import '+path+'T_dwi_to_t1.txt')
os.system('mrtransform -linear  '+path+'T_dwi_to_t1.txt  '+path+'dwi.mif  '+path+'dwi_c.mif -force')
os.system('mrtransform -linear  '+path+'T_dwi_to_t1.txt  '+path+'mask.mif  '+path+'mask_c.mif -force')
os.system('mrtransform -linear  '+path+'T_dwi_to_t1.txt  '+path+'wm_tournier.mif  '+path+'wm_tournier_c.mif -reorient_fod yes -force')



# regrid the mask image to the t1 image
os.system('mrgrid '+path+'mask_c.mif regrid -template '+path+'t1.nii '+path+'mask_r.mif')
os.system('mrthreshold '+path+'mask_r.mif -abs 0.5 '+path+'mask_r_thr.mif -force')



# apply ultrasound-to-t1 transformation matrix to stimulation points 
tmat = path + 'tmat_us2t1.txt'
coords = path + 'stim_coords.txt'
M = np.loadtxt(tmat)
if M.shape != (4, 4):
    raise ValueError(f"Expected a 4x4 transformation matrix, but got shape {M.shape}")
    exit()
C_orig = np.loadtxt(coords)
C_orig = np.atleast_2d(C_orig)
if C_orig.shape[1] != 3:
    raise ValueError(f"Expected coordinates with 3 columns (x, y, z), but got shape {C_orig.shape}")
    exit()
C = np.hstack([C_orig, np.ones((C_orig.shape[0], 1))])
transform = (M @ C.T).T
np.savetxt(path+"stim_coords_T.txt", transform, fmt="%.10f", delimiter=' ')



# process TMS points that were exported from Brainlab by expanding each point by three voxels in each direction and combining them into one file tms.nii
print("Processing TMS points...")  
if tms_files:
    for i,tm in enumerate(tms_files):
        os.system('mv '+path+tm+' '+path+'tms_'+str(i+1)+'_.nii')
        os.system('mrconvert -strides 1,2,3 -clear_property comments '+path+'tms_'+str(i+1)+'_.nii '+path+tm+' -force')
        if i==0:
            os.system('cp '+path+tm+' '+path+'tms.nii')
        else:
            os.system('mrcalc '+path+tm+' '+path+'tms.nii -add '+path+'tms_.nii -force')
            os.system('mv '+path+'tms_.nii '+path+'tms.nii')
else:
    os.system('mv '+path+'tms.nii '+path+'tms_.nii')
    os.system('mrconvert -strides 1,2,3 -clear_property comments '+path+'tms_.nii '+path+'tms.nii -force')
os.system('mrcalc '+path+'mask_r_thr.mif  '+path+'tms.nii -multiply '+path+'tms_.nii -force')
os.system('mrthreshold '+path+'tms_.nii -abs 1 '+path+'tms.nii -force')

struc = np.zeros([3,3,3])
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
nft_img = nib.Nifti1Image(tms,dat.affine)
nib.save(nft_img,path+'tms.nii')



# read out location of tms points for further processing
print('Reading out location of tms_spots...')
tms_ind=np.where(tms>0) 
lr=np.mean(tms_ind[0])  
if lr < np.shape(tms)[0]/2: 
    side = 'left'
else:
    side = 'right'  



# create an exclusion mask of the contralesional hemisphere for tractography
print('Creating hemisphere mask...')
os.system('mrconvert '+path+'mask_c.mif '+path+'mask.nii') 
dat = nib.load(path+'mask.nii')
mask = dat.get_fdata()
middline = np.mean(np.ravel(np.argwhere(mask!=0))[0::3])
if side == 'left':
    mask[:int(1.05*middline),:,:]=0
else:
    mask[int(middline*0.95):,:,:]=0
nft_img = nib.Nifti1Image(mask,dat.affine)
nib.save(nft_img,path+'exclusion_mask.nii')
os.system('mrtransform -linear  '+path+'T_dwi_to_t1.txt  '+path+'exclusion_mask.nii  '+path+'exclusion_mask_c.nii -force')



# creating an M1 ROI based on Brainlab's segmentation in case TractSeg segmentation fails
print('Reading out M1 ROI...') 
if os.path.isfile(path+'m1_roi.nii') == False:
    if os.path.isfile(path+'t1_m1.nii'):
        dat = nib.load(path+'t1_m1.nii')
    else:
        print('t1 image with burned-in M1 ROI is missing. File has to be named t1_m1.nii')
        exit()
    t1 = dat.get_fdata()
    m1 = np.zeros(np.shape(t1))
    m1[np.where(t1 == np.max(t1))] = 1
    nft_img = nib.Nifti1Image(m1,dat.affine)
    nib.save(nft_img,path+'m1_roi.nii') 

# creating a brainstem ROI based on Brainlab's segmentation in case TractSeg segmentation fails
print('Reading out brainstem ROI...') 
if os.path.isfile(path+'brainstem_roi.nii') == False:
    if os.path.isfile(path+'t1_brainstem.nii'):
        dat = nib.load(path+'t1_brainstem.nii')
    else:
        print('t1 image with burned-in brainstem ROI is missing. File has to be named t1_brainstem.nii')
        exit()
    t1 = dat.get_fdata()
    bstem = np.zeros(np.shape(t1))
    bstem[np.where(t1 == np.max(t1))] = 1
    nft_img = nib.Nifti1Image(bstem,dat.affine)
    nib.save(nft_img,path+'brainstem_roi.nii')



# streamline generation using anatomy- and TMS-based seeding regions for SD_Stream, iFOD2, FACT, and PTT
print('Creating FOD-based tracts...') 
n_streamlines = str(5000)  

# peaks extraction, endings segmentation
os.system('sh2peaks '+path+'wm_tournier_c.mif '+path+'peaks.nii.gz -force')  
os.system('TractSeg -i '+path+'peaks.nii.gz -o '+path+'tractseg_output --output_type endings_segmentation')
os.system('TractSeg -i '+path+'peaks.nii.gz -o '+path+'tractseg_output --output_type tract_segmentation')
os.system('cp '+path+'tractseg_output/endings_segmentations/CST_'+side+'_e.nii.gz '+path+'brainstem_roi.nii.gz') 
os.system('cp '+path+'tractseg_output/endings_segmentations/CST_'+side+'_b.nii.gz '+path+'m1_roi.nii.gz') 

tract_alg = [
    ('fod_sdstream', 'SD_Stream', 'wm_tournier_c.mif'),
    ('fod_ifod2', 'iFOD2', 'wm_tournier_c.mif'),  
    ('dti_fact', 'FACT', 'peaks.nii.gz') 
]

for output_dir, alg, diff in tract_alg: 
    if os.path.isdir(path+output_dir) == False:  
        os.system('mkdir '+path+output_dir)
    os.system('tckgen -algorithm '+alg+' '+path+diff+' '+path+output_dir+'/CST.tck -select '+n_streamlines+' -seeds 10000000000 -exclude '+path+
              'exclusion_mask_c.nii -seed_unidirectional -seed_image '+path+'m1_roi.nii.gz -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')   # no bundles
    os.system('tckgen -algorithm '+alg+' '+path+diff+' '+path+output_dir+'/CST_bundle.tck -select '+n_streamlines+' -seeds 10000000000 -exclude '+path+
             'exclusion_mask_c.nii -mask '+path+'tractseg_output/bundle_segmentations/CST_'+side+'.nii.gz -seed_unidirectional -seed_image '+path+
             'm1_roi.nii.gz -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')                                                                  # with bundles
    
    if os.path.isdir(path+output_dir+'_tms') == False:  
        os.system('mkdir '+path+output_dir+'_tms')
    os.system('tckgen -algorithm '+alg+' '+path+diff+' '+path+output_dir+'_tms/CST.tck -select '+n_streamlines+' -seeds 10000000000 -exclude '+path+
              'exclusion_mask_c.nii -seed_unidirectional -seed_image '+path+'tms.nii -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')         # no bundles
    os.system('tckgen -algorithm '+alg+' '+path+diff+' '+path+output_dir+'_tms/CST_bundle.tck -select '+n_streamlines+' -seeds 10000000000 -exclude '+path+
              'exclusion_mask_c.nii -mask '+path+'tractseg_output/bundle_segmentations/CST_'+side+'.nii.gz -seed_unidirectional -seed_image '+path+
              'tms.nii -include '+path+'brainstem_roi.nii.gz -stop -minlength 80 -maxlength 180 -nthreads 85 -force')                                                                       # with bundles


# anatomy-based ptt  
if os.path.isdir(path+'fod_trekker') == False:  
    os.system('mkdir '+path+'fod_trekker')
os.system('mrconvert '+path+'wm_tournier_c.mif '+path+'wm_tournier.nii.gz')
fod = path+'wm_tournier.nii.gz'
bundle = path+'tractseg_output/bundle_segmentations/CST_'+side+'.nii.gz'
seed_m1 = path+'m1_roi.nii.gz'
seed_stem = path+'brainstem_roi.nii.gz'
exclusion_mask = path+'exclusion_mask_c.nii'
output_tck = path+'fod_trekker/CST.tck'
output_tck_bundle = path+'fod_trekker/CST_bundle.tck'

command = [ # no bundle
    '/path/to/trekker_linux', 
    'track',
    fod, 
    '--seed', seed_m1,
    '--seed_count', '5000', 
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
    '--idleTimeLimit', '120',
    '--force']
subprocess.run(command, check=True)

command = [ # bundle
    '/path/to/trekker_linux', 
    'track',
    fod, 
    '--seed', seed_m1,
    '--seed_count', '5000', 
    '--seed_trials', '2000000', 
    '--pathway', 'require_entry_A', seed_m1,
    '--pathway', 'require_entry_B', seed_stem,
    '--pathway', 'require_entry_A', bundle, 
    '--pathway', 'require_entry_B', bundle,
    '--pathway', 'stop_before_exit_A', bundle, 
    '--pathway', 'stop_before_exit_B', bundle,
    '--pathway', 'discard_if_enters_A', exclusion_mask,
    '--pathway', 'discard_if_enters_B', exclusion_mask,
    '--minlength', '80', 
    '--maxlength', '180',
    '--stopAtMax',
    '--output', output_tck_bundle,
    '-n', '80',
    '--idleTimeLimit', '120',
    '--force']
subprocess.run(command, check=True)

# tms-based ptt
if os.path.isdir(path+'fod_trekker_tms') == False:  
    os.system('mkdir '+path+'fod_trekker_tms')
seed_tms = path+'tms.nii'
output_tms_tck = path+'fod_trekker_tms/CST.tck'
output_tms_tck_bundle = path+'fod_trekker_tms/CST_bundle.tck'

command = [ # no bundle
    '/path/to/trekker_linux', 
    'track',
    fod, 
    '--seed', seed_tms,
    '--seed_count', '5000', 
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
    '--idleTimeLimit', '120',
    '--force']
subprocess.run(command, check=True)

command = [ # bundle
    '/path/to/trekker_linux', 
    'track',
    fod, 
    '--seed', seed_tms,
    '--seed_count', '5000', 
    '--seed_trials', '2000000', 
    '--pathway', 'require_entry_A', seed_tms,
    '--pathway', 'require_entry_B', seed_stem,
    '--pathway', 'require_entry_A', bundle, 
    '--pathway', 'require_entry_B', bundle,
    '--pathway', 'stop_before_exit_A', bundle, 
    '--pathway', 'stop_before_exit_B', bundle,
    '--pathway', 'discard_if_enters_A', exclusion_mask,
    '--pathway', 'discard_if_enters_B', exclusion_mask,
    '--minlength', '80', 
    '--maxlength', '180', 
    '--stopAtMax',
    '--output', output_tms_tck_bundle,
    '-n', '80',
    '--idleTimeLimit', '120',
    '--force']
subprocess.run(command, check=True)



# process tracts exported from Brainlab as burned-in images 
print('Creating brainlab-based tracts...') 
# anatomy-based Brainlab tractography
os.system('mv '+path+'dti.nii '+path+'dti_.nii')
os.system('mrconvert -strides 1,2,3 -clear_property comments '+path+'dti_.nii '+path+'dti.nii -force')

dti_data=nib.load(path+'dti.nii') 
dti_dat=dti_data.get_fdata()
dti_dat[np.where(dti_dat<np.max(dti_dat))]=0  
dti_tck=dti_dat/np.max(dti_dat)
dti_img=nib.Nifti1Image(dti_tck, affine=dti_data.affine)  
nib.save(dti_img, path+'dti.nii')

if os.path.isdir(path+'dti_dual_tensor') == False:
 	os.system('mkdir '+path+'dti_dual_tensor')
os.system('mv '+path+'dti.nii '+path+'dti_dual_tensor')

# tms-based Brainlab tractography 
if tms_tracts: # merging cst_hand, cst_leg, cst_face tracts  
    for i,tr in enumerate(tms_tracts):
        data=nib.load(path+tr)
        dat=data.get_fdata()
        dat[np.where(dat<np.max(dat))]=0
        if i==0:
            tck_data=dat/np.max(dat)
        else:
            tck_data[np.where(dat==np.max(dat))]=1
    img=nib.Nifti1Image(tck_data,affine=data.affine)
    nib.save(img, path+'dti_tms.nii')

os.system('mv '+path+'dti_tms.nii '+path+'dti_tms_.nii')
os.system('mrconvert -strides 1,2,3 -clear_property comments '+path+'dti_tms_.nii '+path+'dti_tms.nii -force')

if os.path.isdir(path+'dti_dual_tensor_tms') == False:
 	os.system('mkdir '+path+'dti_dual_tensor_tms')
os.system('mv '+path+'dti_tms.nii '+path+'dti_dual_tensor_tms')



# calculate distance between each stimulation point and the closest streamline of each tract
print("Calculating distance between stimulation points and tracts...")

stim_coords_np = np.genfromtxt(path+'stim_coords_T.txt')
stim_coords_np = np.atleast_2d(stim_coords_np)
stim_coords_np = stim_coords_np[:, :3]
stim_coords = torch.tensor(stim_coords_np, dtype=torch.float32)
n_stim = stim_coords.shape[0]

tract_dirs = [
     ('fod_sdstream', 'dist_fod_sdstream'),
     ('fod_sdstream_tms', 'dist_fod_sdstream_tms'),
     ('fod_ifod2', 'dist_fod_ifod2'),
     ('fod_ifod2_tms', 'dist_fod_ifod2_tms'), 
     ('fod_trekker', 'dist_fod_trekker'), 
     ('fod_trekker_tms', 'dist_fod_trekker_tms'), 
     ('dti_fact', 'dist_dti_fact'), 
     ('dti_fact_tms', 'dist_dti_fact_tms')
]

for input_dir, output_dir in tract_dirs:
    if not os.path.isdir(path+output_dir):
            os.system('mkdir '+path+output_dir)

    for tract_name, suffix in [('CST.tck', ''), ('CST_bundle.tck', '_bundle')]:
        tck = nib.streamlines.load(path + input_dir +'/'+ tract_name).streamlines
        dist_s = torch.zeros([n_stim, len(tck)], dtype=torch.float32)

        for n in range(len(tck)):
            strm_coords = torch.tensor(tck[n], dtype=torch.float32)
            dists = pairwise_euclidean_distance(stim_coords, strm_coords)
            for kappa in range(n_stim):
                dist_s[kappa, n] = dists[kappa, :].min()
        
        for kappa in range(n_stim):
            dist, _ = torch.sort(dist_s[kappa, :])
            np.savetxt(path+output_dir+'/'+f"{kappa+1}{suffix}.txt", dist)



# calculate distance between each stimulation point and the border of the Brainlab anatomy-based binary tract
print("Calculating distance between stimulation points and DTI-dualtensor-based tracts...")
if os.path.isdir(path+'dist_dti_dual_tensor') == False:
 	os.system('mkdir '+path+'dist_dti_dual_tensor')

# create Brainlab-tract mask
dti_tract = nib.load(path+'dti_dual_tensor/dti.nii')
dti = dti_tract.get_fdata()
dti[dti<0.5]=0 
dti[dti>0]=1 
dti_ind = np.argwhere(dti != 0)  

# create mask of Brainlab-tract surface 
dti_surf = np.zeros(np.shape(dti)) 
for i in range(np.shape(dti_ind)[0]): 
    c = dti_ind[i]
    if dti[c[0],c[1],c[2]+1]+dti[c[0],c[1],c[2]-1]+dti[c[0],c[1]+1,c[2]]+dti[c[0],c[1]-1,c[2]]+dti[c[0]+1,c[1],c[2]]+dti[c[0]-1,c[1],c[2]] != 6:
        dti_surf[c[0],c[1],c[2]] = 1 
nft_img = nib.Nifti1Image(dti_surf,dti_tract.affine)
nib.save(nft_img,path+'dti_surface.nii')

# calculating distances
dti_tract = nib.load(path+'dti_surface.nii')
dti = dti_tract.get_fdata()
dti_ind = np.argwhere(dti > 0) 
dti_coords = torch.tensor(nib.affines.apply_affine(dti_tract.affine, dti_ind), dtype=torch.float32) # convert voxel indices into real-world coordinates using the affine matrix from the .nii file and store as coords

shortest_dists = torch.zeros([n_stim], dtype=torch.float32)
for kappa in range(n_stim):
    dists = pairwise_euclidean_distance(stim_coords[kappa].unsqueeze(0), dti_coords)
    shortest_dists[kappa] = dists.min()
    np.savetxt(path+'dist_dti_dual_tensor/'+str(kappa+1)+'.txt', shortest_dists[kappa].unsqueeze(0).numpy())



# calculate distance between each stimulation point and the border of the Brainlab tms-based binary tract
if os.path.isdir(path+'dist_dti_dual_tensor_tms') == False:
 	os.system('mkdir '+path+'dist_dti_dual_tensor_tms')

# create Brainlab-tract mask
dti_tms_tract = nib.load(path+'dti_dual_tensor_tms/dti_tms.nii')
dti_tms = dti_tms_tract.get_fdata()
dti_tms[dti_tms<0.5]=0 # sets all voxels with values below 0.5 to 0
dti_tms[dti_tms>0]=1 # sets all voxels above 0 to 1; i.e., binarising the mask
dti_tms_ind = np.argwhere(dti_tms != 0) # dti_ind = all voxels marked as tract 

# create mask of Brainlab-tract surface 
dti_tms_surf = np.zeros(np.shape(dti_tms)) 
for i in range(np.shape(dti_tms_ind)[0]): 
    c = dti_tms_ind[i]
    if dti_tms[c[0],c[1],c[2]+1]+dti_tms[c[0],c[1],c[2]-1]+dti_tms[c[0],c[1]+1,c[2]]+dti_tms[c[0],c[1]-1,c[2]]+dti_tms[c[0]+1,c[1],c[2]]+dti_tms[c[0]-1,c[1],c[2]] != 6:
        dti_tms_surf[c[0],c[1],c[2]] = 1
nft_img = nib.Nifti1Image(dti_tms_surf,dti_tms_tract.affine)
nib.save(nft_img,path+'dti_tms_surface.nii')

# calculating distances
dti_tms_tract = nib.load(path+'dti_tms_surface.nii')
dti_tms = dti_tms_tract.get_fdata()
dti_tms_ind = np.argwhere(dti_tms > 0) 
dti_tms_coords = torch.tensor(nib.affines.apply_affine(dti_tms_tract.affine, dti_tms_ind), dtype=torch.float32) # convert voxel indices into real-world coordinates using the affine matrix from the .nii file and store as coords

shortest_dists_tms = torch.zeros([n_stim], dtype=torch.float32)
for kappa in range(n_stim):
    dists_tms = pairwise_euclidean_distance(stim_coords[kappa].unsqueeze(0), dti_tms_coords)
    shortest_dists_tms[kappa] = dists_tms.min()
    np.savetxt(path+'dist_dti_dual_tensor_tms/'+str(kappa+1)+'.txt', shortest_dists_tms[kappa].unsqueeze(0).numpy())

print("Analysis completed...")
