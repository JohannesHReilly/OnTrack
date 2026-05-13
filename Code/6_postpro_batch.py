#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code will find each patient folder and run the postprocessing script for each patient folder separately. 
There are three postprocessing scripts: 
    7_postpro_bundleTracts.py (native tracts),
    8_postpro_nobundleTracts.py (native tracts), and 
    9_postpro_refinedTracts.py (optimised tracts)
"""

import sys
import subprocess

path = '/path/to/parent/folder/'

pat_folders = ['3', '4', '5', '7', '8', '10', '11', '12', '13', '14', '17', '18', '19', '20', '21', '22'] 

postpro='/path/to/postpro_refinedTracts.py' # options: postpro_refinedTracts.py (optimised tracts), postpro_bundleTracts.py (native tracts), postpro_nobundleTracts.py (native tracts)

for pat in pat_folders:
    command = [sys.executable, postpro]
    subprocess.run(command, input=pat, text=True)
    print(f'Processed folder: {pat}')
