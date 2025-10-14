#!/bin/bash

cd Descriptor_Generator
python3 Master_Data_Generator.py --train
 
cd ../Training
python3 Trainer.py --model30 --save
