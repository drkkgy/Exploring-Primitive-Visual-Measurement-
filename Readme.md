This is the offical repository for the paper **"Exploring Primitive Visual Measurement Understanding and the Role of Output Format in Learning in Vision-Language Models"**

[![Paper](https://img.shields.io/badge/Paper-arXiv:2501.15144-b31b1b)](https://arxiv.org/abs/2501.15144)

Instructions for Benchmark Dataset Generation and Metric Evaluation

1. Create the Conda Environment
Before proceeding, create a Conda environment using the provided environment.yml file. 
This environment contains all necessary dependencies.

Command:

    conda env create -f environment.yml

Activate the environment:

    conda activate compgen


2. Generating the Benchmark Dataset
To generate the benchmark dataset, execute the datagen.sh script located in the CompGenDataset directory. 
This script automates the data generation process and produces the required dataset files.

Command Example:

    cd ./Data_Generation_Script/CompGenDataset
    bash datagen.sh


3. Evaluating Model Metrics
To evaluate the metrics for the provided output results of the fine-tuned model, execute the 
eval_individual_accuracy_new_accuracy_metric.py script. This script calculates evaluation metrics 
for each model and its corresponding output format.

The script is located within the results folder of each model.

Command Example:

    cd ./Result_Script/MiniCPM-V2.5/Sentence_Format
    python eval_individual_accuracy_new_accuracy_metric.py

Note:
Replace MiniCPM-V2.5 and Sentence_Format with the respective model and output format folders if 
evaluating results for other configurations.


<details>
  <summary><b>TODO</b></summary>

- [ ] oprimize dataset generation scripts

</details>