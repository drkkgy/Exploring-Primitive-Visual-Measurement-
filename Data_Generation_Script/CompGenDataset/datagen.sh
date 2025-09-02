# Run this script to generate the dataset and also the correspinding json files for finetuing
# For Finetuning please follow the gudilines provided by Huggingface Library
# Use the Hyperparameters provided in the paper to replicate the experiments.
# The dataset is generated can take time since its a single threaded process due to Hash matching.

python generate_toy_dataset_CompGen.py
cd ./test_samples
python process_data.py