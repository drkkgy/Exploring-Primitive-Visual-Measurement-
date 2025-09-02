import os
import json
from pathlib import Path
import pandas as pd


def trasnform_output(data_type,index,data,prompt=""):
    subobject = data
    no_of_shapes = subobject['number_of_shapes']
    shapes = subobject['shapes']
    quadrant = subobject['quadrants']
    Center_coordinates = subobject['center_coordinates']
    Relative_Position = subobject['relative_position']
    Rotation = subobject['rotation']
    Occlusion = subobject['occlusion']
    Color = subobject['colors']

    sentence_list = []

    for i in range(no_of_shapes):

        sentence = f'({shapes[i]},quadrant={quadrant[i]},center_coordinates={Center_coordinates[i]},relative_position={Relative_Position[i]}, rotation={Rotation[i]}, occlusion={Occlusion[i]},color={Color[i]})\n' 


        sentence_list.append(sentence)




    trasformed_data = {
        "id": index,
        "image": f"./test_samples/category_11/{data_type}/figure_cat_11_{index}.png",
        "conversations": [
        {
            "role": "user",
            "content": "<image>\n" + prompt
        },
        {
            "role": "assistant",
            "content": "".join(sentence_list)
        }
        ]

    }

    return trasformed_data

def trasnform_output_sentence(data_type,index,data,prompt=""):
    subobject = data
    no_of_shapes = subobject['number_of_shapes']
    shapes = subobject['shapes']
    quadrant = subobject['quadrants']
    Center_coordinates = subobject['center_coordinates']
    Relative_Position = subobject['relative_position']
    Rotation = subobject['rotation']
    Occlusion = subobject['occlusion']
    Color = subobject['colors']

    sentence_list = []
    start_sentence = "The total number of shapes in the image is {}\n".format(no_of_shapes)
    sentence_list.append(start_sentence)

    for i in range(no_of_shapes):
        
        sentence = f"A {Color[i]} {shapes[i]} is located in the {quadrant[i]} quadrant, centred at coordinates {Center_coordinates[i]}, with relative positions described as {Relative_Position[i]}, rotated by {Rotation[i]} degrees, and is {'occluded' if Occlusion[i] == 'Yes' else 'not occluded'}.\n"
        sentence_list.append(sentence)

    trasformed_data = {
        "id": index,
        "image": f"./test_samples/category_11/{data_type}/figure_cat_11_{index}.png",
        "conversations": [
        {
            "role": "user",
            "content": "<image>\n" + prompt
        },
        {
            "role": "assistant",
            "content": "".join(sentence_list)
        }
        ]

    }

    return trasformed_data


def proces_data(json_file_path,output_path):
    '''
    Input: json_file_path: str: Path to the json file
           output_path: str: Path to save the output
    Output: None
    '''

    ### Checking if the output path exists and if not creating it
    os.makedirs(output_path,exist_ok=True)

    ### reading the list of the json files
    json_files = []
    for file in os.listdir(json_file_path):
        if file.endswith(".json"):
            json_files.append(file)

    ### Processing the json files
    for index,file in enumerate(json_files):
        file_name = "_".join(file.split(".")[0].split("_")[3:])[:-2]
        Data_list = []
        json_data = json.load(open(os.path.join(json_file_path,file)))
        for file_index, data in enumerate(json_data):
            Data_list.append(trasnform_output(file_name,file_index,data))


        with open(output_path + "/" + file.split(".")[0][:-2] + f"_tuple" +".json", 'w') as json_file:
            json.dump(Data_list, json_file)
        


def main():
    json_file_path = "./GT/"
    output_path = "./Tuple_data_format"
    proces_data(json_file_path,output_path)
    print("Data Processed Successfully")


if __name__ == "__main__":
    main()
