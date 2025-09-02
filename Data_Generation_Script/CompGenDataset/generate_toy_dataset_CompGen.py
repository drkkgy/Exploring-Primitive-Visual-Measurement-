import os
from PIL import Image
Image.MAX_IMAGE_PIXELS = 3000000000
from tqdm import tqdm
import subprocess
import tempfile
from pdf2image import convert_from_path
from pathlib import Path
import random
import pandas as pd
import json
import math
import hashlib
from fig_gen_config import common_config,Train_config,Test_config,OD_Composition_config,OD_Occulsion_config,OD_Rotation_config,OD_Spatial_Awarness_config
from utils import get_hash,get_relative_position, check_overlap, get_bounding_box,sort_list_by_reference,add_to_overlap_group





def generate_sample(common_config,main_config,additional_config=None):

    '''
    Function to generate individual sample
    '''

    # Set the seed for reproducibility

    # List of variables
    number_of_shapes = None
    shapes = []
    quadrants = []
    center_coordinates = []
    relative_position = [] # ', '.join([f'{shape}: {directions}' for shape, directions in relative_position.items()])
    rotation = []
    occlusion = []
    colors = []
    bbox = []
    occlusion_group = []

    draw_commands = []

    # Setting Random Variables
    if additional_config is not None:
        number_of_shapes = random.choice(additional_config["Number_of_shapes"])
        occlusion_limit = random.choice(additional_config["occlusion_limit"])
    else:
        number_of_shapes = random.choice(main_config["Number_of_shapes"])
        occlusion_limit = random.choice(main_config["occlusion_limit"])

    for i in range(number_of_shapes):
            
            color_val = random.choice(common_config["color"])
            shape_type = random.choice(common_config["shape_type"]) 


            # Randomly selecting the base parameters for the shapes 
            if additional_config is not None :
                rotation_val = random.choice(additional_config["rotation"]) 
            else:
                rotation_val = random.choice(main_config["rotation"])

            # Setting the rotation to 0 for Circle
            if shape_type == "Circle":
                rotation_val = 0


            if isinstance(main_config['pos_x'],list):
                coordinate_set_x = random.choice(main_config['pos_x'])
                coordinate_set_y = random.choice(main_config['pos_y'])
                pos_x = random.randint(coordinate_set_x[0],coordinate_set_x[1])
                pos_y = random.randint(coordinate_set_y[0],coordinate_set_y[1])
            else:
                pos_x = random.randint(main_config["pos_x"][0],main_config["pos_x"][1])
                pos_y = random.randint(main_config["pos_y"][0],main_config["pos_y"][1])



            radiusx = random.randint(main_config["radiusx"][0],main_config["radiusx"][1])
            radiusy = random.randint(main_config["radiusy"][0],main_config["radiusy"][1])

            # Ensure that the radiusx and radiusy are different for Ellipse
            while abs(radiusy) == abs(radiusx):
                radiusy = random.randint(main_config["radiusy"][0],main_config["radiusy"][1])


            height = random.randint(main_config["height"][0],main_config["height"][1])
            width = random.randint(main_config["width"][0],main_config["width"][1])

            # Ensure that the magnitude of height and width are different
            while abs(height) == abs(width):
                width = random.randint(main_config["width"][0],main_config["width"][1])


            if bbox == []: # First shape
                shape_bbox = get_bounding_box(shape_type, pos_x, pos_y, radiusx, radiusy, width, height)
                bbox.append(shape_bbox)
                occlusion_group.append([i])
            else:
                shape_bbox = get_bounding_box(shape_type, pos_x, pos_y, radiusx, radiusy, width, height)
                added_to_group = add_to_overlap_group(i, shape_bbox, occlusion_limit, occlusion_group, bbox)

                # If the shape couldn't be added to a valid group, move it to a new position
                while not added_to_group:
                    
                    print("Shape couldn't be added to a valid group, moving to a new position.")

                    if isinstance(main_config['pos_x'],list):
                        coordinate_set_x = random.choice(main_config['pos_x'])
                        coordinate_set_y = random.choice(main_config['pos_y'])
                        pos_x = random.randint(coordinate_set_x[0],coordinate_set_x[1])
                        pos_y = random.randint(coordinate_set_y[0],coordinate_set_y[1])
                    else:
                        pos_x = random.randint(main_config["pos_x"][0],main_config["pos_x"][1])
                        pos_y = random.randint(main_config["pos_y"][0],main_config["pos_y"][1])
                        
                    shape_bbox = get_bounding_box(shape_type, pos_x, pos_y, radiusx, radiusy, width, height)
                    added_to_group = add_to_overlap_group(i, shape_bbox, occlusion_limit, occlusion_group, bbox)

                # Store the bounding box for future overlap checks
                bbox.append(shape_bbox)


            # Shapes and their attributes dictionary
            shape_code = {
            'Rectangle': f'({pos_x - height/2},{pos_y - width/2}) rectangle ({pos_x + height/2},{pos_y + width/2})', 
            'Circle': f'({pos_x},{pos_y}) circle ({radiusx})',
            'Ellipse': f'({pos_x},{pos_y}) ellipse ({radiusx} and {radiusy})',
            'Triangle': f'({pos_x}, {pos_y + height/2}) -- ({pos_x + width/2},{pos_y - height/2}) -- ({pos_x - width/2},{pos_y - height/2}) -- cycle',
            'Square': f'({pos_x - height/2},{pos_y - height/2}) rectangle ({pos_x + height/2},{pos_y + height/2})'
                        }[shape_type]
            
            # To have clockwise rotation, we need to rotate the shapes in the opposite direction so we put a negative sign
            if shape_type == "Triangle":
                rotation_code = f'rotate around={{{-rotation_val}:({pos_x},{pos_y - (height/6)})}}'
            else:
                rotation_code = f'rotate around={{{-rotation_val}:({pos_x},{pos_y})}}'

            # Constructing the Tikz code for the shapes
            
            draw_commands.append(f"\\draw[{rotation_code},thick,{color_val},fill={color_val}] {shape_code};")

            # Appedning the attributes to the respective lists
            shapes.append(shape_type)
            colors.append(color_val)
            rotation.append(rotation_val)

            if shape_type == "Triangle":
                center_coordinates.append((pos_x,pos_y - (height/6)))
            else:
                center_coordinates.append((pos_x,pos_y))
            # selecting the quadrant
            if pos_x >= 0 and pos_y >= 0:
                quadrants.append("Q1")
            elif pos_x < 0 and pos_y >= 0:
                quadrants.append("Q2")
            elif pos_x < 0 and pos_y < 0:
                quadrants.append("Q3")
            else:
                quadrants.append("Q4")

    # Calculating the occlusion of the shapes   
    occlusion_group = [pair for pair in occlusion_group if len(pair) > 1]         
    for i in range(number_of_shapes):
        if not occlusion_group:
            occlusion.append("No")
        else:   
            found = False
            for group in occlusion_group:
                if i in group:
                    occlusion.append("Yes")
                    found = True
                    break
            if not found:
                occlusion.append("No")
    
    # Sorting the lists based on shapes
    shapes,quadrants,center_coordinates,rotation,occlusion,colors = sort_list_by_reference(shapes,
                                                                                                             quadrants,
                                                                                                             center_coordinates,
                                                                                                             rotation,
                                                                                                             occlusion,
                                                                                                             colors)
    
    # Calculating the relative position of the shapes
    for coordinate in center_coordinates:
        temp_list = []
        for coordinate2 in center_coordinates:
            if coordinate != coordinate2:
                temp_list.append(get_relative_position(coordinate,coordinate2))
        relative_position.append(temp_list)

    # Preparing the code templates and output template for the image.
    sentence_list = []
    start_sentence = "The total number of shapes in the image is {}\n".format(number_of_shapes)
    sentence_list.append(start_sentence)
    for i in range(number_of_shapes):
    
        sentence = f"A {colors[i]} {shapes[i]} is located in the {quadrants[i]} quadrant, centred at coordinates {center_coordinates[i]}, with relative positions described as {relative_position[i]}, rotated by {rotation[i]} degrees, and is {'occluded' if occlusion[i] == 'Yes' else 'not occluded'}.\n"

        sentence_list.append(sentence)

    output_template = "".join(sentence_list)

    output_template2 = {
            "number_of_shapes": number_of_shapes,
            "shapes": shapes,
            "quadrants": quadrants,
            "center_coordinates": center_coordinates,
            "relative_position": relative_position,
            "rotation": rotation,
            "occlusion": occlusion,
            "colors": colors
        }
    draw_commands = "".join(draw_commands)
    code_template = f"""
            \\documentclass{{standalone}}
            \\usepackage{{tikz}}

            \\begin{{document}}
            \\begin{{tikzpicture}}

            \\draw[thick, red, ->] (-150,0) -- (150,0);
            \\draw[thick, red, ->] (0,-150) -- (0,150);
            
                {draw_commands}

            \\end{{tikzpicture}}
            \\end{{document}}
            """
    
    hash = get_hash(output_template + code_template)
        
    return hash,code_template,output_template,output_template2







def generate_tikz_figures(output_folder, data_gen_config,category=1,output_file_name="datikz_eval",gen_history:set = None,seed=8,max_workers=4):
    '''
    Function to generate Tikz figures
    '''

    if gen_history is None:
        gen_history = set()

    custom_data_list = []
    ground_truth_reference = []

    Gen_img_config_list = []

    ########################### GLOBAL VARIABLES ############################

    # Create the output folder if it does not exist
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(output_folder+f'/category_{category}', exist_ok=True)

    
    
    
    
    for key,value in data_gen_config.items():
        custom_data_list = []
        ground_truth_reference = []
        for i in tqdm(range(value[0]), desc=f"Generating {key} Data"):

            # Generate the image


            if key == "Train":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Train_config,additional_config=None)
                while hash in gen_history:
                     hash,code_template,output_template,output_template2 = generate_sample(common_config,Train_config,additional_config=None)
                
                gen_history.add(hash)


            elif key == "Test":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=None)
                while hash in gen_history:
                    hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=None)
                
                gen_history.add(hash)

            elif key == "OD_Composition":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Composition_config)
                while hash in gen_history:
                    hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Composition_config)
                
                gen_history.add(hash)

            elif key == "OD_Occulsion":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Occulsion_config)
                while hash in gen_history:
                    hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Occulsion_config)
                
                gen_history.add(hash)

            elif key == "OD_Rotation":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Rotation_config)
                while hash in gen_history:
                    hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Rotation_config)
                
                gen_history.add(hash)

            elif key == "OD_Spatial_Awarness":

                hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Spatial_Awarness_config)
                while hash in gen_history:
                    hash,code_template,output_template,output_template2 = generate_sample(common_config,Test_config,additional_config=OD_Spatial_Awarness_config)
                
                gen_history.add(hash)

            else:
                print("Invalid Key")
                return


            # Create the output folder if it does not exist
            os.makedirs(output_folder+f'/category_{category}/'+ f"{key}_set", exist_ok=True)

            # Creating a temporary file to save Tikz Code to process it using pdf2image library
            with tempfile.TemporaryDirectory() as temp_dir:

                latex_code = code_template

                # Definepaths for temporary files
                tex_path = Path(temp_dir) / "temp.tex"
                pdf_path = Path(temp_dir) / "temp.pdf"

                # Write the LaTeX code to a .tex file
                with open(tex_path, 'w') as f:
                    f.write(latex_code)

                # Compile the .tex file to .pdf
                try:
                    subprocess.run(["pdflatex", "-output-directory", temp_dir, tex_path], check=True)
                except subprocess.CalledProcessError as e:
                    print(f"Error occurred:")
                    return
                
                # Convert the resulting .pdf file to an image
                images = convert_from_path(pdf_path, dpi=150)
                path = os.path.join(output_folder+f'/category_{category}/'+ f"{key}_set/" + f"figure_cat_{category}_{i}.png")
                pil_image = images[0]
                pil_image = pil_image.resize((1344,1344),Image.LANCZOS)
                pil_image.save(path) 
                custom_data_list.append({
                "id": str(i),
                "image": path,
                "conversations": [
                {
                "role": "user", 
                "content": "<image>\n" #+ prompt
                }, 
                {
                    "role": "assistant", 
                    "content": output_template
                },
                ]
            })
                ground_truth_reference.append(output_template2)


        # saving the files as json

        with open(output_folder + "/sentence_format/" + output_file_name + f"_{key}_set" +".json", 'w') as json_file:
            json.dump(custom_data_list, json_file)

        with open(output_folder + "/GT/" + output_file_name + f"_{key}_set" + f"GT" +".json", 'w') as json_file:
            json.dump(ground_truth_reference, json_file)

    
    
    
    return gen_history


output_image_path = "./test_samples"

data_generation_config = {
    "Train": (20000,Train_config),
    "Test": (1000,Test_config),
    "OD_Composition": (200,OD_Composition_config,Test_config),
    "OD_Occulsion": (200,OD_Occulsion_config,Test_config),
    "OD_Rotation": (200,OD_Rotation_config,Test_config),
    "OD_Spatial_Awarness": (200,OD_Spatial_Awarness_config,Test_config)
}



generate_tikz_figures(output_image_path, data_generation_config,category=11,output_file_name="Domain_generalisation_data",seed=8,max_workers=16)