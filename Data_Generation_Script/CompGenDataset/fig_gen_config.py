import os
import math


common_config = {
            "color": ['red','green','blue','yellow','orange','magenta'],
            "shape_type":['Rectangle','Circle','Ellipse','Triangle','Square']}


Train_config = {
            "rotation":[0,15,30],
            "occlusion_limit":[2,3],
            "Number_of_shapes":[2,3,4],
            "Size":1,                  # Controls the Scaling of shapes we keep it default to 1
            "height": (30,70),  # restricted
            "width": (30,70),   # restricted
            "radiusx": (15,35), # restricted
            "radiusy": (15,35), # restricted
            "pos_x": [(-80,-20),(20,80)],   # restricted
            "pos_y": [(-80,-20),(20,80)]    # restricted
                        }

Test_config = {
            "rotation":[0,15,30],
            "occlusion_limit":[2,3],
            "Number_of_shapes":[2,3,4],
            "Size":1,                  # Controls the Scaling of shapes we keep it default to 1
            "height": (10,90),  # full range of values
            "width": (10,90),   # full range of values
            "radiusx": (10,40), # full range of values
            "radiusy": (10,40), # full range of values
            "pos_x": [(-80,-1),(1,80)],   # full range of values except 0
            "pos_y": [(-80,-1),(1,80)]   # full range of values except 0
                        }



# Other parameters are similar to Test Set
OD_Composition_config = {
            "rotation":[45,72], # unseen rotations than test set and trainset
            "occlusion_limit":[4,5], # More complex occlusions than test set and trainset
            "Number_of_shapes":[5,6], # More shapes than test set and trainset
            "Size":1                  # Controls the Scaling of shapes we keep it default to 1
                        }


# Other parameters are similar to Test Set
OD_Spatial_Awarness_config = {
            "rotation":[0,15,30],
            "occlusion_limit":[2,3],
            "Number_of_shapes":[5,6],  # More shapes than test set and trainset
            "Size":1                  # Controls the Scaling of shapes we keep it default to 1
                        }


# Other parameters are similar to Test Set
OD_Occulsion_config = {
            "rotation":[0,15,30],
            "occlusion_limit":[4,5], # More complex occlusions than test set and trainset
            "Number_of_shapes":[2,3,4],
            "Size":1                  # Controls the Scaling of shapes we keep it default to 1
                        }


# Other parameters are similar to Test Set
OD_Rotation_config ={
            "rotation":[45,72], # Unseen rotations than test set and trainset
            "occlusion_limit":[2,3],
            "Number_of_shapes":[2,3,4],
            "Size":1                  # Controls the Scaling of shapes we keep it default to 1
                        }

# Other parameters are similar to Test Set
OD_size_config ={
            "rotation":[0,15,30], # Unseen rotations than test set and trainset
            "occlusion_limit":[2,3],
            "Number_of_shapes":[2,3,4],
            "Size":2                  # Controls the Scaling of shapes we keep it default to 1
                        }

# 
ID_config_config = Train_config # Indomain configuration is similar to Train configuration 


