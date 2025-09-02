import hashlib


def get_hash(config: dict) -> str:

    '''
    Input: config: dict
    Output: hash: Hash value of the config processed with JSON and MD5
    '''
    hash = hashlib.md5(config.encode()).hexdigest()
    return hash

def get_relative_position(shape1_coords, shape2_coords):
    x1, y1 = shape1_coords
    x2, y2 = shape2_coords
    
    horizontal_position = None
    vertical_position = None
    
    # Horizontal comparison
    if x1 < x2:
        horizontal_position = "left"
    elif x1 > x2:
        horizontal_position = "right"
    
    # Vertical comparison
    if y1 < y2:
        vertical_position = "below"
    elif y1 > y2:
        vertical_position = "above"
    

    return f"{vertical_position} and {horizontal_position}"



def sort_list_by_reference(ref_list, * other_lists):
    """
    Sort multiple lists based on the reference list.
    """
    zipped_lists = zip(ref_list, *other_lists)
    sorted_zipped_lists = sorted(zipped_lists)
    sorted_lists = [list(t) for t in zip(*sorted_zipped_lists)]
    return tuple(sorted_lists)


def check_overlap(bbox1, bbox2,relaxation=1):
        """Check if two bounding boxes overlap."""
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        return not (x1_max < x2_min -relaxation or x1_min > x2_max + relaxation or y1_max < y2_min -relaxation or y1_min > y2_max + relaxation)

def get_bounding_box(shape_type, pos_x, pos_y, radiusx, radiusy, width, height):
        """Calculate the bounding box for a given shape."""
        if shape_type == "Rectangle":
            return (pos_x - width / 2, pos_y - height / 2, pos_x + width / 2, pos_y + height / 2)
        elif shape_type == "Circle":
            return (pos_x - radiusx, pos_y - radiusx, pos_x + radiusx, pos_y + radiusx)
        elif shape_type == "Ellipse":
            return (pos_x - radiusx, pos_y - radiusy, pos_x + radiusx, pos_y + radiusy)
        elif shape_type == "Triangle":
            return (pos_x - width / 2, pos_y - height / 2, pos_x + width / 2, pos_y + height / 2)
        elif shape_type == "Square":
            return (pos_x - height / 2, pos_y - height / 2, pos_x + height / 2, pos_y + height / 2)
        else:
            raise ValueError(f"Unknown shape type: {shape_type}")



def add_to_overlap_group(shape_idx, current_bbox,occlusion_limit, overlap_groups,bbox):
        """Check for overlap with existing groups and add shape to a group."""
        
        for group in overlap_groups:
            # Check if this shape overlaps with any shape in the current group
            group_overlap = False
            for existing_shape_idx in group:
                if check_overlap(current_bbox, bbox[existing_shape_idx],relaxation=2):
                    group_overlap = True
                    break

            # If there is overlap with this group and the group is within the limit, add the shape to the group
            if group_overlap:
                if len(group) < occlusion_limit:
                    group.append(shape_idx)
                    return True
                else:
                    return False  # Can't add the shape to this group; would exceed limit

        # If no overlap with any group or could not add, create a new group for this shape
        overlap_groups.append([shape_idx])
        return True



